import os
import sys
import json
import time
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset, TensorDataset
from torchvision import datasets, transforms
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    precision_recall_curve,
)
from kan import KAN

REPO_ROOT = Path("/home/dev/projects/StudyProjects/kan-image-iot")
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "src"))

from analyze import load_model_and_config
from config import DATASET_CONFIG


def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def compute_binary_metrics(y_true, logits_or_probs, is_probs=False):
    y_true = np.asarray(y_true, dtype=np.int64)
    if is_probs:
        p_person = np.asarray(logits_or_probs, dtype=np.float64)
    else:
        logits = torch.as_tensor(logits_or_probs, dtype=torch.float64)
        probs = torch.softmax(logits, dim=1)[:, 1].numpy()
        p_person = probs

    preds_05 = (p_person >= 0.5).astype(np.int64)
    acc_05 = float(accuracy_score(y_true, preds_05))
    prec_05 = float(precision_score(y_true, preds_05, zero_division=0))
    rec_05 = float(recall_score(y_true, preds_05, zero_division=0))
    f1_05 = float(f1_score(y_true, preds_05, zero_division=0))

    # F1-optimal threshold on val
    precisions, recalls, thresholds = precision_recall_curve(y_true, p_person)
    f1s = 2 * precisions[:-1] * recalls[:-1] / np.maximum(precisions[:-1] + recalls[:-1], 1e-12)
    best_idx = int(np.argmax(f1s))
    best_thresh = float(thresholds[best_idx])
    preds_opt = (p_person >= best_thresh).astype(np.int64)
    acc_opt = float(accuracy_score(y_true, preds_opt))
    prec_opt = float(precision_score(y_true, preds_opt, zero_division=0))
    rec_opt = float(recall_score(y_true, preds_opt, zero_division=0))
    f1_opt = float(f1_score(y_true, preds_opt, zero_division=0))

    roc_auc = float(roc_auc_score(y_true, p_person))
    pr_auc = float(average_precision_score(y_true, p_person))

    return {
        "val_acc_05": acc_05,
        "val_person_prec_05": prec_05,
        "val_person_rec_05": rec_05,
        "val_person_f1_05": f1_05,
        "val_f1_opt_threshold": best_thresh,
        "val_acc_f1opt": acc_opt,
        "val_person_prec_f1opt": prec_opt,
        "val_person_rec_f1opt": rec_opt,
        "val_person_f1_f1opt": f1_opt,
        "val_roc_auc": roc_auc,
        "val_pr_auc": pr_auc,
    }


def tensor_distribution_stats(t: torch.Tensor):
    arr = t.detach().cpu().numpy().astype(np.float64).ravel()
    lt_m1 = float(np.mean(arr < -1.0) * 100.0)
    eq_0 = float(np.mean(arr == 0.0) * 100.0)
    in_grid = float(np.mean((arr >= -1.0) & (arr <= 1.0)) * 100.0)
    gt_p1 = float(np.mean(arr > 1.0) * 100.0)
    outside_1 = float(np.mean((arr < -1.0) | (arr > 1.0)) * 100.0)
    outside_22 = float(np.mean((arr < -2.2) | (arr > 2.2)) * 100.0)
    return {
        "n_elements": int(arr.size),
        "pct_lt_neg1": lt_m1,
        "pct_eq_0": eq_0,
        "pct_in_neg1_pos1": in_grid,
        "pct_gt_pos1": gt_p1,
        "pct_outside_neg1_pos1": outside_1,
        "pct_outside_neg2p2_pos2p2": outside_22,
        "min": float(np.min(arr)),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        "p50": float(np.percentile(arr, 50)),
        "p90": float(np.percentile(arr, 90)),
        "p95": float(np.percentile(arr, 95)),
        "p99": float(np.percentile(arr, 99)),
        "max": float(np.max(arr)),
    }


def extract_features(model, loader, device):
    model.eval()
    pre_relu_list = []
    post_relu_list = []
    logits_list = []
    targets_list = []

    with torch.no_grad():
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            h = x
            for conv_block in model.preprocessor.conv_layers:
                h = conv_block(h)
            h = model.preprocessor.final_pool(h)
            h = h.view(-1, model.preprocessor.feature_size)
            # projection = [Linear, BatchNorm1d, ReLU(inplace=True), Dropout]
            pre_relu = model.preprocessor.projection[1](model.preprocessor.projection[0](h)).clone()
            post_relu = model.preprocessor.projection[3](model.preprocessor.projection[2](pre_relu.clone()))
            logits = model.kan(post_relu)

            pre_relu_list.append(pre_relu.cpu())
            post_relu_list.append(post_relu.cpu())
            logits_list.append(logits.cpu())
            targets_list.append(y.cpu())

    return (
        torch.cat(pre_relu_list, dim=0),
        torch.cat(post_relu_list, dim=0),
        torch.cat(logits_list, dim=0),
        torch.cat(targets_list, dim=0).numpy(),
    )


def audit_kan_layer_inputs(kan_module, features_tensor, device, batch_size=256):
    kan_module.eval()
    kan = kan_module.kan
    grid_info = []
    for l, af in enumerate(kan.act_fun):
        grid_info.append({
            "layer": l,
            "in_dim": int(af.in_dim),
            "out_dim": int(af.out_dim),
            "num": int(af.num),
            "k": int(af.k),
            "grid_shape": list(af.grid.shape),
            "grid_min": float(af.grid.min().item()),
            "grid_max": float(af.grid.max().item()),
            "active_interior_range": [float(af.grid[0, af.k].item()), float(af.grid[0, -af.k - 1].item())],
            "row0_grid": [round(float(v), 4) for v in af.grid[0].tolist()],
        })

    layer_inputs = [[] for _ in range(kan.depth)]
    reconstructed_logits = []
    with torch.no_grad():
        for i in range(0, len(features_tensor), batch_size):
            x = features_tensor[i:i + batch_size].to(device)
            x = x[:, kan.input_id.long()]
            for l in range(kan.depth):
                layer_inputs[l].append(x.cpu())
                x_num, _, _, _ = kan.act_fun[l](x)
                if kan.symbolic_enabled:
                    x_sym, _ = kan.symbolic_fun[l](x)
                else:
                    x_sym = 0.0
                x = x_num + x_sym
                x = kan.subnode_scale[l][None, :] * x + kan.subnode_bias[l][None, :]
                x = kan.node_scale[l][None, :] * x + kan.node_bias[l][None, :]
            reconstructed_logits.append(x.cpu())

    reconstructed_logits = torch.cat(reconstructed_logits, dim=0)
    layer_stats = {}
    for l in range(kan.depth):
        all_in = torch.cat(layer_inputs[l], dim=0)
        layer_stats[f"layer_{l}"] = tensor_distribution_stats(all_in)

    return grid_info, layer_stats, reconstructed_logits


class TwoLayerMLP(nn.Module):
    def __init__(self, in_dim=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 64),
            nn.BatchNorm1d(64),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(32, 2),
        )

    def forward(self, x):
        return self.net(x)


class ScaledKANHead(nn.Module):
    def __init__(self, norm_type="tanh", width=(64, 32, 24, 16, 2), grid=5, degree=3, seed=42):
        super().__init__()
        if norm_type == "tanh":
            self.scaler = nn.Tanh()
        elif norm_type == "bn_tanh":
            self.scaler = nn.Sequential(nn.BatchNorm1d(width[0]), nn.Tanh())
        elif norm_type == "ln_tanh":
            self.scaler = nn.Sequential(nn.LayerNorm(width[0]), nn.Tanh())
        else:
            raise ValueError(norm_type)
        self.kan = KAN(width=list(width), grid=grid, k=degree, seed=seed, auto_save=False)
        self.kan.speed()

    def forward(self, x):
        x = self.scaler(x)
        return self.kan(x)

    def to(self, *args, **kwargs):
        m = super().to(*args, **kwargs)
        device = next(self.kan.parameters()).device
        self.kan.device = device
        if isinstance(getattr(self.kan, "input_id", None), torch.Tensor):
            self.kan.input_id = self.kan.input_id.to(device)
        for layer in list(self.kan.act_fun) + list(self.kan.symbolic_fun):
            layer.device = device
        return m


def train_frozen_head(head, train_x, train_y, val_x, val_y, device, epochs=30, lr=2e-3, wd=1e-5, batch_size=256):
    head = head.to(device)
    ds = TensorDataset(train_x, torch.as_tensor(train_y, dtype=torch.long))
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=wd)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    best_auc = -1.0
    best_metrics = None
    best_epoch = 0
    val_x_dev = val_x.to(device)

    for ep in range(1, epochs + 1):
        head.train()
        for bx, by in loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            out = head(bx)
            loss = criterion(out, by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            optimizer.step()
        scheduler.step()

        head.eval()
        with torch.no_grad():
            val_logits = head(val_x_dev).cpu()
        m = compute_binary_metrics(val_y, val_logits, is_probs=False)
        if m["val_roc_auc"] > best_auc:
            best_auc = m["val_roc_auc"]
            best_metrics = m
            best_epoch = ep

    # Also return last epoch metrics
    return {
        "best_epoch_by_auc": best_epoch,
        "best_metrics": best_metrics,
        "final_metrics": m,
        "total_params": sum(p.numel() for p in head.parameters()),
    }


def main():
    seed_everything(42)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    ckpt_path = REPO_ROOT / "experiment_data/kan_64_32-24-16_grid5_deg3_img128_bs64_lr0.002_wd1e-05_do0.05/models/kan_person_detector_best.pt"
    model, cfg = load_model_and_config(ckpt_path, map_location="cpu")
    model = model.to(device)
    model.eval()

    val_transform = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    train_dir = Path(DATASET_CONFIG["subset_dir"]) / "train"
    val_dir = Path(DATASET_CONFIG["subset_dir"]) / "val"

    train_ds = datasets.ImageFolder(train_dir, transform=val_transform)
    val_ds = datasets.ImageFolder(val_dir, transform=val_transform)
    print("Classes:", val_ds.classes, "class_to_idx:", val_ds.class_to_idx)
    assert val_ds.class_to_idx == {"no_person": 0, "person": 1}

    # Stratified 20k subset of train (10k person + 10k no_person, seed=42)
    rng = np.random.default_rng(42)
    targets_train = np.array(train_ds.targets)
    idx_0 = np.where(targets_train == 0)[0]
    idx_1 = np.where(targets_train == 1)[0]
    sub_0 = rng.choice(idx_0, size=10000, replace=False)
    sub_1 = rng.choice(idx_1, size=10000, replace=False)
    sub_indices = np.concatenate([sub_0, sub_1])
    sub_indices.sort()
    train_sub_ds = Subset(train_ds, sub_indices)

    train_sub_loader = DataLoader(train_sub_ds, batch_size=256, shuffle=False, num_workers=8, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=256, shuffle=False, num_workers=8, pin_memory=True)

    t0 = time.time()
    print("Extracting val features & verifying parity...")
    val_pre_relu, val_post_relu, val_logits, val_y = extract_features(model, val_loader, device)
    parity_metrics = compute_binary_metrics(val_y, val_logits, is_probs=False)
    print(f"Val parity: Acc@0.5={parity_metrics['val_acc_05']*100:.4f}%, ROC-AUC={parity_metrics['val_roc_auc']:.6f} ({time.time()-t0:.1f}s)")

    t1 = time.time()
    print("Extracting 20k stratified train features...")
    tr_pre_relu, tr_post_relu, tr_logits, tr_y = extract_features(model, train_sub_loader, device)
    print(f"Train 20k extracted in {time.time()-t1:.1f}s: shapes {tr_post_relu.shape}, class counts {np.bincount(tr_y).tolist()}")

    # Task 1.3: Spline Grid Saturation Audit
    print("Auditing pykan spline grid & layer input distributions on val...")
    grid_info, layer_stats, recon_logits = audit_kan_layer_inputs(model.kan, val_post_relu, device)
    max_diff = float((recon_logits - val_logits).abs().max().item())
    print(f"Layer-by-layer trace max abs diff vs model.kan(x): {max_diff:.2e}")
    for l_name, st in layer_stats.items():
        print(f"  {l_name}: in[-1,1]={st['pct_in_neg1_pos1']:.2f}%, ==0={st['pct_eq_0']:.2f}%, >1={st['pct_gt_pos1']:.2f}%, <-1={st['pct_lt_neg1']:.2f}%, mean={st['mean']:.3f}, std={st['std']:.3f}, p95={st['p95']:.3f}, max={st['max']:.3f}")

    # Task 1.4: Classifier Head Comparison on exact frozen 64-dim features
    head_results = {}
    head_results["trained_baseline_kan"] = {
        "feature_space": "post_relu_64",
        "total_params": sum(p.numel() for p in model.kan.parameters()),
        "metrics": parity_metrics,
    }

    # LogisticRegression on post_relu and pre_relu
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for feat_name, X_tr, X_val in [
        ("post_relu_64", tr_post_relu.numpy(), val_post_relu.numpy()),
        ("pre_relu_64", tr_pre_relu.numpy(), val_pre_relu.numpy()),
    ]:
        cv_scores = {}
        best_C = None
        best_cv = -1.0
        for C in [0.01, 0.1, 1.0, 10.0]:
            clf = LogisticRegression(C=C, max_iter=2000, random_state=42)
            scores = cross_val_score(clf, X_tr, tr_y, cv=skf, scoring="roc_auc", n_jobs=4)
            mean_cv = float(np.mean(scores))
            cv_scores[str(C)] = {"mean_cv_roc_auc": mean_cv, "std_cv_roc_auc": float(np.std(scores))}
            if mean_cv > best_cv:
                best_cv = mean_cv
                best_C = C
        clf = LogisticRegression(C=best_C, max_iter=2000, random_state=42)
        clf.fit(X_tr, tr_y)
        val_probs = clf.predict_proba(X_val)[:, 1]
        m = compute_binary_metrics(val_y, val_probs, is_probs=True)
        head_results[f"logreg_{feat_name}"] = {
            "feature_space": feat_name,
            "best_C": best_C,
            "cv_roc_auc_by_C": cv_scores,
            "total_params": int(clf.coef_.size + clf.intercept_.size),
            "metrics": m,
        }
        print(f"LogReg ({feat_name}, C={best_C}): Acc@0.5={m['val_acc_05']*100:.2f}%, Rec@F1opt={m['val_person_rec_f1opt']*100:.2f}%, F1@F1opt={m['val_person_f1_f1opt']:.4f}, AUC={m['val_roc_auc']:.6f}")

    # 2-layer MLP (64 -> 64 -> 32 -> 2)
    for feat_name, X_tr, X_val in [
        ("post_relu_64", tr_post_relu, val_post_relu),
        ("pre_relu_64", tr_pre_relu, val_pre_relu),
    ]:
        seed_everything(42)
        mlp = TwoLayerMLP(64)
        res = train_frozen_head(mlp, X_tr, tr_y, X_val, val_y, device, epochs=30, lr=2e-3, wd=1e-4)
        head_results[f"mlp_64_64_32_2_{feat_name}"] = {
            "feature_space": feat_name,
            **res,
        }
        m = res["best_metrics"]
        print(f"MLP ({feat_name}, best_ep={res['best_epoch_by_auc']}): Acc@0.5={m['val_acc_05']*100:.2f}%, Rec@F1opt={m['val_person_rec_f1opt']*100:.2f}%, F1@F1opt={m['val_person_f1_f1opt']:.4f}, AUC={m['val_roc_auc']:.6f}")

    # Fresh KAN heads with Tanh / BN+Tanh / LN+Tanh
    for key, norm_type, feat_name, X_tr, X_val in [
        ("fresh_kan_tanh_post_relu", "tanh", "post_relu_64", tr_post_relu, val_post_relu),
        ("fresh_kan_lntanh_post_relu", "ln_tanh", "post_relu_64", tr_post_relu, val_post_relu),
        ("fresh_kan_tanh_pre_relu", "tanh", "pre_relu_64", tr_pre_relu, val_pre_relu),
        ("fresh_kan_lntanh_pre_relu", "ln_tanh", "pre_relu_64", tr_pre_relu, val_pre_relu),
    ]:
        seed_everything(42)
        khead = ScaledKANHead(norm_type=norm_type, width=(64, 32, 24, 16, 2), grid=5, degree=3, seed=42)
        res = train_frozen_head(khead, X_tr, tr_y, X_val, val_y, device, epochs=30, lr=2e-3, wd=1e-5)
        head_results[key] = {
            "feature_space": feat_name,
            "norm_type": norm_type,
            **res,
        }
        m = res["best_metrics"]
        print(f"Fresh KAN ({key}, best_ep={res['best_epoch_by_auc']}): Acc@0.5={m['val_acc_05']*100:.2f}%, Rec@F1opt={m['val_person_rec_f1opt']*100:.2f}%, F1@F1opt={m['val_person_f1_f1opt']:.4f}, AUC={m['val_roc_auc']:.6f}")

    out_path = REPO_ROOT / "experiment_data/stage3_research/task1_diagnostics.json"
    out_data = {
        "checkpoint": str(ckpt_path.relative_to(REPO_ROOT)),
        "checkpoint_cfg": {k: v for k, v in cfg.items() if k != "history"},
        "val_parity": parity_metrics,
        "trace_max_abs_diff": max_diff,
        "preprocessor_pre_relu_val_stats": tensor_distribution_stats(val_pre_relu),
        "preprocessor_post_relu_val_stats": tensor_distribution_stats(val_post_relu),
        "kan_grid_info": grid_info,
        "kan_layer_input_stats_val": layer_stats,
        "frozen_head_comparison": head_results,
    }
    with open(out_path, "w") as f:
        json.dump(out_data, f, indent=2)
    print(f"Saved Task 1 diagnostics to {out_path}")


if __name__ == "__main__":
    main()
