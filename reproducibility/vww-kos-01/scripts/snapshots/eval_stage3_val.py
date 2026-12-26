"""
Stage 3 val-ONLY evaluation script.

CRITICAL RULE (Zero Test Leakage):
NEVER loads, inspects, or evaluates on `independent_test` (`data/raw/coco-pilot/images`).
All evaluation, threshold calibration, near-grayscale FPR, and KAN spline in-grid %
are computed strictly on `data/processed/vww_subset/val` (4,830 images).
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "src"))

from analyze import load_model_and_config

VAL_DIR = REPO_ROOT / "data" / "processed" / "vww_subset" / "val"
assert "coco-pilot" not in str(VAL_DIR) and "independent_test" not in str(VAL_DIR)


def compute_near_grayscale_mask(dataset: datasets.ImageFolder, threshold: float = 0.04) -> np.ndarray:
    """Match scout_val_errors.py: (max(R,G,B) - min(R,G,B)).max() < 0.04 on [0,1] RGB."""
    is_gray = np.zeros(len(dataset.samples), dtype=bool)
    for idx, (path_str, _) in enumerate(dataset.samples):
        arr = np.asarray(Image.open(path_str).convert("RGB"), dtype=np.float32) / 255.0
        diff = arr.max(axis=-1) - arr.min(axis=-1)
        is_gray[idx] = bool(diff.max() < threshold)
    return is_gray


def metrics_at_threshold(y_true: np.ndarray, p_person: np.ndarray, is_gray: np.ndarray, thresh: float) -> dict:
    preds = (p_person >= thresh).astype(np.int64)
    cm = confusion_matrix(y_true, preds, labels=[0, 1])
    tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])
    no_person_recall = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0

    gray_neg_mask = is_gray & (y_true == 0)
    gray_neg_count = int(gray_neg_mask.sum())
    gray_fp = int((preds[gray_neg_mask] == 1).sum()) if gray_neg_count > 0 else 0
    near_grayscale_fpr = float(gray_fp / gray_neg_count) if gray_neg_count > 0 else None

    return {
        "threshold": float(thresh),
        "accuracy": float(accuracy_score(y_true, preds)),
        "person_precision": float(precision_score(y_true, preds, zero_division=0)),
        "person_recall": float(recall_score(y_true, preds, zero_division=0)),
        "person_f1": float(f1_score(y_true, preds, zero_division=0)),
        "no_person_recall": no_person_recall,
        "confusion_matrix": [[tn, fp], [fn, tp]],
        "near_grayscale_fpr": near_grayscale_fpr,
        "near_grayscale_fp": gray_fp,
        "near_grayscale_neg_count": gray_neg_count,
    }


def compute_kan_spline_in_grid(model, features_tensor: torch.Tensor, device: torch.device, batch_size: int = 256) -> dict:
    """Record per-KAN-layer input distribution and % strictly inside [-1, 1] on val."""
    model.eval()
    kan = model.kan.kan
    layer_inputs = [[] for _ in range(kan.depth)]
    reconstructed_logits = []

    with torch.no_grad():
        for i in range(0, len(features_tensor), batch_size):
            x = features_tensor[i : i + batch_size].to(device)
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

    stats = {}
    for l in range(kan.depth):
        arr = torch.cat(layer_inputs[l], dim=0).numpy().astype(np.float64).ravel()
        af = kan.act_fun[l]
        stats[f"layer_{l}"] = {
            "in_dim": int(af.in_dim),
            "out_dim": int(af.out_dim),
            "grid_num": int(af.num),
            "degree_k": int(af.k),
            "active_interior_range": [
                float(af.grid[0, af.k].item()),
                float(af.grid[0, -af.k - 1].item()),
            ],
            "pct_in_neg1_pos1": float(np.mean((arr >= -1.0) & (arr <= 1.0)) * 100.0),
            "pct_outside_neg1_pos1": float(np.mean((arr < -1.0) | (arr > 1.0)) * 100.0),
            "pct_lt_neg1": float(np.mean(arr < -1.0) * 100.0),
            "pct_gt_pos1": float(np.mean(arr > 1.0) * 100.0),
            "pct_eq_0": float(np.mean(arr == 0.0) * 100.0),
            "min": float(np.min(arr)),
            "mean": float(np.mean(arr)),
            "std": float(np.std(arr)),
            "max": float(np.max(arr)),
        }
    return stats, torch.cat(reconstructed_logits, dim=0)


def measure_cpu_latency(model, img_size: int = 128, threads: int = 1, warmup: int = 50, iters: int = 500) -> dict:
    """Back-to-back CPU batch=1 latency with torch.inference_mode() and perf_counter()."""
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(threads)
    try:
        model_cpu = model.to("cpu").float().eval()
        dummy = torch.randn(1, 3, img_size, img_size, dtype=torch.float32)
        with torch.inference_mode():
            for _ in range(warmup):
                _ = model_cpu(dummy)
            times_ms = []
            for _ in range(iters):
                t0 = time.perf_counter()
                _ = model_cpu(dummy)
                t1 = time.perf_counter()
                times_ms.append((t1 - t0) * 1000.0)
        arr = np.asarray(times_ms, dtype=np.float64)
        mean_ms = float(arr.mean())
        return {
            "threads": int(threads),
            "warmup": int(warmup),
            "iters": int(iters),
            "mean_ms": mean_ms,
            "std_ms": float(arr.std()),
            "median_ms": float(np.median(arr)),
            "p95_ms": float(np.percentile(arr, 95)),
            "p99_ms": float(np.percentile(arr, 99)),
            "min_ms": float(arr.min()),
            "max_ms": float(arr.max()),
            "fps": float(1000.0 / mean_ms) if mean_ms > 0 else 0.0,
        }
    finally:
        torch.set_num_threads(prev_threads)


def evaluate_model(
    name: str,
    ckpt_path: Path,
    val_loader: DataLoader,
    y_true: np.ndarray,
    is_gray: np.ndarray,
    device: torch.device,
    train_time_sec: float | None = None,
) -> dict:
    model, info = load_model_and_config(str(ckpt_path), map_location="cpu")
    model = model.to(device).eval()

    param_counts = model.get_parameter_count()
    fp32_bytes = sum(p.numel() * 4 for p in model.parameters())
    fp32_kb = fp32_bytes / 1000.0
    fp32_kib = fp32_bytes / 1024.0
    fp32_mib = fp32_bytes / (1024.0 * 1024.0)

    # Also record actual checkpoint tensor dtype size
    raw_bytes = sum(p.numel() * p.element_size() for p in model.parameters())

    feats_list = []
    logits_list = []
    targets_check = []
    with torch.no_grad():
        for x, y in val_loader:
            x = x.to(device, non_blocking=True)
            feats = model.preprocessor(x)
            logits = model.kan(feats)
            feats_list.append(feats.cpu())
            logits_list.append(logits.cpu())
            targets_check.append(y.numpy())

    y_check = np.concatenate(targets_check, axis=0)
    assert np.array_equal(y_true, y_check), "Label order mismatch on val!"

    features_tensor = torch.cat(feats_list, dim=0)
    logits_tensor = torch.cat(logits_list, dim=0)
    probs = torch.softmax(logits_tensor.double(), dim=1)[:, 1].numpy()

    roc_auc = float(roc_auc_score(y_true, probs))
    pr_auc = float(average_precision_score(y_true, probs))

    at_05 = metrics_at_threshold(y_true, probs, is_gray, 0.5)
    at_05["roc_auc"] = roc_auc
    at_05["pr_auc"] = pr_auc

    precisions, recalls, thresholds = precision_recall_curve(y_true, probs)
    f1s = 2.0 * precisions[:-1] * recalls[:-1] / np.maximum(precisions[:-1] + recalls[:-1], 1e-12)
    best_idx = int(np.argmax(f1s))
    best_thresh = float(thresholds[best_idx])

    at_f1opt = metrics_at_threshold(y_true, probs, is_gray, best_thresh)
    at_f1opt["roc_auc"] = roc_auc
    at_f1opt["pr_auc"] = pr_auc

    kan_spline_stats, recon_logits = compute_kan_spline_in_grid(model, features_tensor, device)
    max_logit_diff = float((logits_tensor - recon_logits).abs().max().item())

    # Move to CPU for latency benchmark
    lat_1t = measure_cpu_latency(model, img_size=info["img_size"], threads=1, warmup=50, iters=500)
    lat_8t = measure_cpu_latency(model, img_size=info["img_size"], threads=8, warmup=50, iters=500)

    return {
        "name": name,
        "checkpoint_path": str(ckpt_path),
        "best_epoch": int(info.get("best_epoch", 0)),
        "checkpoint_val_acc": float(info.get("best_accuracy", 0.0)),
        "train_time_50ep_sec": float(train_time_sec) if train_time_sec is not None else None,
        "parameters": {
            "total": int(param_counts["total"]),
            "trainable": int(param_counts["trainable"]),
            "non_trainable": int(param_counts["non_trainable"]),
            "cnn": int(param_counts["cnn"]),
            "kan": int(param_counts["kan"]),
        },
        "size_fp32": {
            "bytes": int(fp32_bytes),
            "raw_param_bytes": int(raw_bytes),
            "kB": round(fp32_kb, 4),
            "KiB": round(fp32_kib, 4),
            "MiB": round(fp32_mib, 6),
        },
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "val_f1_opt_threshold": best_thresh,
        "metrics_at_0_5": at_05,
        "metrics_at_val_f1_opt": at_f1opt,
        "kan_spline_in_grid_val": kan_spline_stats,
        "kan_reconstruction_max_abs_diff": max_logit_diff,
        "cpu_latency_batch1": {
            "threads_1": lat_1t,
            "threads_8": lat_8t,
        },
    }


def main():
    parser = argparse.ArgumentParser(description="Stage 3 val-only evaluation")
    parser.add_argument(
        "--spec",
        type=str,
        required=True,
        help="Path to JSON mapping model name -> {checkpoint, train_time_sec}",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=str(REPO_ROOT / "experiment_data" / "stage3_val_summary.json"),
    )
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    device = torch.device(args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu")
    with open(args.spec, "r", encoding="utf-8") as f:
        spec = json.load(f)

    transform = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    val_ds = datasets.ImageFolder(root=str(VAL_DIR), transform=transform)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=(device.type == "cuda"))

    y_true = np.array([label for _, label in val_ds.samples], dtype=np.int64)
    is_gray = compute_near_grayscale_mask(val_ds, threshold=0.04)

    summary = {
        "split": "val",
        "val_dir": str(VAL_DIR),
        "num_val_images": int(len(val_ds)),
        "class_to_idx": val_ds.class_to_idx,
        "num_pos_person": int((y_true == 1).sum()),
        "num_neg_no_person": int((y_true == 0).sum()),
        "near_grayscale_rule": "(max(R,G,B) - min(R,G,B)).max() < 0.04 on [0,1] RGB image",
        "num_near_grayscale": int(is_gray.sum()),
        "num_near_grayscale_neg": int((is_gray & (y_true == 0)).sum()),
        "num_near_grayscale_pos": int((is_gray & (y_true == 1)).sum()),
        "device_eval": str(device),
        "torch_version": torch.__version__,
        "models": {},
    }

    for name, entry in spec.items():
        ckpt = Path(entry["checkpoint"])
        if not ckpt.is_absolute():
            ckpt = REPO_ROOT / ckpt
        train_time_sec = entry.get("train_time_sec")
        print(f"Evaluating {name}: {ckpt}")
        res = evaluate_model(name, ckpt, val_loader, y_true, is_gray, device, train_time_sec)
        summary["models"][name] = res
        m05 = res["metrics_at_0_5"]
        mf1 = res["metrics_at_val_f1_opt"]
        print(
            f"  [{name}] params={res['parameters']['total']} | "
            f"acc@0.5={m05['accuracy']*100:.2f}% F1={m05['person_f1']:.4f} | "
            f"AUC={res['roc_auc']:.6f} PR-AUC={res['pr_auc']:.6f} | "
            f"t*={res['val_f1_opt_threshold']:.4f} acc@t*={mf1['accuracy']*100:.2f}% F1={mf1['person_f1']:.4f} | "
            f"grayFPR@0.5={m05['near_grayscale_fpr']} | "
            f"CPU 1T={res['cpu_latency_batch1']['threads_1']['median_ms']:.2f}ms "
            f"8T={res['cpu_latency_batch1']['threads_8']['median_ms']:.2f}ms"
        )

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved summary to {out_path}")


if __name__ == "__main__":
    main()
