"""Experiment 1: Iso-parameter CNN + MLP control ablation (50 epochs, seed=42).

Replaces 2-layer KAN head with an iso-parameter 2-layer MLP (Linear -> SiLU -> Linear)
while preserving the exact CNN extractor, training recipe, EMA + BN sync, train/val split,
val threshold calibration, single-shot independent_test evaluation, and CPU 1T/8T benchmark.

Strictly self-contained inside gitignored experiment_data/followup_checks/.
Does NOT modify any Git-tracked file.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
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
SRC_DIR = REPO_ROOT / "src"
for p in (str(REPO_ROOT), str(SRC_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import config as cfg
import train as train_mod
from models.kan_model import FastResSEPreprocessor, MBConvSEPreprocessor
from utils.checkpoint import load_model_and_config

BASE_OUT = Path(__file__).resolve().parent
VAL_DIR = REPO_ROOT / "data" / "processed" / "vww_subset" / "val"
IND_TEST_DIR = REPO_ROOT / "data" / "raw" / "coco-pilot" / "images"

VARIANTS = {
    "h1_mlp": {
        "name": "H1-MLP (FastRes-SE-Compact + MLP [32,203,2])",
        "config_file": REPO_ROOT / "configs" / "fastres_se_compact.json",
        "kan_ref_ckpt": (
            REPO_ROOT
            / "experiment_data"
            / "kan_32_12_grid5_deg3_img128_bs64_lr0.002_wd1e-05_do0.05_fastres_se"
            / "models"
            / "kan_person_detector_deploy_fp32.pt"
        ),
        "mlp_hidden": 203,  # 32*203 + 203 + 203*2 + 2 = 7,107 vs 7,112 KAN
    },
    "h3_mlp": {
        "name": "H3-MLP (MBConv-SE-IsoParam + MLP [64,267,2])",
        "config_file": REPO_ROOT / "configs" / "mbconv_se_isoparam.json",
        "kan_ref_ckpt": (
            REPO_ROOT
            / "experiment_data"
            / "kan_64_16_grid5_deg3_img128_bs64_lr0.002_wd1e-05_do0.05_mbconv_se_wcos5"
            / "models"
            / "kan_person_detector_deploy_fp32.pt"
        ),
        "mlp_hidden": 267,  # 64*267 + 267 + 267*2 + 2 = 17,891 vs 17,928 KAN
    },
}


class MLPHead(nn.Module):
    """Iso-parameter 2-layer MLP classification head: Linear -> SiLU -> Linear."""

    def __init__(self, in_dim: int, hidden_dim: int, num_classes: int = 2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim, bias=True),
            nn.SiLU(inplace=True),
            nn.Linear(hidden_dim, num_classes, bias=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class CNNMLPClassifier(nn.Module):
    """Identical CNN preprocessor + iso-parameter 2-layer MLP head."""

    def __init__(
        self,
        preprocessor_type: str,
        feature_dim: int,
        mlp_hidden: int,
        stage_channels=None,
        se_reduction: int = 4,
        mbconv_expand_ratio: int = 2,
        dropout_rate: float = 0.05,
        img_size: int = 128,
        seed: int = 42,
    ):
        super().__init__()
        self.preprocessor_type = preprocessor_type
        self.feature_dim = int(feature_dim)
        self.mlp_hidden = int(mlp_hidden)
        self.img_size = int(img_size)

        if preprocessor_type == "fastres_se":
            self.preprocessor = FastResSEPreprocessor(
                input_channels=3,
                output_features=feature_dim,
                stage_channels=stage_channels,
                se_reduction=se_reduction,
                dropout_rate=dropout_rate,
                img_size=img_size,
            )
        elif preprocessor_type == "mbconv_se":
            self.preprocessor = MBConvSEPreprocessor(
                input_channels=3,
                output_features=feature_dim,
                stage_channels=stage_channels,
                expand_ratio=mbconv_expand_ratio,
                se_reduction=se_reduction,
                dropout_rate=dropout_rate,
                img_size=img_size,
            )
        else:
            raise ValueError(f"Unsupported preprocessor_type: {preprocessor_type}")

        # Mirror MultKAN.__init__ seeding so CNN init matches H1/H3 and DataLoader RNG is seeded identically
        torch.manual_seed(seed)
        self.head = MLPHead(feature_dim, mlp_hidden, num_classes=2)
        train_mod.seed_everything(seed)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.preprocessor(x))

    def get_parameter_count(self) -> Dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        cnn = sum(p.numel() for p in self.preprocessor.parameters())
        mlp = sum(p.numel() for p in self.head.parameters())
        return {
            "total": int(total),
            "trainable": int(trainable),
            "non_trainable": int(total - trainable),
            "cnn": int(cnn),
            "kan": int(mlp),
            "mlp": int(mlp),
        }

    def get_model_size(self) -> float:
        param_bytes = sum(p.nelement() * p.element_size() for p in self.parameters())
        return float(param_bytes / (1024.0 * 1024.0))


def compute_near_grayscale_mask(dataset: datasets.ImageFolder, threshold: float = 0.04) -> np.ndarray:
    is_gray = np.zeros(len(dataset.samples), dtype=bool)
    for idx, (path_str, _) in enumerate(dataset.samples):
        with Image.open(path_str) as img:
            arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
        diff = arr.max(axis=-1) - arr.min(axis=-1)
        is_gray[idx] = bool(diff.max() < threshold)
    return is_gray


def predict_probs(model: nn.Module, loader: DataLoader, device: torch.device) -> Tuple[np.ndarray, np.ndarray]:
    model = model.to(device).eval()
    probs_list, y_list = [], []
    with torch.inference_mode():
        for x, y in loader:
            x = x.to(device, non_blocking=(device.type == "cuda"))
            logits = model(x)
            p = torch.softmax(logits.double(), dim=1)[:, 1].cpu().numpy()
            probs_list.append(p)
            y_list.append(y.numpy())
    return np.concatenate(y_list, axis=0), np.concatenate(probs_list, axis=0)


def metrics_at_threshold(y_true: np.ndarray, probs: np.ndarray, is_gray: np.ndarray, thresh: float) -> Dict[str, Any]:
    preds = (probs >= thresh).astype(np.int64)
    cm = confusion_matrix(y_true, preds, labels=[0, 1])
    tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])
    gray_neg = is_gray & (y_true == 0)
    gray_fp = int((preds[gray_neg] == 1).sum())
    gray_n = int(gray_neg.sum())
    return {
        "threshold": float(thresh),
        "accuracy": float(accuracy_score(y_true, preds)),
        "accuracy_pct": float(accuracy_score(y_true, preds) * 100.0),
        "person_precision": float(precision_score(y_true, preds, pos_label=1, zero_division=0)),
        "person_recall": float(recall_score(y_true, preds, pos_label=1, zero_division=0)),
        "person_f1": float(f1_score(y_true, preds, pos_label=1, zero_division=0)),
        "specificity": float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0,
        "roc_auc": float(roc_auc_score(y_true, probs)),
        "pr_auc": float(average_precision_score(y_true, probs)),
        "brier_score": float(np.mean((probs - y_true) ** 2)),
        "confusion_matrix": [[tn, fp], [fn, tp]],
        "near_grayscale_fpr": float(gray_fp / gray_n) if gray_n > 0 else None,
        "near_grayscale_fp": gray_fp,
        "near_grayscale_neg_count": gray_n,
    }


def benchmark_cpu_b1(model: nn.Module, img_size: int, threads: int, warmup: int = 50, iters: int = 500) -> Dict[str, Any]:
    prev = torch.get_num_threads()
    torch.set_num_threads(threads)
    try:
        m = model.to("cpu").float().eval()
        dummy = torch.randn(1, 3, img_size, img_size, dtype=torch.float32)
        with torch.inference_mode():
            for _ in range(warmup):
                _ = m(dummy)
            times = []
            for _ in range(iters):
                t0 = time.perf_counter()
                _ = m(dummy)
                t1 = time.perf_counter()
                times.append((t1 - t0) * 1000.0)
        arr = np.asarray(times, dtype=np.float64)
        return {
            "threads": int(threads),
            "batch_size": 1,
            "mean_ms": float(arr.mean()),
            "std_ms": float(arr.std()),
            "median_ms": float(np.median(arr)),
            "p95_ms": float(np.percentile(arr, 95)),
            "fps": float(1000.0 / arr.mean()),
        }
    finally:
        torch.set_num_threads(prev)


def run_variant(variant_key: str, skip_train: bool = False) -> Dict[str, Any]:
    spec = VARIANTS[variant_key]
    run_dir = BASE_OUT / "runs" / variant_key
    model_dir = run_dir / "models"
    figure_dir = run_dir / "figures"
    analysis_dir = run_dir / "analysis"
    for d in (model_dir, figure_dir, analysis_dir):
        d.mkdir(parents=True, exist_ok=True)

    # Snapshot and isolate mutable global config dicts in memory
    saved_cfgs = {
        name: copy.deepcopy(getattr(cfg, name))
        for name in ("DATASET_CONFIG", "AUGMENTATION_CONFIG", "PREPROCESSOR_CONFIG", "KAN_CONFIG", "TRAINING_CONFIG")
    }
    try:
        train_mod.load_custom_config(str(spec["config_file"]))
        seed = 42
        train_mod.seed_everything(seed)

        pre_cfg = cfg.PREPROCESSOR_CONFIG
        train_cfg = cfg.TRAINING_CONFIG
        ds_cfg = cfg.DATASET_CONFIG
        aug_cfg = cfg.AUGMENTATION_CONFIG

        model = CNNMLPClassifier(
            preprocessor_type=pre_cfg["preprocessor_type"],
            feature_dim=pre_cfg["output_features"],
            mlp_hidden=spec["mlp_hidden"],
            stage_channels=pre_cfg.get("stage_channels"),
            se_reduction=pre_cfg.get("se_reduction", 4),
            mbconv_expand_ratio=pre_cfg.get("mbconv_expand_ratio", 2),
            dropout_rate=pre_cfg.get("dropout_rate", 0.05),
            img_size=ds_cfg["img_size"],
            seed=seed,
        )
        counts = model.get_parameter_count()
        print(f"\n=== {spec['name']} ===")
        print(f"Params: total={counts['total']} (CNN={counts['cnn']}, MLP={counts['mlp']}, trainable={counts['trainable']})")

        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        best_ckpt_path = model_dir / "kan_person_detector_best.pt"
        deploy_ckpt_path = model_dir / "mlp_deploy_fp32.pt"

        train_time_sec = None
        if not skip_train:
            train_tf = train_mod.get_transforms(aug_cfg, is_training=True)
            val_tf = train_mod.get_transforms(aug_cfg, is_training=False)
            train_ds = datasets.ImageFolder(Path(ds_cfg["subset_dir"]) / "train", transform=train_tf)
            val_ds = datasets.ImageFolder(Path(ds_cfg["subset_dir"]) / "val", transform=val_tf)
            class_weights = train_mod.compute_class_weights(train_ds)

            num_workers = train_cfg["num_workers"]
            pin_memory = device.type == "cuda"
            prefetch = 2 if device.type == "cuda" else None
            train_loader = DataLoader(
                train_ds,
                batch_size=train_cfg["batch_size"],
                shuffle=True,
                num_workers=num_workers,
                pin_memory=pin_memory,
                persistent_workers=(num_workers > 0),
                prefetch_factor=prefetch if num_workers > 0 else None,
            )
            val_loader = DataLoader(
                val_ds,
                batch_size=train_cfg["val_batch_size"],
                shuffle=False,
                num_workers=num_workers,
                pin_memory=pin_memory,
                persistent_workers=(num_workers > 0),
                prefetch_factor=prefetch if num_workers > 0 else None,
            )

            model = model.to(device)
            ema = train_mod.EMA(model, decay=train_cfg["ema_decay"], device=device)
            criterion = nn.CrossEntropyLoss(
                weight=class_weights.to(device),
                label_smoothing=train_cfg.get("label_smoothing", 0.0),
            )
            optimizer = train_mod.get_optimizer(
                train_cfg["optimizer"],
                model.parameters(),
                train_cfg["learning_rate"],
                train_cfg["weight_decay"],
            )
            scheduler = train_mod.get_scheduler(
                train_cfg["lr_scheduler"],
                optimizer,
                train_cfg["epochs"],
                steps_per_epoch=len(train_loader),
                factor=train_cfg.get("lr_factor", 0.5),
                patience=train_cfg.get("lr_patience", 3),
                warmup_epochs=train_cfg.get("warmup_epochs", 0),
            )

            t0 = time.time()
            train_mod.train_single_run(
                model=model,
                train_loader=train_loader,
                val_loader=val_loader,
                criterion=criterion,
                optimizer=optimizer,
                scheduler=scheduler,
                device=device,
                model_dir=model_dir,
                figure_dir=figure_dir,
                epochs=train_cfg["epochs"],
                patience=train_cfg["early_stopping_patience"],
                mixup_cutmix=None,
                gradient_clip_val=train_cfg.get("gradient_clip_val", 1.0),
                ema=ema,
                use_amp=False,
                scaler=None,
            )
            train_time_sec = float(time.time() - t0)

        # Load best checkpoint and export clean deploy payload
        raw_ckpt = torch.load(best_ckpt_path, map_location="cpu", weights_only=True)
        eval_model = CNNMLPClassifier(
            preprocessor_type=pre_cfg["preprocessor_type"],
            feature_dim=pre_cfg["output_features"],
            mlp_hidden=spec["mlp_hidden"],
            stage_channels=pre_cfg.get("stage_channels"),
            se_reduction=pre_cfg.get("se_reduction", 4),
            mbconv_expand_ratio=pre_cfg.get("mbconv_expand_ratio", 2),
            dropout_rate=pre_cfg.get("dropout_rate", 0.05),
            img_size=ds_cfg["img_size"],
            seed=seed,
        )
        eval_model.load_state_dict(raw_ckpt["model_state_dict"])
        eval_model.eval()
        best_epoch = int(raw_ckpt.get("epoch", 0))

        # Eval on val + compute frozen t*
        eval_tf = transforms.Compose([
            transforms.Resize((128, 128)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        val_ds_eval = datasets.ImageFolder(str(VAL_DIR), transform=eval_tf)
        val_loader_eval = DataLoader(val_ds_eval, batch_size=64, shuffle=False, num_workers=2, pin_memory=(device.type == "cuda"))
        val_gray = compute_near_grayscale_mask(val_ds_eval)
        val_y, val_probs = predict_probs(eval_model, val_loader_eval, device)

        prec, rec, threshs = precision_recall_curve(val_y, val_probs)
        f1s = 2.0 * prec[:-1] * rec[:-1] / np.maximum(prec[:-1] + rec[:-1], 1e-12)
        t_star = float(threshs[int(np.argmax(f1s))])

        val_m05 = metrics_at_threshold(val_y, val_probs, val_gray, 0.5)
        val_mt = metrics_at_threshold(val_y, val_probs, val_gray, t_star)

        # Save clean deploy checkpoint (matching export_deploy structure)
        clean_sd = {k: v.detach().cpu().float().clone() if v.is_floating_point() else v.detach().cpu().clone() for k, v in raw_ckpt["model_state_dict"].items()}
        torch.save({
            "model_state_dict": clean_sd,
            "model_info": {"best_epoch": best_epoch, "parameters": counts},
            "frozen_threshold_f1_opt": t_star,
            "threshold_default": 0.5,
        }, deploy_ckpt_path)

        # Single-shot independent_test evaluation
        test_ds_eval = datasets.ImageFolder(str(IND_TEST_DIR), transform=eval_tf)
        test_loader_eval = DataLoader(test_ds_eval, batch_size=64, shuffle=False, num_workers=2, pin_memory=(device.type == "cuda"))
        test_gray = compute_near_grayscale_mask(test_ds_eval)
        test_y, test_probs = predict_probs(eval_model, test_loader_eval, device)

        test_m05 = metrics_at_threshold(test_y, test_probs, test_gray, 0.5)
        test_mt = metrics_at_threshold(test_y, test_probs, test_gray, t_star)

        # Paired CPU 1T/8T latency benchmark (MLP vs KAN reference in same idle process)
        kan_ref_model, _ = load_model_and_config(str(spec["kan_ref_ckpt"]), map_location="cpu")
        mlp_cpu_1t = benchmark_cpu_b1(eval_model, 128, threads=1, warmup=50, iters=500)
        mlp_cpu_8t = benchmark_cpu_b1(eval_model, 128, threads=8, warmup=50, iters=500)
        kan_cpu_1t = benchmark_cpu_b1(kan_ref_model, 128, threads=1, warmup=50, iters=500)
        kan_cpu_8t = benchmark_cpu_b1(kan_ref_model, 128, threads=8, warmup=50, iters=500)

        out = {
            "variant": variant_key,
            "name": spec["name"],
            "seed": seed,
            "best_epoch": best_epoch,
            "train_time_sec": train_time_sec,
            "parameters": counts,
            "fp32_ram_bytes": int(counts["total"] * 4),
            "deploy_disk_bytes": int(os.path.getsize(deploy_ckpt_path)),
            "val_f1_opt_threshold": t_star,
            "val": {"at_0_5": val_m05, "at_t_star": val_mt},
            "independent_test": {"at_0_5": test_m05, "at_t_star": test_mt},
            "cpu_latency_batch1": {
                "mlp_1T": mlp_cpu_1t,
                "mlp_8T": mlp_cpu_8t,
                "kan_ref_1T": kan_cpu_1t,
                "kan_ref_8T": kan_cpu_8t,
            },
        }

        res_path = BASE_OUT / "results" / f"exp1_{variant_key}.json"
        res_path.parent.mkdir(parents=True, exist_ok=True)
        with open(res_path, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)
        np.savez_compressed(
            BASE_OUT / "results" / f"exp1_{variant_key}_preds.npz",
            val_y=val_y,
            val_probs=val_probs,
            test_y=test_y,
            test_probs=test_probs,
        )
        print(
            f"Saved {res_path}\n"
            f"  [VAL]  ep={best_epoch} Acc@0.5={val_m05['accuracy_pct']:.2f}% AUC={val_m05['roc_auc']:.6f} GrayFPR@0.5={val_m05['near_grayscale_fpr']:.4f}\n"
            f"  [TEST] Acc@0.5={test_m05['accuracy_pct']:.2f}% Acc@t*={test_mt['accuracy_pct']:.2f}% AUC={test_m05['roc_auc']:.6f} GrayFPR@0.5={test_m05['near_grayscale_fpr']:.4f}\n"
            f"  [CPU]  MLP 1T={mlp_cpu_1t['median_ms']:.3f}ms / 8T={mlp_cpu_8t['median_ms']:.3f}ms | KAN 1T={kan_cpu_1t['median_ms']:.3f}ms / 8T={kan_cpu_8t['median_ms']:.3f}ms"
        )
        return out
    finally:
        for name, orig in saved_cfgs.items():
            target = getattr(cfg, name)
            target.clear()
            target.update(orig)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=list(VARIANTS.keys()), default="h1_mlp")
    parser.add_argument("--skip_train", action="store_true")
    args = parser.parse_args()
    run_variant(args.variant, skip_train=args.skip_train)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
