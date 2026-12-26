"""Experiment 2: Multi-seed stability verification (seeds 43 & 44 vs Stage 3 seed 42).

Runs H2 (fastres_se_wide) and H3 (mbconv_se_isoparam) with seeds 43 and 44 via
the unmodified src/train.py pipeline (redirecting config.OUTPUT_DIR in-process to
gitignored experiment_data/followup_checks/runs/). Ensures BOTH dataset_config.random_seed
and kan_config.seed are updated to the target seed so MultKAN.__init__ does not reset
RNG back to 42.

Strictly self-contained inside gitignored experiment_data/followup_checks/.
Does NOT modify any Git-tracked file.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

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
SRC_DIR = REPO_ROOT / "src"
for p in (str(REPO_ROOT), str(SRC_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import config as cfg
import train as train_mod
from utils.checkpoint import load_model_and_config

BASE_OUT = Path(__file__).resolve().parent
VAL_DIR = REPO_ROOT / "data" / "processed" / "vww_subset" / "val"
IND_TEST_DIR = REPO_ROOT / "data" / "raw" / "coco-pilot" / "images"
STAGE3_VAL_JSON = REPO_ROOT / "experiment_data" / "stage3_val_summary.json"
STAGE3_TEST_JSON = REPO_ROOT / "experiment_data" / "stage3_final_eval" / "independent_test_stage3_metrics.json"

MODELS = {
    "fastres_se_wide": {
        "stage3_key": "H2",
        "base_config": REPO_ROOT / "configs" / "fastres_se_wide.json",
    },
    "mbconv_se_isoparam": {
        "stage3_key": "H3",
        "base_config": REPO_ROOT / "configs" / "mbconv_se_isoparam.json",
    },
}


def compute_near_grayscale_mask(dataset: datasets.ImageFolder, threshold: float = 0.04) -> np.ndarray:
    is_gray = np.zeros(len(dataset.samples), dtype=bool)
    for idx, (path_str, _) in enumerate(dataset.samples):
        with Image.open(path_str) as img:
            arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
        diff = arr.max(axis=-1) - arr.min(axis=-1)
        is_gray[idx] = bool(diff.max() < threshold)
    return is_gray


def predict_probs(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> Tuple[np.ndarray, np.ndarray]:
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


def run_single_seed(model_key: str, seed: int, skip_train: bool = False) -> Dict[str, Any]:
    spec = MODELS[model_key]
    with open(spec["base_config"], "r", encoding="utf-8") as f:
        cfg_data = json.load(f)

    # Set BOTH dataset_config.random_seed AND kan_config.seed to `seed`!
    cfg_data["dataset_config"]["random_seed"] = int(seed)
    cfg_data["kan_config"]["seed"] = int(seed)

    cfg_out = BASE_OUT / "configs" / f"{model_key}_seed{seed}.json"
    cfg_out.parent.mkdir(parents=True, exist_ok=True)
    with open(cfg_out, "w", encoding="utf-8") as f:
        json.dump(cfg_data, f, indent=2)

    run_output_dir = BASE_OUT / "runs" / f"{model_key}_seed{seed}"
    run_output_dir.mkdir(parents=True, exist_ok=True)

    # Snapshot config dicts & OUTPUT_DIR
    saved_output_dir = cfg.OUTPUT_DIR
    saved_cfgs = {
        name: copy.deepcopy(getattr(cfg, name))
        for name in ("DATASET_CONFIG", "AUGMENTATION_CONFIG", "PREPROCESSOR_CONFIG", "KAN_CONFIG", "TRAINING_CONFIG")
    }
    train_time_sec = None
    try:
        cfg.OUTPUT_DIR = run_output_dir
        if not skip_train:
            t0 = time.time()
            train_mod.main([
                "--config", str(cfg_out),
                "--seed", str(seed),
                "--device", "cuda",
                "--precision", "float32",
            ])
            train_time_sec = float(time.time() - t0)
        else:
            train_mod.load_custom_config(str(cfg_out))
        exp_dir = cfg.get_experiment_paths(create_dirs=False)["experiment_dir"]
        best_ckpt = exp_dir / "models" / "kan_person_detector_best.pt"
    finally:
        cfg.OUTPUT_DIR = saved_output_dir
        for name, orig in saved_cfgs.items():
            target = getattr(cfg, name)
            target.clear()
            target.update(orig)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model, info = load_model_and_config(str(best_ckpt), map_location="cpu")
    model.eval()
    best_epoch = int(info.get("best_epoch", 0))

    eval_tf = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    # 1. Validation evaluation + threshold calibration (Zero Test Leakage)
    val_ds = datasets.ImageFolder(str(VAL_DIR), transform=eval_tf)
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False, num_workers=2, pin_memory=(device.type == "cuda"))
    val_gray = compute_near_grayscale_mask(val_ds)
    val_y, val_probs = predict_probs(model, val_loader, device)

    prec, rec, threshs = precision_recall_curve(val_y, val_probs)
    f1s = 2.0 * prec[:-1] * rec[:-1] / np.maximum(prec[:-1] + rec[:-1], 1e-12)
    t_star = float(threshs[int(np.argmax(f1s))])

    val_m05 = metrics_at_threshold(val_y, val_probs, val_gray, 0.5)
    val_mt = metrics_at_threshold(val_y, val_probs, val_gray, t_star)

    # 2. Single-shot independent_test evaluation
    test_ds = datasets.ImageFolder(str(IND_TEST_DIR), transform=eval_tf)
    test_loader = DataLoader(test_ds, batch_size=64, shuffle=False, num_workers=2, pin_memory=(device.type == "cuda"))
    test_gray = compute_near_grayscale_mask(test_ds)
    test_y, test_probs = predict_probs(model, test_loader, device)

    test_m05 = metrics_at_threshold(test_y, test_probs, test_gray, 0.5)
    test_mt = metrics_at_threshold(test_y, test_probs, test_gray, t_star)

    res = {
        "model": model_key,
        "stage3_alias": spec["stage3_key"],
        "seed": int(seed),
        "checkpoint": str(best_ckpt),
        "best_epoch": best_epoch,
        "train_time_sec": train_time_sec,
        "val_f1_opt_threshold": t_star,
        "val": {"at_0_5": val_m05, "at_t_star": val_mt},
        "independent_test": {"at_0_5": test_m05, "at_t_star": test_mt},
    }

    out_path = BASE_OUT / "results" / f"exp2_{model_key}_seed{seed}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    np.savez_compressed(
        BASE_OUT / "results" / f"exp2_{model_key}_seed{seed}_preds.npz",
        val_y=val_y,
        val_probs=val_probs,
        test_y=test_y,
        test_probs=test_probs,
    )
    print(
        f"[{model_key} seed={seed}] ep={best_epoch} t*={t_star:.4f} | "
        f"val Acc@0.5={val_m05['accuracy_pct']:.2f}% AUC={val_m05['roc_auc']:.6f} | "
        f"test Acc@0.5={test_m05['accuracy_pct']:.2f}% Acc@t*={test_mt['accuracy_pct']:.2f}% "
        f"AUC={test_m05['roc_auc']:.6f} GrayFPR@0.5={test_m05['near_grayscale_fpr']:.4f}"
    )
    return res


def extract_seed42_entry(model_key: str) -> Dict[str, Any]:
    s3_key = MODELS[model_key]["stage3_key"]
    with open(STAGE3_VAL_JSON, "r", encoding="utf-8") as f:
        val_sum = json.load(f)["models"][s3_key]
    with open(STAGE3_TEST_JSON, "r", encoding="utf-8") as f:
        test_sum = json.load(f)["models"][s3_key]

    def _norm_test(m: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "threshold": float(m["threshold"]),
            "accuracy": float(m["accuracy"]),
            "accuracy_pct": float(m["accuracy_pct"]),
            "person_precision": float(m["person"]["precision"]),
            "person_recall": float(m["person"]["recall"]),
            "person_f1": float(m["person"]["f1"]),
            "specificity": float(m["specificity"]),
            "roc_auc": float(m["roc_auc"]),
            "pr_auc": float(m["pr_auc"]),
            "brier_score": float(m["brier_score"]),
            "confusion_matrix": m["confusion_matrix"],
            "near_grayscale_fpr": float(m["near_grayscale_fpr"]),
            "near_grayscale_fp": int(m["near_grayscale_fp"]),
            "near_grayscale_neg_count": int(m["near_grayscale_neg_count"]),
        }

    def _norm_val(m: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "threshold": float(m["threshold"]),
            "accuracy": float(m["accuracy"]),
            "accuracy_pct": float(m["accuracy"] * 100.0),
            "person_precision": float(m["person_precision"]),
            "person_recall": float(m["person_recall"]),
            "person_f1": float(m["person_f1"]),
            "specificity": float(m["no_person_recall"]),
            "roc_auc": float(m["roc_auc"]),
            "pr_auc": float(m["pr_auc"]),
            "confusion_matrix": m["confusion_matrix"],
            "near_grayscale_fpr": float(m["near_grayscale_fpr"]),
            "near_grayscale_fp": int(m["near_grayscale_fp"]),
            "near_grayscale_neg_count": int(m["near_grayscale_neg_count"]),
        }

    return {
        "model": model_key,
        "stage3_alias": s3_key,
        "seed": 42,
        "checkpoint": val_sum["checkpoint_path"],
        "best_epoch": int(val_sum["best_epoch"]),
        "train_time_sec": val_sum.get("train_time_50ep_sec"),
        "val_f1_opt_threshold": float(val_sum["val_f1_opt_threshold"]),
        "val": {
            "at_0_5": _norm_val(val_sum["metrics_at_0_5"]),
            "at_t_star": _norm_val(val_sum["metrics_at_val_f1_opt"]),
        },
        "independent_test": {
            "at_0_5": _norm_test(test_sum["metrics_at_0_5"]),
            "at_t_star": _norm_test(test_sum["metrics_at_frozen_val_f1_opt"]),
        },
    }


def summarize_all() -> Dict[str, Any]:
    summary: Dict[str, Any] = {"seeds": [42, 43, 44], "std_ddof": 1, "models": {}}
    metric_keys = [
        "accuracy_pct",
        "person_precision",
        "person_recall",
        "person_f1",
        "specificity",
        "roc_auc",
        "pr_auc",
        "near_grayscale_fpr",
    ]
    for model_key in MODELS:
        runs: List[Dict[str, Any]] = [extract_seed42_entry(model_key)]
        for seed in (43, 44):
            p = BASE_OUT / "results" / f"exp2_{model_key}_seed{seed}.json"
            with open(p, "r", encoding="utf-8") as f:
                runs.append(json.load(f))

        agg: Dict[str, Any] = {"per_seed": runs, "val": {}, "independent_test": {}}
        for split in ("val", "independent_test"):
            for regime in ("at_0_5", "at_t_star"):
                reg_stats: Dict[str, Any] = {}
                for k in metric_keys:
                    vals = [float(r[split][regime][k]) for r in runs]
                    reg_stats[k] = {
                        "values": vals,
                        "mean": float(np.mean(vals)),
                        "std": float(np.std(vals, ddof=1)),
                        "min": float(np.min(vals)),
                        "max": float(np.max(vals)),
                    }
                agg[split][regime] = reg_stats
        t_vals = [float(r["val_f1_opt_threshold"]) for r in runs]
        agg["val_f1_opt_threshold"] = {
            "values": t_vals,
            "mean": float(np.mean(t_vals)),
            "std": float(np.std(t_vals, ddof=1)),
        }
        summary["models"][model_key] = agg

    out_path = BASE_OUT / "results" / "exp2_multiseed_summary.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved multi-seed summary to {out_path}")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=list(MODELS.keys()), default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--skip_train", action="store_true")
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()

    if args.model is not None and args.seed is not None:
        run_single_seed(args.model, args.seed, skip_train=args.skip_train)
    if args.summarize:
        summarize_all()
    if args.model is None and not args.summarize:
        parser.error("Specify --model and --seed, or --summarize")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
