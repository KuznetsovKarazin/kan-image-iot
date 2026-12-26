"""
Single-shot final evaluation of Baseline, H1, H2, and H3 on frozen `independent_test`
(data/raw/coco-pilot/images, 4,000 images: 2,000 person + 2,000 no_person).

Methodological guarantee (Zero Test Tuning):
Every model is evaluated strictly at two pre-frozen thresholds:
  1. Standard 0.500000
  2. Frozen `val_f1_opt_threshold` from `experiment_data/stage3_val_summary.json`
"""

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from PIL import Image
from scipy.stats import binomtest, rankdata
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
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

from analyze import load_model_and_config
from export_deploy import DEPLOY_FILENAME

Z_95 = 1.959963984540054
DEFAULT_VAL_SUMMARY = REPO_ROOT / "experiment_data" / "stage3_val_summary.json"
DEFAULT_BASELINE_REF = REPO_ROOT / "experiment_data" / "independent_test_baseline_metrics.json"
DEFAULT_IND_TEST_DIR = REPO_ROOT / "data" / "raw" / "coco-pilot" / "images"
DEFAULT_OUT_DIR = REPO_ROOT / "experiment_data" / "stage3_final_eval"

MODEL_ORDER = ["Baseline", "H1", "H2", "H3"]
COMPARISON_PAIRS: List[Tuple[str, str]] = [
    ("H1", "Baseline"),
    ("H2", "Baseline"),
    ("H3", "Baseline"),
    ("H2", "H1"),
    ("H3", "H1"),
    ("H3", "H2"),
]


def wilson_ci(k: int, n: int, z: float = Z_95) -> Dict[str, float | int]:
    """Compute Wilson score 95% confidence interval for binomial proportion k / n."""
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)) / denom
    return {
        "estimate": float(p),
        "ci_low": float(center - half),
        "ci_high": float(center + half),
        "k": int(k),
        "n": int(n),
    }


def compute_ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 15) -> float:
    """Standard top-label confidence Expected Calibration Error (Guo et al., 2017)."""
    conf = np.maximum(probs, 1.0 - probs)
    preds = (probs >= 0.5).astype(np.int64)
    correct = (preds == y_true).astype(np.float64)
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        if i == n_bins - 1:
            mask = (conf >= bin_edges[i]) & (conf <= bin_edges[i + 1])
        else:
            mask = (conf >= bin_edges[i]) & (conf < bin_edges[i + 1])
        count = int(mask.sum())
        if count > 0:
            ece += (count / n) * abs(float(correct[mask].mean()) - float(conf[mask].mean()))
    return float(ece)


def compute_positive_class_ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 15) -> float:
    """Positive-class probability calibration error over [0, 1] bins."""
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        if i == n_bins - 1:
            mask = (probs >= bin_edges[i]) & (probs <= bin_edges[i + 1])
        else:
            mask = (probs >= bin_edges[i]) & (probs < bin_edges[i + 1])
        count = int(mask.sum())
        if count > 0:
            ece += (count / n) * abs(float(y_true[mask].mean()) - float(probs[mask].mean()))
    return float(ece)


def compute_near_grayscale_mask(dataset: datasets.ImageFolder, threshold: float = 0.04) -> np.ndarray:
    """Exact Stage 3 rule: (max(R,G,B) - min(R,G,B)).max() < 0.04 on [0,1] RGB."""
    is_gray = np.zeros(len(dataset.samples), dtype=bool)
    for idx, (path_str, _) in enumerate(dataset.samples):
        arr = np.asarray(Image.open(path_str).convert("RGB"), dtype=np.float32) / 255.0
        diff = arr.max(axis=-1) - arr.min(axis=-1)
        is_gray[idx] = bool(diff.max() < threshold)
    return is_gray


def predict_probs(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> Tuple[np.ndarray, np.ndarray]:
    """Run deterministic inference and return (y_true, p_person_float64)."""
    model = model.to(device).eval()
    probs_list: List[np.ndarray] = []
    targets_list: List[np.ndarray] = []
    with torch.inference_mode():
        for x, y in loader:
            x = x.to(device, non_blocking=(device.type == "cuda"))
            logits = model(x)
            p = torch.softmax(logits.double(), dim=1)[:, 1].cpu().numpy()
            probs_list.append(p)
            targets_list.append(y.numpy())
    return np.concatenate(targets_list, axis=0), np.concatenate(probs_list, axis=0)


def metrics_at_threshold(
    y_true: np.ndarray,
    probs: np.ndarray,
    is_gray: np.ndarray,
    thresh: float,
    roc_auc: float,
    pr_auc: float,
    brier_score: float,
    ece_15bin: float,
    ece_10bin: float,
    ece_15bin_pos: float,
    ece_10bin_pos: float,
) -> Dict:
    preds = (probs >= thresh).astype(np.int64)
    cm = confusion_matrix(y_true, preds, labels=[0, 1])
    tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])

    p_prec = float(precision_score(y_true, preds, pos_label=1, zero_division=0))
    p_rec = float(recall_score(y_true, preds, pos_label=1, zero_division=0))
    p_f1 = float(f1_score(y_true, preds, pos_label=1, zero_division=0))

    n_prec = float(precision_score(y_true, preds, pos_label=0, zero_division=0))
    n_rec = float(recall_score(y_true, preds, pos_label=0, zero_division=0))
    n_f1 = float(f1_score(y_true, preds, pos_label=0, zero_division=0))

    acc = float(accuracy_score(y_true, preds))
    macro_f1 = float(0.5 * (p_f1 + n_f1))

    gray_neg_mask = is_gray & (y_true == 0)
    gray_neg_count = int(gray_neg_mask.sum())
    gray_fp = int((preds[gray_neg_mask] == 1).sum()) if gray_neg_count > 0 else 0
    near_grayscale_fpr = float(gray_fp / gray_neg_count) if gray_neg_count > 0 else None

    n_total = int(len(y_true))
    n_pos = int((y_true == 1).sum())
    n_neg = int((y_true == 0).sum())

    return {
        "threshold": float(thresh),
        "total_samples": n_total,
        "accuracy": acc,
        "accuracy_pct": acc * 100.0,
        "person": {
            "precision": p_prec,
            "recall": p_rec,
            "f1": p_f1,
            "support": n_pos,
        },
        "no_person": {
            "precision": n_prec,
            "recall": n_rec,
            "f1": n_f1,
            "support": n_neg,
        },
        "macro_f1": macro_f1,
        "specificity": n_rec,
        "roc_auc": float(roc_auc),
        "pr_auc": float(pr_auc),
        "brier_score": float(brier_score),
        "ece_15bin": float(ece_15bin),
        "ece_10bin": float(ece_10bin),
        "ece_15bin_positive_class": float(ece_15bin_pos),
        "ece_10bin_positive_class": float(ece_10bin_pos),
        "confusion_matrix": [[tn, fp], [fn, tp]],
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "near_grayscale_fpr": near_grayscale_fpr,
        "near_grayscale_fp": gray_fp,
        "near_grayscale_neg_count": gray_neg_count,
        "wilson_ci_95": {
            "accuracy": wilson_ci(tp + tn, n_total),
            "person_recall": wilson_ci(tp, n_pos),
            "specificity": wilson_ci(tn, n_neg),
        },
    }


def verify_baseline_parity(baseline_res: Dict, ref_path: Path) -> None:
    """Assert 100% parity with experiment_data/independent_test_baseline_metrics.json."""
    with open(ref_path, "r", encoding="utf-8") as f:
        ref = json.load(f)["independent_test"]

    m05 = baseline_res["metrics_at_0_5"]
    mf1 = baseline_res["metrics_at_frozen_val_f1_opt"]

    assert m05["confusion_matrix"] == [[1756, 244], [504, 1496]], f"Unexpected Baseline CM@0.5: {m05['confusion_matrix']}"
    assert mf1["confusion_matrix"] == [[1569, 431], [332, 1668]], f"Unexpected Baseline CM@t*: {mf1['confusion_matrix']}"
    assert abs(baseline_res["roc_auc"] - 0.897609) < 1e-6, f"Unexpected Baseline ROC-AUC: {baseline_res['roc_auc']}"
    assert m05["confusion_matrix"] == ref["threshold_0_5"]["confusion_matrix"]
    assert mf1["confusion_matrix"] == ref["threshold_val_f1_opt"]["confusion_matrix"]

    for key in ("accuracy", "person_recall"):
        assert abs(m05["wilson_ci_95"][key]["ci_low"] - ref["threshold_0_5"]["wilson_ci_95"][key]["ci_low"]) < 1e-12
        assert abs(m05["wilson_ci_95"][key]["ci_high"] - ref["threshold_0_5"]["wilson_ci_95"][key]["ci_high"]) < 1e-12
        assert abs(mf1["wilson_ci_95"][key]["ci_low"] - ref["threshold_val_f1_opt"]["wilson_ci_95"][key]["ci_low"]) < 1e-12
        assert abs(mf1["wilson_ci_95"][key]["ci_high"] - ref["threshold_val_f1_opt"]["wilson_ci_95"][key]["ci_high"]) < 1e-12


def fast_roc_auc_batch(y_batch: np.ndarray, p_batch: np.ndarray) -> np.ndarray:
    """Vectorized Mann-Whitney ROC-AUC with exact average-rank tie handling."""
    ranks = rankdata(p_batch, method="average", axis=1)
    n_pos = y_batch.sum(axis=1).astype(np.float64)
    n_neg = float(y_batch.shape[1]) - n_pos
    sum_ranks_pos = (ranks * y_batch).sum(axis=1)
    return (sum_ranks_pos - n_pos * (n_pos + 1.0) / 2.0) / (n_pos * n_neg)


def summarize_bootstrap_deltas(point_delta: float, boot_deltas: np.ndarray) -> Dict[str, float | str | int]:
    """Compute bootstrap mean, std, 95% percentile CI, and two-sided p-value."""
    b_count = int(len(boot_deltas))
    p_le = float(np.mean(boot_deltas <= 0.0))
    p_ge = float(np.mean(boot_deltas >= 0.0))
    p_val = float(min(1.0, 2.0 * min(p_le, p_ge)))
    n_cross = int(min(np.sum(boot_deltas <= 0.0), np.sum(boot_deltas >= 0.0)))
    note = f"< {1.0 / b_count:.0e} (0/{b_count} resamples cross zero)" if n_cross == 0 else f"{n_cross}/{b_count} resamples cross or touch zero"
    return {
        "point_delta": float(point_delta),
        "bootstrap_mean": float(np.mean(boot_deltas)),
        "bootstrap_std": float(np.std(boot_deltas, ddof=1)),
        "ci_low": float(np.percentile(boot_deltas, 2.5)),
        "ci_high": float(np.percentile(boot_deltas, 97.5)),
        "p_value": p_val,
        "p_value_note": note,
        "n_bootstrap": b_count,
    }


def mcnemar_test(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> Dict[str, float | int]:
    """Exact binomial McNemar test for paired correctness of model A vs model B."""
    correct_a = (pred_a == y_true)
    correct_b = (pred_b == y_true)
    b = int(np.sum(correct_b & (~correct_a)))  # B correct, A wrong
    c = int(np.sum((~correct_b) & correct_a))  # B wrong, A correct
    disc = b + c
    if disc > 0:
        p_val = float(binomtest(min(b, c), disc, 0.5, alternative="two-sided").pvalue)
        chi2_cc = float((max(0, abs(b - c) - 1) ** 2) / disc)
        chi2_uncorr = float(((b - c) ** 2) / disc)
    else:
        p_val = 1.0
        chi2_cc = 0.0
        chi2_uncorr = 0.0
    return {
        "b_ref_correct_cand_wrong": b,
        "c_ref_wrong_cand_correct": c,
        "discordant_total": disc,
        "mcnemar_chi2": chi2_cc,
        "mcnemar_chi2_uncorrected": chi2_uncorr,
        "exact_p_value": p_val,
    }


def compute_pairwise_significance(
    y_true: np.ndarray,
    probs_map: Dict[str, np.ndarray],
    thresholds_map: Dict[str, float],
    n_bootstrap: int = 10_000,
    seed: int = 42,
) -> Dict:
    """Compute paired bootstrap (B=10,000, seed=42) and exact McNemar tests for all target pairs."""
    n = len(y_true)
    rng = np.random.default_rng(seed)
    idx_all = rng.integers(0, n, size=(n_bootstrap, n), dtype=np.int32)

    # Verify vectorized ROC-AUC agrees with sklearn on the full sample
    for name, probs in probs_map.items():
        auc_fast = float(fast_roc_auc_batch(y_true[None, :], probs[None, :])[0])
        auc_sk = float(roc_auc_score(y_true, probs))
        assert abs(auc_fast - auc_sk) < 1e-12, f"Fast AUC mismatch for {name}: {auc_fast} vs {auc_sk}"

    # Precompute ROC-AUC bootstrap series per model (threshold-independent)
    chunk_size = 500
    boot_auc: Dict[str, np.ndarray] = {name: np.empty(n_bootstrap, dtype=np.float64) for name in MODEL_ORDER}
    for start in range(0, n_bootstrap, chunk_size):
        end = min(start + chunk_size, n_bootstrap)
        chunk_idx = idx_all[start:end]
        y_b = y_true[chunk_idx]
        for name in MODEL_ORDER:
            p_b = probs_map[name][chunk_idx]
            boot_auc[name][start:end] = fast_roc_auc_batch(y_b, p_b)

    def _binary_boot(preds: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        acc_arr = np.empty(n_bootstrap, dtype=np.float64)
        rec_arr = np.empty(n_bootstrap, dtype=np.float64)
        f1_arr = np.empty(n_bootstrap, dtype=np.float64)
        for start in range(0, n_bootstrap, chunk_size):
            end = min(start + chunk_size, n_bootstrap)
            chunk_idx = idx_all[start:end]
            y_b = y_true[chunk_idx]
            pr_b = preds[chunk_idx]
            tp = ((pr_b == 1) & (y_b == 1)).sum(axis=1).astype(np.float64)
            fp = ((pr_b == 1) & (y_b == 0)).sum(axis=1).astype(np.float64)
            fn = ((pr_b == 0) & (y_b == 1)).sum(axis=1).astype(np.float64)
            tn = ((pr_b == 0) & (y_b == 0)).sum(axis=1).astype(np.float64)
            acc_arr[start:end] = (tp + tn) / float(n)
            rec_arr[start:end] = tp / np.maximum(tp + fn, 1.0)
            f1_arr[start:end] = (2.0 * tp) / np.maximum(2.0 * tp + fp + fn, 1.0)
        return acc_arr, rec_arr, f1_arr

    boot_bin: Dict[str, Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]]] = {
        "at_0_5": {},
        "at_frozen_val_f1_opt": {},
    }
    preds_map: Dict[str, Dict[str, np.ndarray]] = {
        "at_0_5": {},
        "at_frozen_val_f1_opt": {},
    }
    for name in MODEL_ORDER:
        p05 = (probs_map[name] >= 0.5).astype(np.int64)
        pt = (probs_map[name] >= thresholds_map[name]).astype(np.int64)
        preds_map["at_0_5"][name] = p05
        preds_map["at_frozen_val_f1_opt"][name] = pt
        boot_bin["at_0_5"][name] = _binary_boot(p05)
        boot_bin["at_frozen_val_f1_opt"][name] = _binary_boot(pt)

    pos_mask = y_true == 1
    results: Dict[str, Dict] = {}
    for cand, ref in COMPARISON_PAIRS:
        pair_key = f"{cand}_vs_{ref}"
        auc_delta_pt = float(roc_auc_score(y_true, probs_map[cand]) - roc_auc_score(y_true, probs_map[ref]))
        roc_auc_boot = summarize_bootstrap_deltas(auc_delta_pt, boot_auc[cand] - boot_auc[ref])

        pair_entry: Dict[str, Dict] = {
            "candidate": cand,
            "reference": ref,
            "delta_roc_auc": roc_auc_boot,
        }

        for regime in ("at_0_5", "at_frozen_val_f1_opt"):
            pred_c = preds_map[regime][cand]
            pred_r = preds_map[regime][ref]

            pt_acc = float(accuracy_score(y_true, pred_c) - accuracy_score(y_true, pred_r))
            pt_rec = float(recall_score(y_true, pred_c, pos_label=1) - recall_score(y_true, pred_r, pos_label=1))
            pt_f1 = float(f1_score(y_true, pred_c, pos_label=1) - f1_score(y_true, pred_r, pos_label=1))

            acc_c, rec_c, f1_c = boot_bin[regime][cand]
            acc_r, rec_r, f1_r = boot_bin[regime][ref]

            pair_entry[regime] = {
                "threshold_candidate": 0.5 if regime == "at_0_5" else float(thresholds_map[cand]),
                "threshold_reference": 0.5 if regime == "at_0_5" else float(thresholds_map[ref]),
                "paired_bootstrap": {
                    "delta_accuracy": summarize_bootstrap_deltas(pt_acc, acc_c - acc_r),
                    "delta_person_recall": summarize_bootstrap_deltas(pt_rec, rec_c - rec_r),
                    "delta_person_f1": summarize_bootstrap_deltas(pt_f1, f1_c - f1_r),
                    "delta_roc_auc": roc_auc_boot,
                },
                "mcnemar_all_4000": mcnemar_test(y_true, pred_c, pred_r),
                "mcnemar_person_2000": mcnemar_test(y_true[pos_mask], pred_c[pos_mask], pred_r[pos_mask]),
            }
        results[pair_key] = pair_entry

    return results


def benchmark_cpu(model: torch.nn.Module, img_size: int, batch_size: int, threads: int, warmup: int, iters: int) -> Dict:
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(threads)
    try:
        model_cpu = model.to("cpu").float().eval()
        dummy = torch.randn(batch_size, 3, img_size, img_size, dtype=torch.float32)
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
        med_ms = float(np.median(arr))
        if batch_size == 1:
            return {
                "threads": int(threads),
                "batch_size": 1,
                "warmup": int(warmup),
                "iters": int(iters),
                "mean_ms": mean_ms,
                "std_ms": float(arr.std()),
                "median_ms": med_ms,
                "p95_ms": float(np.percentile(arr, 95)),
                "p99_ms": float(np.percentile(arr, 99)),
                "fps": float(1000.0 / mean_ms) if mean_ms > 0 else 0.0,
            }
        return {
            "threads": int(threads),
            "batch_size": int(batch_size),
            "warmup": int(warmup),
            "iters": int(iters),
            "batch_mean_ms": mean_ms,
            "batch_median_ms": med_ms,
            "per_image_mean_ms": float(mean_ms / batch_size),
            "per_image_median_ms": float(med_ms / batch_size),
            "fps": float(batch_size * 1000.0 / mean_ms) if mean_ms > 0 else 0.0,
        }
    finally:
        torch.set_num_threads(prev_threads)


def benchmark_gpu(model: torch.nn.Module, device: torch.device, img_size: int, batch_size: int, warmup: int, iters: int) -> Dict:
    model_gpu = model.to(device).float().eval()
    dummy = torch.randn(batch_size, 3, img_size, img_size, dtype=torch.float32, device=device)
    with torch.inference_mode():
        for _ in range(warmup):
            _ = model_gpu(dummy)
        torch.cuda.synchronize(device)
        times_ms = []
        for _ in range(iters):
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            _ = model_gpu(dummy)
            torch.cuda.synchronize(device)
            t1 = time.perf_counter()
            times_ms.append((t1 - t0) * 1000.0)

    arr = np.asarray(times_ms, dtype=np.float64)
    mean_ms = float(arr.mean())
    med_ms = float(np.median(arr))
    return {
        "device": torch.cuda.get_device_name(device),
        "batch_size": int(batch_size),
        "warmup": int(warmup),
        "iters": int(iters),
        "batch_mean_ms": mean_ms,
        "batch_median_ms": med_ms,
        "per_image_mean_ms": float(mean_ms / batch_size),
        "per_image_median_ms": float(med_ms / batch_size),
        "p95_batch_ms": float(np.percentile(arr, 95)),
        "p99_batch_ms": float(np.percentile(arr, 99)),
        "fps": float(batch_size * 1000.0 / mean_ms) if mean_ms > 0 else 0.0,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Single-shot final Stage 3 evaluation on independent_test")
    parser.add_argument("--val_summary", type=str, default=str(DEFAULT_VAL_SUMMARY))
    parser.add_argument("--baseline_ref", type=str, default=str(DEFAULT_BASELINE_REF))
    parser.add_argument("--test_dir", type=str, default=str(DEFAULT_IND_TEST_DIR))
    parser.add_argument("--out_dir", type=str, default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--batch_size", type=int, default=64)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu")

    with open(args.val_summary, "r", encoding="utf-8") as f:
        val_summary = json.load(f)

    transform = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    test_ds = datasets.ImageFolder(root=args.test_dir, transform=transform)
    test_loader = DataLoader(
        test_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=(device.type == "cuda"),
    )

    y_true_ds = np.array([label for _, label in test_ds.samples], dtype=np.int64)
    is_gray = compute_near_grayscale_mask(test_ds, threshold=0.04)

    probs_map: Dict[str, np.ndarray] = {}
    thresholds_map: Dict[str, float] = {}
    models_out: Dict[str, Dict] = {}

    for name in MODEL_ORDER:
        val_entry = val_summary["models"][name]
        best_ckpt = Path(val_entry["checkpoint_path"])
        if not best_ckpt.is_absolute():
            best_ckpt = REPO_ROOT / best_ckpt
        deploy_ckpt = best_ckpt.parent / DEPLOY_FILENAME
        assert deploy_ckpt.exists(), f"Missing deploy checkpoint: {deploy_ckpt}. Run src/export_deploy.py first."

        frozen_t = float(val_entry["val_f1_opt_threshold"])
        thresholds_map[name] = frozen_t

        print(f"\nEvaluating [{name}] on independent_test (device={device})...")
        best_model, best_info = load_model_and_config(str(best_ckpt), map_location="cpu")
        deploy_model, deploy_info = load_model_and_config(str(deploy_ckpt), map_location="cpu")
        assert abs(float(deploy_info["frozen_threshold_f1_opt"]) - frozen_t) < 1e-12

        y_check_best, p_best = predict_probs(best_model, test_loader, device)
        y_check_dep, p_deploy = predict_probs(deploy_model, test_loader, device)
        assert np.array_equal(y_true_ds, y_check_best), "Target order mismatch (best)"
        assert np.array_equal(y_true_ds, y_check_dep), "Target order mismatch (deploy)"

        max_prob_diff = float(np.max(np.abs(p_best - p_deploy)))
        assert max_prob_diff == 0.0, f"{name} deploy probability diff non-zero: {max_prob_diff}"

        probs_map[name] = p_best

        roc_auc = float(roc_auc_score(y_true_ds, p_best))
        pr_auc = float(average_precision_score(y_true_ds, p_best))
        brier = float(np.mean((p_best - y_true_ds) ** 2))
        ece_15 = compute_ece(y_true_ds, p_best, n_bins=15)
        ece_10 = compute_ece(y_true_ds, p_best, n_bins=10)
        ece_15_pos = compute_positive_class_ece(y_true_ds, p_best, n_bins=15)
        ece_10_pos = compute_positive_class_ece(y_true_ds, p_best, n_bins=10)

        m05 = metrics_at_threshold(
            y_true_ds, p_best, is_gray, 0.5, roc_auc, pr_auc, brier, ece_15, ece_10, ece_15_pos, ece_10_pos
        )
        mf1 = metrics_at_threshold(
            y_true_ds, p_best, is_gray, frozen_t, roc_auc, pr_auc, brier, ece_15, ece_10, ece_15_pos, ece_10_pos
        )

        param_counts = {k: int(v) for k, v in best_model.get_parameter_count().items()}
        fp32_bytes = int(sum(p.numel() * 4 for p in best_model.parameters()))
        best_disk_bytes = int(os.path.getsize(best_ckpt))
        deploy_disk_bytes = int(os.path.getsize(deploy_ckpt))

        img_size = int(best_info["img_size"])
        print(f"  Running unified CPU/GPU latency benchmark for [{name}]...")
        bench_cpu_1t_b1 = benchmark_cpu(deploy_model, img_size, batch_size=1, threads=1, warmup=50, iters=500)
        bench_cpu_8t_b1 = benchmark_cpu(deploy_model, img_size, batch_size=1, threads=8, warmup=50, iters=500)
        bench_cpu_1t_b64 = benchmark_cpu(deploy_model, img_size, batch_size=64, threads=1, warmup=20, iters=100)
        bench_cpu_8t_b64 = benchmark_cpu(deploy_model, img_size, batch_size=64, threads=8, warmup=20, iters=100)
        bench_gpu_b1 = (
            benchmark_gpu(deploy_model, device, img_size, batch_size=1, warmup=50, iters=500)
            if device.type == "cuda"
            else None
        )
        bench_gpu_b64 = (
            benchmark_gpu(deploy_model, device, img_size, batch_size=64, warmup=30, iters=200)
            if device.type == "cuda"
            else None
        )

        models_out[name] = {
            "name": name,
            "best_checkpoint_path": str(best_ckpt),
            "deploy_checkpoint_path": str(deploy_ckpt),
            "best_epoch": int(best_info["best_epoch"]),
            "frozen_val_f1_opt_threshold": frozen_t,
            "roc_auc": roc_auc,
            "pr_auc": pr_auc,
            "brier_score": brier,
            "ece_15bin": ece_15,
            "ece_10bin": ece_10,
            "ece_15bin_positive_class": ece_15_pos,
            "ece_10bin_positive_class": ece_10_pos,
            "metrics_at_0_5": m05,
            "metrics_at_frozen_val_f1_opt": mf1,
            "footprint": {
                "parameters": param_counts,
                "fp32_ram": {
                    "bytes": fp32_bytes,
                    "kB": fp32_bytes / 1000.0,
                    "KiB": fp32_bytes / 1024.0,
                    "MiB": fp32_bytes / (1024.0 * 1024.0),
                },
                "best_pt_disk": {
                    "bytes": best_disk_bytes,
                    "kB": best_disk_bytes / 1000.0,
                    "KiB": best_disk_bytes / 1024.0,
                    "MiB": best_disk_bytes / (1024.0 * 1024.0),
                },
                "deploy_fp32_pt_disk": {
                    "bytes": deploy_disk_bytes,
                    "kB": deploy_disk_bytes / 1000.0,
                    "KiB": deploy_disk_bytes / 1024.0,
                    "MiB": deploy_disk_bytes / (1024.0 * 1024.0),
                },
                "size_reduction_factor": float(best_disk_bytes / deploy_disk_bytes),
                "deploy_max_abs_prob_diff": max_prob_diff,
            },
            "benchmark": {
                "cpu_batch1_threads1": bench_cpu_1t_b1,
                "cpu_batch1_threads8": bench_cpu_8t_b1,
                "cpu_batch64_threads1": bench_cpu_1t_b64,
                "cpu_batch64_threads8": bench_cpu_8t_b64,
                "gpu_batch1": bench_gpu_b1,
                "gpu_batch64": bench_gpu_b64,
            },
        }
        print(
            f"  [{name}] Acc@0.5={m05['accuracy_pct']:.2f}% F1@0.5={m05['person']['f1']:.4f} | "
            f"Acc@t*={mf1['accuracy_pct']:.2f}% F1@t*={mf1['person']['f1']:.4f} | "
            f"ROC-AUC={roc_auc:.6f} PR-AUC={pr_auc:.6f} | "
            f"GrayFPR@0.5={m05['near_grayscale_fpr']:.4f} | "
            f"deploy={deploy_disk_bytes / 1000.0:.2f} kB (max|Δp|={max_prob_diff})"
        )

    # Step A: Explicit Baseline parity check
    verify_baseline_parity(models_out["Baseline"], Path(args.baseline_ref))
    print("\nBaseline parity assertion PASSED (CM@0.5, CM@t*, ROC-AUC, Wilson 95% CIs).")

    # Step C: Statistical significance tests
    print("Computing paired bootstrap (B=10,000, seed=42) and exact McNemar tests...")
    significance = compute_pairwise_significance(
        y_true=y_true_ds,
        probs_map=probs_map,
        thresholds_map=thresholds_map,
        n_bootstrap=10_000,
        seed=42,
    )

    payload = {
        "metadata": {
            "split": "independent_test",
            "test_dir": str(args.test_dir),
            "num_samples": int(len(y_true_ds)),
            "class_to_idx": test_ds.class_to_idx,
            "num_pos_person": int((y_true_ds == 1).sum()),
            "num_neg_no_person": int((y_true_ds == 0).sum()),
            "near_grayscale_rule": "(max(R,G,B) - min(R,G,B)).max() < 0.04 on [0,1] RGB image",
            "num_near_grayscale": int(is_gray.sum()),
            "num_near_grayscale_neg": int((is_gray & (y_true_ds == 0)).sum()),
            "num_near_grayscale_pos": int((is_gray & (y_true_ds == 1)).sum()),
            "wilson_z": Z_95,
            "bootstrap_resamples": 10_000,
            "bootstrap_seed": 42,
            "device_eval": str(device),
            "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "torch_version": torch.__version__,
            "baseline_parity_verified": True,
        },
        "models": models_out,
        "statistical_significance": significance,
    }

    metrics_path = out_dir / "independent_test_stage3_metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    preds_path = out_dir / "independent_test_predictions.npz"
    np.savez_compressed(
        preds_path,
        y_true=y_true_ds,
        is_gray=is_gray,
        p_Baseline=probs_map["Baseline"],
        p_H1=probs_map["H1"],
        p_H2=probs_map["H2"],
        p_H3=probs_map["H3"],
    )

    print(f"\nSaved metrics JSON to: {metrics_path}")
    print(f"Saved raw probabilities NPZ to: {preds_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
