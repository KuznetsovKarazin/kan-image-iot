"""Recompute val threshold t*, metrics at 0.5 & t*, Wilson CIs, Paired Bootstrap, McNemar, and report tables."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy.stats import binomtest, norm, rankdata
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

REPRO_ROOT = Path(__file__).resolve().parent.parent
Z_95 = float(norm.ppf(0.975))

MAIN_RUNS = [
    ("Baseline", "p_Baseline_seed42"),
    ("H1", "p_H1_seed42"),
    ("H2", "p_H2_seed42"),
    ("H3", "p_H3_seed42"),
]
ALL_RUNS = [
    ("Baseline (seed 42)", "p_Baseline_seed42"),
    ("H1 (seed 42)", "p_H1_seed42"),
    ("H1-MLP (seed 42)", "p_H1_MLP_seed42"),
    ("H2 (seed 42)", "p_H2_seed42"),
    ("H2 (seed 43)", "p_H2_seed43"),
    ("H2 (seed 44)", "p_H2_seed44"),
    ("H3 (seed 42)", "p_H3_seed42"),
    ("H3 (seed 43)", "p_H3_seed43"),
    ("H3 (seed 44)", "p_H3_seed44"),
    ("H3-MLP (seed 42)", "p_H3_MLP_seed42"),
]


def load_predictions_csv(path: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
    """Load full-precision prediction CSV preserving COCO IDs and exact float64 probabilities."""
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        cols = [c for c in (reader.fieldnames or []) if c.startswith("p_")]
        coco_ids, y_list, gray_list = [], [], []
        prob_lists: Dict[str, List[float]] = {c: [] for c in cols}
        for row in reader:
            coco_ids.append(int(row["coco_id"]))
            y_list.append(int(row["y_true"]))
            gray_list.append(int(row["is_near_grayscale"]) == 1)
            for c in cols:
                prob_lists[c].append(float(row[c]))
    return (
        np.asarray(coco_ids, dtype=np.int64),
        np.asarray(y_list, dtype=np.int64),
        np.asarray(gray_list, dtype=bool),
        {c: np.asarray(v, dtype=np.float64) for c, v in prob_lists.items()},
    )


def select_val_f1_opt_threshold(y_val: np.ndarray, p_val: np.ndarray) -> float:
    """Compute F1-optimal threshold strictly on validation predictions."""
    prec, rec, threshs = precision_recall_curve(y_val, p_val)
    f1s = 2.0 * prec[:-1] * rec[:-1] / np.maximum(prec[:-1] + rec[:-1], 1e-12)
    return float(threshs[int(np.argmax(f1s))])


def wilson_ci(k: int, n: int, z: float = Z_95) -> Dict[str, float | int]:
    p = k / float(n)
    z2 = z * z
    denom = 1.0 + z2 / float(n)
    center = (p + z2 / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / float(n))) / denom
    return {"estimate": float(p), "ci_low": float(center - half), "ci_high": float(center + half), "k": int(k), "n": int(n)}


def compute_ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int, top_label: bool = True) -> float:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    n = float(len(y_true))
    ece = 0.0
    if top_label:
        scores = np.maximum(probs, 1.0 - probs)
        targets = ((probs >= 0.5).astype(np.int64) == y_true).astype(np.float64)
    else:
        scores = probs
        targets = y_true.astype(np.float64)
    for i in range(n_bins):
        mask = (scores >= edges[i]) & (scores <= edges[i + 1] if i == n_bins - 1 else scores < edges[i + 1])
        cnt = int(mask.sum())
        if cnt > 0:
            ece += (cnt / n) * abs(float(targets[mask].mean()) - float(scores[mask].mean()))
    return float(ece)


def evaluate_split_at_threshold(y: np.ndarray, p: np.ndarray, is_gray: np.ndarray, thresh: float) -> Dict[str, Any]:
    preds = (p >= thresh).astype(np.int64)
    cm = confusion_matrix(y, preds, labels=[0, 1])
    tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])
    gray_neg = is_gray & (y == 0)
    gray_fp = int((preds[gray_neg] == 1).sum())
    gray_n = int(gray_neg.sum())
    return {
        "threshold": float(thresh),
        "accuracy": float(accuracy_score(y, preds)),
        "accuracy_pct": float(accuracy_score(y, preds) * 100.0),
        "person_precision": float(precision_score(y, preds, pos_label=1, zero_division=0)),
        "person_recall": float(recall_score(y, preds, pos_label=1, zero_division=0)),
        "person_f1": float(f1_score(y, preds, pos_label=1, zero_division=0)),
        "no_person_precision": float(precision_score(y, preds, pos_label=0, zero_division=0)),
        "no_person_recall": float(recall_score(y, preds, pos_label=0, zero_division=0)),
        "no_person_f1": float(f1_score(y, preds, pos_label=0, zero_division=0)),
        "specificity": float(tn / (tn + fp)),
        "macro_f1": float(0.5 * (f1_score(y, preds, pos_label=1, zero_division=0) + f1_score(y, preds, pos_label=0, zero_division=0))),
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "brier_score": float(np.mean((p - y) ** 2)),
        "ece_15bin": compute_ece(y, p, 15, top_label=True),
        "ece_10bin": compute_ece(y, p, 10, top_label=True),
        "ece_15bin_positive_class": compute_ece(y, p, 15, top_label=False),
        "ece_10bin_positive_class": compute_ece(y, p, 10, top_label=False),
        "confusion_matrix": [[tn, fp], [fn, tp]],
        "near_grayscale_fpr": float(gray_fp / gray_n) if gray_n > 0 else 0.0,
        "near_grayscale_fp": gray_fp,
        "near_grayscale_neg_count": gray_n,
        "wilson_ci_95": {
            "accuracy": wilson_ci(tp + tn, len(y)),
            "person_recall": wilson_ci(tp, tp + fn),
            "specificity": wilson_ci(tn, tn + fp),
        },
    }


def mcnemar_exact(y_true: np.ndarray, pred_cand: np.ndarray, pred_ref: np.ndarray) -> Dict[str, Any]:
    ok_c = pred_cand == y_true
    ok_r = pred_ref == y_true
    b = int(np.sum(ok_r & (~ok_c)))  # ref correct, cand wrong
    c = int(np.sum((~ok_r) & ok_c))  # ref wrong, cand correct
    disc = b + c
    p_val = float(binomtest(min(b, c), disc, 0.5, alternative="two-sided").pvalue) if disc > 0 else 1.0
    chi2_cc = float((max(0, abs(b - c) - 1) ** 2) / disc) if disc > 0 else 0.0
    return {"b_ref_correct_cand_wrong": b, "c_ref_wrong_cand_correct": c, "discordant_total": disc, "mcnemar_chi2": chi2_cc, "exact_p_value": p_val}


def fast_roc_auc_batch(y_batch: np.ndarray, p_batch: np.ndarray) -> np.ndarray:
    ranks = rankdata(p_batch, method="average", axis=1)
    n_pos = y_batch.sum(axis=1).astype(np.float64)
    n_neg = float(y_batch.shape[1]) - n_pos
    return ((ranks * y_batch).sum(axis=1) - n_pos * (n_pos + 1.0) / 2.0) / (n_pos * n_neg)


def summarize_boot(point_delta: float, deltas: np.ndarray) -> Dict[str, float]:
    p_le = float(np.mean(deltas <= 0.0))
    p_ge = float(np.mean(deltas >= 0.0))
    return {
        "point_delta": float(point_delta),
        "bootstrap_mean": float(np.mean(deltas)),
        "bootstrap_std": float(np.std(deltas, ddof=1)),
        "ci_low": float(np.percentile(deltas, 2.5)),
        "ci_high": float(np.percentile(deltas, 97.5)),
        "p_value": float(min(1.0, 2.0 * min(p_le, p_ge))),
    }


def paired_bootstrap_and_mcnemar(
    y: np.ndarray,
    probs_map: Dict[str, np.ndarray],
    thresholds_map: Dict[str, float],
    pairs: List[Tuple[str, str]],
    n_boot: int = 10_000,
    seed: int = 42,
) -> Dict[str, Any]:
    n = len(y)
    rng = np.random.default_rng(seed)
    idx_all = rng.integers(0, n, size=(n_boot, n), dtype=np.int32)
    chunk = 500
    needed = sorted({m for pair in pairs for m in pair})

    boot_auc = {m: np.empty(n_boot, dtype=np.float64) for m in needed}
    for s in range(0, n_boot, chunk):
        e = min(s + chunk, n_boot)
        ic = idx_all[s:e]
        yc = y[ic]
        for m in needed:
            boot_auc[m][s:e] = fast_roc_auc_batch(yc, probs_map[m][ic])

    def _bin_boot(preds: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        acc_b, rec_b, f1_b = np.empty(n_boot), np.empty(n_boot), np.empty(n_boot)
        for s in range(0, n_boot, chunk):
            e = min(s + chunk, n_boot)
            ic = idx_all[s:e]
            yc = y[ic]
            pc = preds[ic]
            tp = ((pc == 1) & (yc == 1)).sum(axis=1).astype(np.float64)
            fp = ((pc == 1) & (yc == 0)).sum(axis=1).astype(np.float64)
            fn = ((pc == 0) & (yc == 1)).sum(axis=1).astype(np.float64)
            tn = ((pc == 0) & (yc == 0)).sum(axis=1).astype(np.float64)
            acc_b[s:e] = (tp + tn) / float(n)
            rec_b[s:e] = tp / np.maximum(tp + fn, 1.0)
            f1_b[s:e] = (2.0 * tp) / np.maximum(2.0 * tp + fp + fn, 1.0)
        return acc_b, rec_b, f1_b

    preds_reg = {"at_0_5": {}, "at_t_star": {}}
    boot_reg = {"at_0_5": {}, "at_t_star": {}}
    for m in needed:
        p05 = (probs_map[m] >= 0.5).astype(np.int64)
        pt = (probs_map[m] >= thresholds_map[m]).astype(np.int64)
        preds_reg["at_0_5"][m] = p05
        preds_reg["at_t_star"][m] = pt
        boot_reg["at_0_5"][m] = _bin_boot(p05)
        boot_reg["at_t_star"][m] = _bin_boot(pt)

    out: Dict[str, Any] = {}
    pos_mask = y == 1
    for cand, ref in pairs:
        pk = f"{cand}_vs_{ref}"
        auc_d = float(roc_auc_score(y, probs_map[cand]) - roc_auc_score(y, probs_map[ref]))
        entry: Dict[str, Any] = {"delta_roc_auc": summarize_boot(auc_d, boot_auc[cand] - boot_auc[ref])}
        for reg in ("at_0_5", "at_t_star"):
            pc, pr = preds_reg[reg][cand], preds_reg[reg][ref]
            ac, rc, fc = boot_reg[reg][cand]
            ar, rr, fr = boot_reg[reg][ref]
            entry[reg] = {
                "paired_bootstrap": {
                    "delta_accuracy": summarize_boot(accuracy_score(y, pc) - accuracy_score(y, pr), ac - ar),
                    "delta_person_recall": summarize_boot(recall_score(y, pc, pos_label=1) - recall_score(y, pr, pos_label=1), rc - rr),
                    "delta_person_f1": summarize_boot(f1_score(y, pc, pos_label=1) - f1_score(y, pr, pos_label=1), fc - fr),
                },
                "mcnemar_all_4000": mcnemar_exact(y, pc, pr),
                "mcnemar_person_2000": mcnemar_exact(y[pos_mask], pc[pos_mask], pr[pos_mask]),
            }
        out[pk] = entry
    return out


def format_markdown_tables(summary: Dict[str, Any]) -> str:
    lines = ["# Reproduced VWW-KOS-01 Tables (from saved full-precision predictions)", ""]
    lines.append("## 1. Main Models on `val` (4,830) and `independent_test` (4,000) — `@0.50` and `@t*` (val F1-opt)")
    lines.append("")
    lines.append(
        "| Model | Frozen `t*` (val) | `val Acc @0.5` / `@t*` | `val AUC` | `val Gray FPR @0.5` / `@t*` | "
        "`test Acc @0.5` / `@t*` | `test Acc 95% Wilson CI (@0.5 / @t*)` | `test person R @0.5` / `@t*` | "
        "`test person F1 @0.5` / `@t*` | `test Spec @0.5` / `@t*` | `test AUC` / `PR-AUC` | "
        "`test Brier / ECE15 @0.5` | `test Gray FPR @0.5` / `@t*` |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for label, _ in ALL_RUNS:
        r = summary["runs"][label]
        v05, vt = r["val"]["at_0_5"], r["val"]["at_t_star"]
        t05, tt = r["independent_test"]["at_0_5"], r["independent_test"]["at_t_star"]
        w05 = t05["wilson_ci_95"]["accuracy"]
        wt = tt["wilson_ci_95"]["accuracy"]
        lines.append(
            f"| {label} | `{r['t_star']:.6f}` | "
            f"{v05['accuracy_pct']:.2f}% / {vt['accuracy_pct']:.2f}% | {v05['roc_auc']:.4f} | "
            f"{v05['near_grayscale_fpr']*100:.2f}% ({v05['near_grayscale_fp']}/49) / {vt['near_grayscale_fpr']*100:.2f}% ({vt['near_grayscale_fp']}/49) | "
            f"{t05['accuracy_pct']:.2f}% / {tt['accuracy_pct']:.2f}% | "
            f"[{w05['ci_low']*100:.2f}, {w05['ci_high']*100:.2f}]% / [{wt['ci_low']*100:.2f}, {wt['ci_high']*100:.2f}]% | "
            f"{t05['person_recall']*100:.2f}% / {tt['person_recall']*100:.2f}% | "
            f"{t05['person_f1']:.4f} / {tt['person_f1']:.4f} | "
            f"{t05['specificity']*100:.2f}% / {tt['specificity']*100:.2f}% | "
            f"{t05['roc_auc']:.4f} / {t05['pr_auc']:.4f} | "
            f"{t05['brier_score']:.4f} / {t05['ece_15bin']:.4f} | "
            f"{t05['near_grayscale_fpr']*100:.2f}% ({t05['near_grayscale_fp']}/42) / {tt['near_grayscale_fpr']*100:.2f}% ({tt['near_grayscale_fp']}/42) |"
        )

    lines.extend(["", "## 1b. Calibration & Wilson 95% CIs (`independent_test`, N=4,000)", ""])
    lines.append("| Model | `Brier @0.5` | `ECE15 Top @0.5` | `ECE10 Top @0.5` | `ECE15 Pos @0.5` | `test Acc 95% CI (@0.5)` | `test Recall 95% CI (@t*)` | `test Spec 95% CI (@t*)` |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for label, _ in ALL_RUNS:
        t05 = summary["runs"][label]["independent_test"]["at_0_5"]
        tt = summary["runs"][label]["independent_test"]["at_t_star"]
        wa = t05["wilson_ci_95"]["accuracy"]
        wr = tt["wilson_ci_95"]["person_recall"]
        ws = tt["wilson_ci_95"]["specificity"]
        lines.append(
            f"| {label} | {t05['brier_score']:.4f} | {t05['ece_15bin']:.4f} | {t05['ece_10bin']:.4f} | "
            f"{t05['ece_15bin_positive_class']:.4f} | "
            f"[{wa['ci_low']*100:.2f}, {wa['ci_high']*100:.2f}]% | "
            f"[{wr['ci_low']*100:.2f}, {wr['ci_high']*100:.2f}]% | "
            f"[{ws['ci_low']*100:.2f}, {ws['ci_high']*100:.2f}]% |"
        )

    lines.extend(["", "## 2. Pairwise McNemar & Paired Bootstrap (`independent_test`, B=10,000, seed=42)", ""])
    lines.append("| Comparison | `ΔROC-AUC (95% CI)` | `ΔAcc @0.5 (95% CI)` | McNemar `b/c` & `p` (`@0.5`) | `ΔAcc @t* (95% CI)` | McNemar `b/c` & `p` (`@t*`) |")
    lines.append("|---|---|---|---|---|---|")
    for pk, entry in summary["pairwise_tests"].items():
        da = entry["delta_roc_auc"]
        d05 = entry["at_0_5"]["paired_bootstrap"]["delta_accuracy"]
        m05 = entry["at_0_5"]["mcnemar_all_4000"]
        dt = entry["at_t_star"]["paired_bootstrap"]["delta_accuracy"]
        mt = entry["at_t_star"]["mcnemar_all_4000"]
        lines.append(
            f"| `{pk}` | {da['point_delta']:+.4f} [{da['ci_low']:+.4f}, {da['ci_high']:+.4f}] | "
            f"{d05['point_delta']*100:+.2f} [{d05['ci_low']*100:+.2f}, {d05['ci_high']*100:+.2f}] pp | "
            f"{m05['b_ref_correct_cand_wrong']}/{m05['c_ref_wrong_cand_correct']} (p={m05['exact_p_value']:.2e}) | "
            f"{dt['point_delta']*100:+.2f} [{dt['ci_low']*100:+.2f}, {dt['ci_high']*100:+.2f}] pp | "
            f"{mt['b_ref_correct_cand_wrong']}/{mt['c_ref_wrong_cand_correct']} (p={mt['exact_p_value']:.2e}) |"
        )

    lines.extend(["", "## 3. Multi-Seed Stability (`seeds={42,43,44}`, `ddof=1`)", ""])
    lines.append("| Model & Split | Threshold | Accuracy (%) | Person Recall (%) | Person F1 | ROC-AUC | PR-AUC | Near-Gray FPR (%) |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
    for mname in ("H2", "H3"):
        for split in ("val", "independent_test"):
            for reg, reg_lbl in (("at_0_5", "@0.50"), ("at_t_star", "@t*")):
                agg = summary["multiseed"][mname][split][reg]
                lines.append(
                    f"| {mname} ({split}) | {reg_lbl} | "
                    f"{agg['accuracy_pct']['mean']:.2f} ± {agg['accuracy_pct']['std']:.2f}% | "
                    f"{agg['person_recall']['mean']*100:.2f} ± {agg['person_recall']['std']*100:.2f}% | "
                    f"{agg['person_f1']['mean']:.4f} ± {agg['person_f1']['std']:.4f} | "
                    f"{agg['roc_auc']['mean']:.4f} ± {agg['roc_auc']['std']:.4f} | "
                    f"{agg['pr_auc']['mean']:.4f} ± {agg['pr_auc']['std']:.4f} | "
                    f"{agg['near_grayscale_fpr']['mean']*100:.2f} ± {agg['near_grayscale_fpr']['std']*100:.2f}% |"
                )

    lines.extend(["", "## 4. H1 Edge Quantization & LUT-KAN (`independent_test`, N=4,000)", ""])
    lines.append("| Variant | Test Acc `@0.5` / `@t*` | Person Recall `@0.5` / `@t*` | Person F1 `@0.5` / `@t*` | ROC-AUC | Changed vs CPU FP32 (`@0.5` / `@t*`) |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for vname, ventry in summary["edge_h1"].items():
        e05, et = ventry["at_0_5"], ventry["at_t_star"]
        lines.append(
            f"| `{vname}` | {e05['accuracy_pct']:.3f}% / {et['accuracy_pct']:.3f}% | "
            f"{e05['person_recall']*100:.2f}% / {et['person_recall']*100:.2f}% | "
            f"{e05['person_f1']:.4f} / {et['person_f1']:.4f} | {e05['roc_auc']:.6f} | "
            f"{ventry['changed_vs_cpu_fp32_at_0_5']} / {ventry['changed_vs_cpu_fp32_at_t_star']} |"
        )
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Recompute all VWW-KOS-01 tables and statistical tests from saved predictions.")
    parser.add_argument("--out_json", type=Path, default=REPRO_ROOT / "results" / "reproduced_metrics_summary.json")
    parser.add_argument("--out_md", type=Path, default=REPRO_ROOT / "results" / "reproduced_tables.md")
    args = parser.parse_args()

    _, y_val, g_val, p_val_map = load_predictions_csv(REPRO_ROOT / "predictions" / "val_predictions.csv")
    _, y_test, g_test, p_test_map = load_predictions_csv(REPRO_ROOT / "predictions" / "independent_test_predictions.csv")
    _, y_edge, g_edge, p_edge_map = load_predictions_csv(REPRO_ROOT / "predictions" / "edge_h1_predictions.csv")
    assert np.array_equal(y_test, y_edge)

    runs_out: Dict[str, Any] = {}
    t_stars_by_col: Dict[str, float] = {}
    for label, col in ALL_RUNS:
        t_star = select_val_f1_opt_threshold(y_val, p_val_map[col])
        t_stars_by_col[col] = t_star
        runs_out[label] = {
            "column": col,
            "t_star": t_star,
            "val": {
                "at_0_5": evaluate_split_at_threshold(y_val, p_val_map[col], g_val, 0.5),
                "at_t_star": evaluate_split_at_threshold(y_val, p_val_map[col], g_val, t_star),
            },
            "independent_test": {
                "at_0_5": evaluate_split_at_threshold(y_test, p_test_map[col], g_test, 0.5),
                "at_t_star": evaluate_split_at_threshold(y_test, p_test_map[col], g_test, t_star),
            },
        }

    pair_defs = [
        ("H1", "Baseline"), ("H2", "Baseline"), ("H3", "Baseline"),
        ("H2", "H1"), ("H3", "H1"), ("H3", "H2"),
        ("H1", "H1-MLP"), ("H3", "H3-MLP"),
    ]
    alias_to_col = {
        "Baseline": "p_Baseline_seed42",
        "H1": "p_H1_seed42",
        "H2": "p_H2_seed42",
        "H3": "p_H3_seed42",
        "H1-MLP": "p_H1_MLP_seed42",
        "H3-MLP": "p_H3_MLP_seed42",
    }
    probs_pair = {k: p_test_map[c] for k, c in alias_to_col.items()}
    thresh_pair = {k: t_stars_by_col[c] for k, c in alias_to_col.items()}
    pairwise = paired_bootstrap_and_mcnemar(y_test, probs_pair, thresh_pair, pair_defs, n_boot=10_000, seed=42)

    multiseed_out: Dict[str, Any] = {}
    ms_metrics = ["accuracy_pct", "person_precision", "person_recall", "person_f1", "specificity", "roc_auc", "pr_auc", "near_grayscale_fpr"]
    for mname, labels in [
        ("H2", ["H2 (seed 42)", "H2 (seed 43)", "H2 (seed 44)"]),
        ("H3", ["H3 (seed 42)", "H3 (seed 43)", "H3 (seed 44)"]),
    ]:
        multiseed_out[mname] = {}
        for split in ("val", "independent_test"):
            multiseed_out[mname][split] = {}
            for reg in ("at_0_5", "at_t_star"):
                multiseed_out[mname][split][reg] = {}
                for mk in ms_metrics:
                    vals = [runs_out[lbl][split][reg][mk] for lbl in labels]
                    multiseed_out[mname][split][reg][mk] = {
                        "mean": float(np.mean(vals)),
                        "std": float(np.std(vals, ddof=1)),
                        "values": vals,
                    }

    h1_t = t_stars_by_col["p_H1_seed42"]
    p_cpu_ref = p_edge_map["p_H1_cpu_fp32"]
    edge_out: Dict[str, Any] = {}
    for col, p_arr in p_edge_map.items():
        edge_out[col] = {
            "at_0_5": evaluate_split_at_threshold(y_edge, p_arr, g_edge, 0.5),
            "at_t_star": evaluate_split_at_threshold(y_edge, p_arr, g_edge, h1_t),
            "changed_vs_cpu_fp32_at_0_5": int(np.sum((p_arr >= 0.5) != (p_cpu_ref >= 0.5))),
            "changed_vs_cpu_fp32_at_t_star": int(np.sum((p_arr >= h1_t) != (p_cpu_ref >= h1_t))),
        }

    summary = {"runs": runs_out, "pairwise_tests": pairwise, "multiseed": multiseed_out, "edge_h1": edge_out}
    args.out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    args.out_md.write_text(format_markdown_tables(summary), encoding="utf-8")
    print(f"Saved {args.out_json} and {args.out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
