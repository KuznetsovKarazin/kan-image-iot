"""
Generate 4 publication-grade 300 DPI presentation figures for Stage 3 defense
in `experiment_data/stage3_final_eval/figures/`.
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import precision_recall_curve, roc_curve

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_METRICS_JSON = REPO_ROOT / "experiment_data" / "stage3_final_eval" / "independent_test_stage3_metrics.json"
DEFAULT_PREDS_NPZ = REPO_ROOT / "experiment_data" / "stage3_final_eval" / "independent_test_predictions.npz"
DEFAULT_FIG_DIR = REPO_ROOT / "experiment_data" / "stage3_final_eval" / "figures"

MODEL_ORDER = ["Baseline", "H1", "H2", "H3"]
MODEL_LABELS = {
    "Baseline": "Baseline (Legacy CNN + 4L KAN)",
    "H1": "H1 (FastRes-SE-Compact)",
    "H2": "H2 (FastRes-SE-Wide)",
    "H3": "H3 (MBConv-SE-IsoParam)",
}
MODEL_COLORS = {
    "Baseline": "#4C566A",
    "H1": "#1F77B4",
    "H2": "#D95F02",
    "H3": "#1B9E77",
}


def setup_style() -> None:
    plt.rcParams.update({
        "font.size": 10.5,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 11,
        "legend.fontsize": 9.0,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def plot_roc_pr_comparison(metrics: Dict, preds_npz: np.lib.npyio.NpzFile, out_path: Path) -> None:
    y_true = preds_npz["y_true"]
    fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(13.5, 5.6), constrained_layout=True)

    for name in MODEL_ORDER:
        probs = preds_npz[f"p_{name}"]
        m_entry = metrics["models"][name]
        color = MODEL_COLORS[name]
        roc_auc = m_entry["roc_auc"]
        pr_auc = m_entry["pr_auc"]

        fpr, tpr, _ = roc_curve(y_true, probs)
        prec, rec, _ = precision_recall_curve(y_true, probs)

        ax_roc.plot(fpr, tpr, color=color, lw=2.2, label=f"{name} (ROC-AUC = {roc_auc:.4f})")
        ax_pr.plot(rec, prec, color=color, lw=2.2, label=f"{name} (PR-AUC = {pr_auc:.4f})")

        # Mark @0.5 (circle) and @frozen_val_f1_opt (star)
        m05 = m_entry["metrics_at_0_5"]
        mf1 = m_entry["metrics_at_frozen_val_f1_opt"]

        fpr_05 = 1.0 - m05["specificity"]
        tpr_05 = m05["person"]["recall"]
        fpr_t = 1.0 - mf1["specificity"]
        tpr_t = mf1["person"]["recall"]

        ax_roc.scatter([fpr_05], [tpr_05], color=color, marker="o", s=55, edgecolor="white", linewidth=1.0, zorder=5)
        ax_roc.scatter([fpr_t], [tpr_t], color=color, marker="*", s=115, edgecolor="black", linewidth=0.6, zorder=6)

        ax_pr.scatter([m05["person"]["recall"]], [m05["person"]["precision"]], color=color, marker="o", s=55, edgecolor="white", linewidth=1.0, zorder=5)
        ax_pr.scatter([mf1["person"]["recall"]], [mf1["person"]["precision"]], color=color, marker="*", s=115, edgecolor="black", linewidth=0.6, zorder=6)

    # Operating point legend proxies
    op_05 = plt.Line2D([0], [0], marker="o", color="none", markerfacecolor="#555555", markeredgecolor="white", markersize=7.5, label="Operating pt @0.50")
    op_t = plt.Line2D([0], [0], marker="*", color="none", markerfacecolor="#555555", markeredgecolor="black", markersize=10.5, label="Operating pt @t* (val F1-opt)")

    ax_roc.plot([0, 1], [0, 1], linestyle="--", color="#999999", lw=1.2, label="Random (0.5000)")
    ax_roc.set_xlim(0.0, 1.0)
    ax_roc.set_ylim(0.0, 1.02)
    ax_roc.set_xlabel("False Positive Rate (1 - Specificity)")
    ax_roc.set_ylabel("True Positive Rate (Person Recall)")
    ax_roc.set_title("ROC Curves on independent_test (n = 4,000)")
    ax_roc.grid(True, linestyle=":", alpha=0.5)
    handles_r, _ = ax_roc.get_legend_handles_labels()
    ax_roc.legend(handles=handles_r + [op_05, op_t], loc="lower right", frameon=True, framealpha=0.92)

    ax_pr.axhline(0.5, linestyle="--", color="#999999", lw=1.2, label="No-skill baseline (0.5000)")
    ax_pr.set_xlim(0.0, 1.0)
    ax_pr.set_ylim(0.45, 1.02)
    ax_pr.set_xlabel("Person Recall")
    ax_pr.set_ylabel("Person Precision")
    ax_pr.set_title("Precision-Recall Curves on independent_test (n = 4,000)")
    ax_pr.grid(True, linestyle=":", alpha=0.5)
    handles_p, _ = ax_pr.get_legend_handles_labels()
    ax_pr.legend(handles=handles_p + [op_05, op_t], loc="lower left", frameon=True, framealpha=0.92)

    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_pareto_frontier(metrics: Dict, out_path: Path) -> None:
    fig, (ax_lat, ax_size) = plt.subplots(1, 2, figsize=(13.8, 5.7), constrained_layout=True)

    # Left panel: Person F1 (@t*) vs CPU batch=1 median latency (1T solid, 8T hollow)
    lat_1t_vals = []
    f1_vals = []
    for name in MODEL_ORDER:
        m = metrics["models"][name]
        color = MODEL_COLORS[name]
        f1_t = m["metrics_at_frozen_val_f1_opt"]["person"]["f1"]
        lat_1t = m["benchmark"]["cpu_batch1_threads1"]["median_ms"]
        lat_8t = m["benchmark"]["cpu_batch1_threads8"]["median_ms"]
        lat_1t_vals.append(lat_1t)
        f1_vals.append(f1_t)

        ax_lat.plot([lat_8t, lat_1t], [f1_t, f1_t], color=color, linestyle="--", lw=1.4, alpha=0.75, zorder=2)
        ax_lat.scatter([lat_1t], [f1_t], color=color, s=110, edgecolor="black", linewidth=0.9, zorder=5)
        ax_lat.scatter([lat_8t], [f1_t], facecolor="white", edgecolor=color, s=95, linewidth=2.0, zorder=5)

    # Pareto frontier on 1T (minimize latency, maximize F1)
    pts_1t = sorted(zip(lat_1t_vals, f1_vals), key=lambda t: t[0])
    pareto_pts = []
    best_f1 = -1.0
    for lat, f1 in pts_1t:
        if f1 > best_f1:
            pareto_pts.append((lat, f1))
            best_f1 = f1
    if len(pareto_pts) >= 2:
        px, py = zip(*pareto_pts)
        ax_lat.plot(px, py, color="#2E3440", linestyle="-", lw=1.8, alpha=0.8, label="Pareto Frontier (1T)", zorder=3)

    # Careful non-overlapping text offsets for left panel
    offsets_left = {
        "Baseline": (-6, 10, "right"),
        "H1": (10, -14, "left"),
        "H2": (10, -14, "left"),
        "H3": (-8, 12, "right"),
    }
    for name in MODEL_ORDER:
        m = metrics["models"][name]
        f1_t = m["metrics_at_frozen_val_f1_opt"]["person"]["f1"]
        lat_1t = m["benchmark"]["cpu_batch1_threads1"]["median_ms"]
        lat_8t = m["benchmark"]["cpu_batch1_threads8"]["median_ms"]
        dx, dy, ha = offsets_left[name]
        ax_lat.annotate(
            f"{name}\n(1T: {lat_1t:.2f} ms | 8T: {lat_8t:.2f} ms)",
            xy=(lat_1t if ha == "left" else lat_1t, f1_t),
            xytext=(dx, dy),
            textcoords="offset points",
            ha=ha,
            fontsize=8.6,
            fontweight="bold" if name != "Baseline" else "normal",
            color=MODEL_COLORS[name],
        )

    h_1t = plt.Line2D([0], [0], marker="o", color="none", markerfacecolor="#555555", markeredgecolor="black", markersize=8.5, label="CPU 1-thread (IoT edge)")
    h_8t = plt.Line2D([0], [0], marker="o", color="none", markerfacecolor="white", markeredgecolor="#555555", markeredgewidth=2.0, markersize=8.5, label="CPU 8-thread (desktop)")
    handles_l, _ = ax_lat.get_legend_handles_labels()
    ax_lat.legend(handles=[h_1t, h_8t] + handles_l, loc="lower left", frameon=True, framealpha=0.92)
    ax_lat.set_xlabel("CPU batch=1 Median Latency (ms) [lower is faster]")
    ax_lat.set_ylabel("Person F1 Score at Frozen t* [higher is better]")
    ax_lat.set_title("Quality vs. CPU Edge Latency Pareto Frontier")
    ax_lat.set_xlim(min(m["benchmark"]["cpu_batch1_threads8"]["median_ms"] for m in metrics["models"].values()) - 0.22,
                    max(m["benchmark"]["cpu_batch1_threads1"]["median_ms"] for m in metrics["models"].values()) + 0.25)
    ax_lat.set_ylim(min(f1_vals) - 0.015, max(f1_vals) + 0.015)
    ax_lat.grid(True, linestyle=":", alpha=0.5)

    # Right panel: ROC-AUC vs Clean Deploy Size (kB), bubble area proportional to parameter count
    deploy_kbs = []
    aucs = []
    for name in MODEL_ORDER:
        m = metrics["models"][name]
        fp = m["footprint"]
        params = fp["parameters"]["total"]
        dep_kb = fp["deploy_fp32_pt_disk"]["kB"]
        ram_kb = fp["fp32_ram"]["kB"]
        auc_v = m["roc_auc"]
        deploy_kbs.append(dep_kb)
        aucs.append(auc_v)

        bubble_area = (params / 1000.0) * 3.8
        ax_size.scatter(
            [dep_kb], [auc_v],
            s=bubble_area,
            color=MODEL_COLORS[name],
            alpha=0.85,
            edgecolor="black",
            linewidth=1.1,
            zorder=5,
        )

    # Pareto frontier on deploy size (minimize size, maximize ROC-AUC)
    pts_sz = sorted(zip(deploy_kbs, aucs), key=lambda t: t[0])
    pareto_sz = []
    best_auc = -1.0
    for sz, a in pts_sz:
        if a > best_auc:
            pareto_sz.append((sz, a))
            best_auc = a
    if len(pareto_sz) >= 2:
        sx, sy = zip(*pareto_sz)
        ax_size.plot(sx, sy, color="#2E3440", linestyle="-", lw=1.8, alpha=0.8, label="Pareto Frontier (Size)", zorder=3)

    offsets_right = {
        "Baseline": (12, 8, "left"),
        "H1": (14, -12, "left"),
        "H2": (-10, -34, "right"),
        "H3": (-14, 10, "right"),
    }
    for name in MODEL_ORDER:
        m = metrics["models"][name]
        fp = m["footprint"]
        params = fp["parameters"]["total"]
        dep_kb = fp["deploy_fp32_pt_disk"]["kB"]
        ram_kb = fp["fp32_ram"]["kB"]
        auc_v = m["roc_auc"]
        dx, dy, ha = offsets_right[name]
        ax_size.annotate(
            f"{name}: {params:,} params\nDeploy {dep_kb:.1f} kB | FP32 {ram_kb:.1f} kB\nAUC={auc_v:.4f}",
            xy=(dep_kb, auc_v),
            xytext=(dx, dy),
            textcoords="offset points",
            ha=ha,
            fontsize=8.4,
            fontweight="bold" if name != "Baseline" else "normal",
            color=MODEL_COLORS[name],
        )

    ax_size.axvline(600.0, color="#B22222", linestyle=":", lw=1.3, label="600 kB Budget Cap (FP32)")
    ax_size.set_xlabel("Clean Deploy Checkpoint Size (kB) [bubble area ∝ params]")
    ax_size.set_ylabel("ROC-AUC on independent_test [higher is better]")
    ax_size.set_title("Detection Quality vs. Deploy Footprint")
    ax_size.set_xlim(290, 645)
    ax_size.set_ylim(min(aucs) - 0.009, max(aucs) + 0.011)
    ax_size.grid(True, linestyle=":", alpha=0.5)
    ax_size.legend(loc="lower right", frameon=True, framealpha=0.92)

    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrices_4models(metrics: Dict, out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 9.5), constrained_layout=True)
    classes = ["no_person (0)", "person (1)"]

    for ax, name in zip(axes.flat, MODEL_ORDER):
        m = metrics["models"][name]
        mf1 = m["metrics_at_frozen_val_f1_opt"]
        cm = np.array(mf1["confusion_matrix"], dtype=np.int64)
        row_pcts = cm.astype(np.float64) / cm.sum(axis=1, keepdims=True) * 100.0

        im = ax.imshow(row_pcts, interpolation="nearest", cmap="Blues", vmin=0.0, vmax=100.0)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels([f"Pred {c}" for c in classes])
        ax.set_yticklabels([f"True {c}" for c in classes])

        for i in range(2):
            for j in range(2):
                pct = row_pcts[i, j]
                cnt = cm[i, j]
                txt_color = "white" if pct > 55.0 else "black"
                ax.text(
                    j, i, f"{cnt:,}\n({pct:.2f}%)",
                    ha="center", va="center",
                    color=txt_color, fontsize=11.5, fontweight="bold",
                )

        ax.set_title(
            f"{name} @ t* = {mf1['threshold']:.4f}\n"
            f"Acc = {mf1['accuracy_pct']:.2f}% | Person F1 = {mf1['person']['f1']:.4f} | Spec = {mf1['specificity']*100:.2f}%",
            fontsize=10.0,
            pad=10,
        )

    cbar = fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.82, pad=0.03)
    cbar.set_label("Row-Normalized Percentage (%)", fontsize=10.5)
    fig.suptitle("Independent Test Confusion Matrices at Frozen val F1-Optimal Threshold (n = 4,000)", fontsize=13.5, fontweight="bold")
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_training_convergence(metrics: Dict, out_path: Path) -> None:
    fig, (ax_acc, ax_loss) = plt.subplots(1, 2, figsize=(13.5, 5.4), constrained_layout=True)

    for name in MODEL_ORDER:
        best_ckpt = Path(metrics["models"][name]["best_checkpoint_path"])
        final_ckpt = best_ckpt.parent / "kan_person_detector_final.pt"
        ckpt = torch.load(final_ckpt, map_location="cpu", weights_only=False)
        hist = ckpt["history"]
        epochs = np.asarray(hist["epochs"], dtype=np.int64)
        val_acc = np.asarray(hist["val_acc"], dtype=np.float64)
        val_loss = np.asarray(hist["val_loss"], dtype=np.float64)
        best_ep = int(metrics["models"][name]["best_epoch"])
        best_idx = int(np.where(epochs == best_ep)[0][0])

        color = MODEL_COLORS[name]
        ax_acc.plot(epochs, val_acc, color=color, lw=2.0, label=f"{name} (best ep {best_ep}: {val_acc[best_idx]:.2f}%)")
        ax_acc.scatter([best_ep], [val_acc[best_idx]], color=color, marker="*", s=130, edgecolor="black", linewidth=0.7, zorder=6)

        ax_loss.plot(epochs, val_loss, color=color, lw=2.0, label=f"{name} (val loss @ ep {best_ep}: {val_loss[best_idx]:.4f})")
        ax_loss.scatter([best_ep], [val_loss[best_idx]], color=color, marker="*", s=130, edgecolor="black", linewidth=0.7, zorder=6)

    best_star = plt.Line2D([0], [0], marker="*", color="none", markerfacecolor="#555555", markeredgecolor="black", markersize=10.5, label="Selected best checkpoint")

    ax_acc.set_xlabel("Epoch")
    ax_acc.set_ylabel("Validation Accuracy (%)")
    ax_acc.set_title("50-Epoch Validation Accuracy Convergence (val, n = 4,830)")
    ax_acc.set_xlim(1, 50)
    ax_acc.grid(True, linestyle=":", alpha=0.5)
    h_acc, _ = ax_acc.get_legend_handles_labels()
    ax_acc.legend(handles=h_acc + [best_star], loc="lower right", frameon=True, framealpha=0.92)

    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Validation Loss")
    ax_loss.set_title("50-Epoch Validation Loss Convergence (val, n = 4,830)")
    ax_loss.set_xlim(1, 50)
    ax_loss.grid(True, linestyle=":", alpha=0.5)
    h_loss, _ = ax_loss.get_legend_handles_labels()
    ax_loss.legend(handles=h_loss + [best_star], loc="upper right", frameon=True, framealpha=0.92)

    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate 300 DPI Stage 3 defense figures.")
    parser.add_argument("--metrics_json", type=str, default=str(DEFAULT_METRICS_JSON))
    parser.add_argument("--preds_npz", type=str, default=str(DEFAULT_PREDS_NPZ))
    parser.add_argument("--fig_dir", type=str, default=str(DEFAULT_FIG_DIR))
    args = parser.parse_args()

    setup_style()
    fig_dir = Path(args.fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)

    with open(args.metrics_json, "r", encoding="utf-8") as f:
        metrics = json.load(f)
    preds_npz = np.load(args.preds_npz)

    out_roc_pr = fig_dir / "roc_pr_comparison.png"
    out_pareto = fig_dir / "pareto_frontier_iot.png"
    out_cm = fig_dir / "confusion_matrices_4models.png"
    out_conv = fig_dir / "training_convergence_50ep.png"

    plot_roc_pr_comparison(metrics, preds_npz, out_roc_pr)
    plot_pareto_frontier(metrics, out_pareto)
    plot_confusion_matrices_4models(metrics, out_cm)
    plot_training_convergence(metrics, out_conv)

    for p in (out_roc_pr, out_pareto, out_cm, out_conv):
        print(f"Saved figure: {p} ({p.stat().st_size / 1000.0:.1f} kB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
