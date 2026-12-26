"""Regenerate all 8 report figures cleanly from tracked files in reproducibility/vww-kos-01/."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
REPRO_ROOT = SCRIPT_DIR.parent
REPO_ROOT = REPRO_ROOT.parent.parent
SNAPSHOTS_DIR = SCRIPT_DIR / "snapshots"
if str(SNAPSHOTS_DIR) not in sys.path:
    sys.path.insert(0, str(SNAPSHOTS_DIR))

import plot_stage3_figures as s3_figs  # noqa: E402
import generate_followup_figures as fol_figs  # noqa: E402


def load_test_preds_npz_like(csv_path: Path) -> Dict[str, np.ndarray]:
    """Load independent_test_predictions.csv into the array dict expected by Stage 3 figure plots."""
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        y_true, p_base, p_h1, p_h2, p_h3 = [], [], [], [], []
        for row in reader:
            y_true.append(int(row["y_true"]))
            p_base.append(float(row["p_Baseline_seed42"]))
            p_h1.append(float(row["p_H1_seed42"]))
            p_h2.append(float(row["p_H2_seed42"]))
            p_h3.append(float(row["p_H3_seed42"]))
    return {
        "y_true": np.asarray(y_true, dtype=np.int64),
        "p_Baseline": np.asarray(p_base, dtype=np.float64),
        "p_H1": np.asarray(p_h1, dtype=np.float64),
        "p_H2": np.asarray(p_h2, dtype=np.float64),
        "p_H3": np.asarray(p_h3, dtype=np.float64),
    }


def plot_training_convergence_from_histories(metrics: Dict[str, Any], histories_dir: Path, out_path: Path) -> None:
    """Plot 50-epoch val accuracy and loss using tracked JSON histories (no .pt checkpoint needed)."""
    fig, (ax_acc, ax_loss) = plt.subplots(1, 2, figsize=(13.5, 5.4), constrained_layout=True)
    hist_files = {
        "Baseline": "Baseline_seed42_history.json",
        "H1": "H1_seed42_history.json",
        "H2": "H2_seed42_history.json",
        "H3": "H3_seed42_history.json",
    }
    for name in s3_figs.MODEL_ORDER:
        hist = json.loads((histories_dir / hist_files[name]).read_text(encoding="utf-8"))["history"]
        epochs = np.asarray(hist["epochs"], dtype=np.int64)
        val_acc = np.asarray(hist["val_acc"], dtype=np.float64)
        val_loss = np.asarray(hist["val_loss"], dtype=np.float64)
        best_ep = int(metrics["models"][name]["best_epoch"])
        best_idx = int(np.where(epochs == best_ep)[0][0])

        color = s3_figs.MODEL_COLORS[name]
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
    parser = argparse.ArgumentParser(description="Reproduce all 8 figures from tracked VWW-KOS-01 files.")
    parser.add_argument("--out_dir", type=Path, default=REPRO_ROOT / "figures")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    s3_figs.setup_style()

    test_metrics = json.loads((REPRO_ROOT / "results" / "independent_test_stage3_metrics.json").read_text(encoding="utf-8"))
    preds_map = load_test_preds_npz_like(REPRO_ROOT / "predictions" / "independent_test_predictions.csv")

    s3_figs.plot_roc_pr_comparison(test_metrics, preds_map, args.out_dir / "roc_pr_comparison.png")
    s3_figs.plot_pareto_frontier(test_metrics, args.out_dir / "pareto_frontier_iot.png")
    s3_figs.plot_confusion_matrices_4models(test_metrics, args.out_dir / "confusion_matrices_4models.png")
    plot_training_convergence_from_histories(
        test_metrics,
        REPRO_ROOT / "training_logs" / "histories",
        args.out_dir / "training_convergence_50ep.png",
    )

    # Point followup figure loaders strictly at tracked reproducibility/ files
    fol_figs.DEFAULT_PATHS.update({
        "exp1_h1_mlp": REPRO_ROOT / "results" / "followup" / "exp1_h1_mlp.json",
        "exp1_h3_mlp": REPRO_ROOT / "results" / "followup" / "exp1_h3_mlp.json",
        "exp2_summary": REPRO_ROOT / "results" / "followup" / "exp2_multiseed_summary.json",
        "exp3_edge": REPRO_ROOT / "results" / "followup" / "exp3_h1_edge_deploy.json",
        "val_summary": REPRO_ROOT / "results" / "stage3_val_summary.json",
        "test_metrics": REPRO_ROOT / "results" / "independent_test_stage3_metrics.json",
        "ivano04_csv": REPO_ROOT / "reproducibility" / "ivano-04-test" / "results" / "test-results.csv",
    })
    fol_figs.setup_style()
    data = fol_figs.load_inputs()
    fol_figs.plot_fig1_kan_vs_mlp(data, args.out_dir / "fig_f1_kan_vs_mlp.png")
    fol_figs.plot_fig2_multiseed_stability(data, args.out_dir / "fig_f2_multiseed_stability.png")
    fol_figs.plot_fig3_h1_edge_quant_lut(data, args.out_dir / "fig_f3_h1_edge_quant_lut.png")
    fol_figs.plot_fig4_e2e_latency_breakdown(data, args.out_dir / "fig_f4_e2e_latency_breakdown.png")

    for p in sorted(args.out_dir.glob("*.png")):
        print(f"Generated: {p} ({p.stat().st_size / 1000.0:.1f} kB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
