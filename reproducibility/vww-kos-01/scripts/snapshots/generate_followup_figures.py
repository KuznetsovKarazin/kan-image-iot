"""
Generate 4 publication-grade 300 DPI presentation figures for Stage 3.3 follow-up
experiments in `experiment_data/followup_checks/figures/`.

Figures:
  1. fig_f1_kan_vs_mlp.png
  2. fig_f2_multiseed_stability.png
  3. fig_f3_h1_edge_quant_lut.png
  4. fig_f4_e2e_latency_breakdown.png
"""

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = REPO_ROOT / "experiment_data" / "followup_checks" / "results"
DEFAULT_FIG_DIR = REPO_ROOT / "experiment_data" / "followup_checks" / "figures"

DEFAULT_PATHS = {
    "exp1_h1_mlp": RESULTS_DIR / "exp1_h1_mlp.json",
    "exp1_h3_mlp": RESULTS_DIR / "exp1_h3_mlp.json",
    "exp2_summary": RESULTS_DIR / "exp2_multiseed_summary.json",
    "exp3_edge": RESULTS_DIR / "exp3_h1_edge_deploy.json",
    "val_summary": REPO_ROOT / "experiment_data" / "stage3_val_summary.json",
    "test_metrics": REPO_ROOT / "experiment_data" / "stage3_final_eval" / "independent_test_stage3_metrics.json",
    "ivano04_csv": REPO_ROOT / "reproducibility" / "ivano-04-test" / "results" / "test-results.csv",
}

MODEL_COLORS = {
    "Baseline": "#4C566A",
    "H1": "#1F77B4",
    "H1_light": "#8AB8DB",
    "H2": "#D95F02",
    "H3": "#1B9E77",
    "H3_light": "#88D1B8",
}


def setup_style() -> None:
    """Configure matplotlib rcParams to match Stage 3 defense figures."""
    plt.rcParams.update({
        "font.size": 10.5,
        "axes.titlesize": 11.8,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.8,
        "legend.fontsize": 8.8,
        "xtick.labelsize": 9.3,
        "ytick.labelsize": 9.3,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "hatch.linewidth": 0.9,
    })


def load_inputs() -> Dict:
    """Load all JSON and CSV data sources required for the 4 figures."""
    data = {}
    for key in ("exp1_h1_mlp", "exp1_h3_mlp", "exp2_summary", "exp3_edge", "val_summary", "test_metrics"):
        with open(DEFAULT_PATHS[key], "r", encoding="utf-8") as f:
            data[key] = json.load(f)

    ivano_rows = {}
    with open(DEFAULT_PATHS["ivano04_csv"], "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            ivano_rows[row["name"]] = row
    data["ivano04_csv"] = ivano_rows
    return data


def _annotate_pair_delta(
    ax: plt.Axes,
    x_center: float,
    y_top: float,
    text: str,
    color: str,
    dy_offset: float = 0.0,
) -> None:
    """Place a small framed delta badge above a paired bar group."""
    ax.text(
        x_center,
        y_top + dy_offset,
        text,
        ha="center",
        va="bottom",
        fontsize=8.3,
        fontweight="bold",
        color=color,
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor=color, alpha=0.92, linewidth=0.9),
        zorder=6,
    )


def plot_fig1_kan_vs_mlp(data: Dict, out_path: Path) -> None:
    """Figure 1: Paired CNN + KAN vs iso-parameter CNN + MLP ablation (H1, H3)."""
    test_m = data["test_metrics"]["models"]
    h1_mlp = data["exp1_h1_mlp"]
    h3_mlp = data["exp1_h3_mlp"]
    baseline_test = test_m["Baseline"]

    fig, axes = plt.subplots(2, 2, figsize=(14.2, 9.4), constrained_layout=True)
    ax_acc, ax_auc, ax_gray, ax_lat = axes.flat

    bar_w = 0.34
    edge_kw = dict(edgecolor="#222222", linewidth=0.9)

    # ------------------------------------------------------------------
    # Panel A: Test Accuracy @0.5 and @t*
    # ------------------------------------------------------------------
    x_acc = np.arange(4)
    acc_kan = [
        test_m["H1"]["metrics_at_0_5"]["accuracy_pct"],
        test_m["H1"]["metrics_at_frozen_val_f1_opt"]["accuracy_pct"],
        test_m["H3"]["metrics_at_0_5"]["accuracy_pct"],
        test_m["H3"]["metrics_at_frozen_val_f1_opt"]["accuracy_pct"],
    ]
    acc_mlp = [
        h1_mlp["independent_test"]["at_0_5"]["accuracy_pct"],
        h1_mlp["independent_test"]["at_t_star"]["accuracy_pct"],
        h3_mlp["independent_test"]["at_0_5"]["accuracy_pct"],
        h3_mlp["independent_test"]["at_t_star"]["accuracy_pct"],
    ]
    kan_colors_4 = [MODEL_COLORS["H1"], MODEL_COLORS["H1"], MODEL_COLORS["H3"], MODEL_COLORS["H3"]]
    mlp_colors_4 = [MODEL_COLORS["H1_light"], MODEL_COLORS["H1_light"], MODEL_COLORS["H3_light"], MODEL_COLORS["H3_light"]]

    for i in range(4):
        ax_acc.bar(x_acc[i] - bar_w / 2, acc_kan[i], width=bar_w, color=kan_colors_4[i], zorder=3, **edge_kw)
        ax_acc.bar(x_acc[i] + bar_w / 2, acc_mlp[i], width=bar_w, color=mlp_colors_4[i], hatch="///", zorder=3, **edge_kw)
        ax_acc.text(x_acc[i] - bar_w / 2, acc_kan[i] + 0.08, f"{acc_kan[i]:.2f}%", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color="#1A1A1A")
        ax_acc.text(x_acc[i] + bar_w / 2, acc_mlp[i] + 0.08, f"{acc_mlp[i]:.2f}%", ha="center", va="bottom", fontsize=8.4, color="#2E3440")
        diff = acc_kan[i] - acc_mlp[i]
        pair_color = MODEL_COLORS["H1"] if i < 2 else MODEL_COLORS["H3"]
        _annotate_pair_delta(ax_acc, x_acc[i], max(acc_kan[i], acc_mlp[i]), f"+{diff:.2f} pp", pair_color, dy_offset=0.55)

    ax_acc.axvline(1.5, color="#CCCCCC", linestyle="-", lw=1.0, zorder=1)
    ax_acc.set_xticks(x_acc)
    ax_acc.set_xticklabels(["H1 @0.50", "H1 @t*", "H3 @0.50", "H3 @t*"])
    ax_acc.set_ylim(83.5, 90.3)
    ax_acc.set_ylabel("Independent Test Accuracy (%) [higher is better]")
    ax_acc.set_title("A. Independent Test Accuracy (@0.50 & Frozen @t*)")
    ax_acc.grid(True, axis="y", linestyle=":", alpha=0.5)
    ax_acc.text(
        0.02, 0.96,
        f"Ref. Baseline @0.50 = {baseline_test['metrics_at_0_5']['accuracy_pct']:.2f}%",
        transform=ax_acc.transAxes, ha="left", va="top", fontsize=8.3, color=MODEL_COLORS["Baseline"],
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#F4F6F8", edgecolor="#BDC3C7", alpha=0.95),
    )

    # ------------------------------------------------------------------
    # Panel B: Test ROC-AUC
    # ------------------------------------------------------------------
    x_auc = np.arange(2)
    auc_kan = [test_m["H1"]["roc_auc"], test_m["H3"]["roc_auc"]]
    auc_mlp = [h1_mlp["independent_test"]["at_0_5"]["roc_auc"], h3_mlp["independent_test"]["at_0_5"]["roc_auc"]]
    kan_colors_2 = [MODEL_COLORS["H1"], MODEL_COLORS["H3"]]
    mlp_colors_2 = [MODEL_COLORS["H1_light"], MODEL_COLORS["H3_light"]]

    for i in range(2):
        ax_auc.bar(x_auc[i] - bar_w / 2, auc_kan[i], width=bar_w, color=kan_colors_2[i], zorder=3, **edge_kw)
        ax_auc.bar(x_auc[i] + bar_w / 2, auc_mlp[i], width=bar_w, color=mlp_colors_2[i], hatch="///", zorder=3, **edge_kw)
        ax_auc.text(x_auc[i] - bar_w / 2, auc_kan[i] + 0.0005, f"{auc_kan[i]:.4f}", ha="center", va="bottom", fontsize=8.8, fontweight="bold")
        ax_auc.text(x_auc[i] + bar_w / 2, auc_mlp[i] + 0.0005, f"{auc_mlp[i]:.4f}", ha="center", va="bottom", fontsize=8.8)
        diff = auc_kan[i] - auc_mlp[i]
        _annotate_pair_delta(ax_auc, x_auc[i], max(auc_kan[i], auc_mlp[i]), f"+{diff:.4f} AUC", kan_colors_2[i], dy_offset=0.0032)

    ax_auc.set_xticks(x_auc)
    ax_auc.set_xticklabels(["H1 (FastRes-SE, 76.4k params)", "H3 (MBConv-SE, 98.6k params)"])
    ax_auc.set_ylim(0.915, 0.957)
    ax_auc.set_ylabel("Independent Test ROC-AUC [higher is better]")
    ax_auc.set_title("B. Independent Test ROC-AUC (Iso-Parameter Heads)")
    ax_auc.grid(True, axis="y", linestyle=":", alpha=0.5)
    ax_auc.text(
        0.02, 0.96,
        f"Ref. Baseline ROC-AUC = {baseline_test['roc_auc']:.4f}",
        transform=ax_auc.transAxes, ha="left", va="top", fontsize=8.3, color=MODEL_COLORS["Baseline"],
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#F4F6F8", edgecolor="#BDC3C7", alpha=0.95),
    )

    # ------------------------------------------------------------------
    # Panel C: Test Near-Grayscale FPR @0.5
    # ------------------------------------------------------------------
    gray_kan = [
        test_m["H1"]["metrics_at_0_5"]["near_grayscale_fpr"] * 100.0,
        test_m["H3"]["metrics_at_0_5"]["near_grayscale_fpr"] * 100.0,
    ]
    gray_fp_kan = [
        test_m["H1"]["metrics_at_0_5"]["near_grayscale_fp"],
        test_m["H3"]["metrics_at_0_5"]["near_grayscale_fp"],
    ]
    gray_mlp = [
        h1_mlp["independent_test"]["at_0_5"]["near_grayscale_fpr"] * 100.0,
        h3_mlp["independent_test"]["at_0_5"]["near_grayscale_fpr"] * 100.0,
    ]
    gray_fp_mlp = [
        h1_mlp["independent_test"]["at_0_5"]["near_grayscale_fp"],
        h3_mlp["independent_test"]["at_0_5"]["near_grayscale_fp"],
    ]
    n_gray_neg = test_m["H1"]["metrics_at_0_5"]["near_grayscale_neg_count"]
    base_gray_fpr = baseline_test["metrics_at_0_5"]["near_grayscale_fpr"] * 100.0
    base_gray_fp = baseline_test["metrics_at_0_5"]["near_grayscale_fp"]

    for i in range(2):
        ax_gray.bar(x_auc[i] - bar_w / 2, gray_kan[i], width=bar_w, color=kan_colors_2[i], zorder=3, **edge_kw)
        ax_gray.bar(x_auc[i] + bar_w / 2, gray_mlp[i], width=bar_w, color=mlp_colors_2[i], hatch="///", zorder=3, **edge_kw)
        ax_gray.text(
            x_auc[i] - bar_w / 2, gray_kan[i] + 0.6,
            f"{gray_kan[i]:.2f}%\n({gray_fp_kan[i]}/{n_gray_neg})",
            ha="center", va="bottom", fontsize=8.4, fontweight="bold",
        )
        ax_gray.text(
            x_auc[i] + bar_w / 2, gray_mlp[i] + 0.6,
            f"{gray_mlp[i]:.2f}%\n({gray_fp_mlp[i]}/{n_gray_neg})",
            ha="center", va="bottom", fontsize=8.4,
        )

    _annotate_pair_delta(ax_gray, x_auc[0], max(gray_kan[0], gray_mlp[0]), "+9.52 pp (H1-MLP lower Recall)", MODEL_COLORS["H1"], dy_offset=5.2)
    _annotate_pair_delta(ax_gray, x_auc[1], max(gray_kan[1], gray_mlp[1]), "-9.52 pp (2.00x lower FPR)", MODEL_COLORS["H3"], dy_offset=5.2)

    ax_gray.axhline(base_gray_fpr, color=MODEL_COLORS["Baseline"], linestyle="--", lw=1.4, zorder=2,
                    label=f"Baseline @0.50: {base_gray_fpr:.2f}% ({base_gray_fp}/{n_gray_neg})")
    ax_gray.set_xticks(x_auc)
    ax_gray.set_xticklabels(["H1 (Stage 1, no photometrics)", "H3 (Full VWW photometrics)"])
    ax_gray.set_ylim(0, 47.0)
    ax_gray.set_ylabel(f"Near-Grayscale FPR @0.50 (%, N_neg={n_gray_neg}) [lower is better]")
    ax_gray.set_title("C. Near-Grayscale False Positive Rate @0.50")
    ax_gray.grid(True, axis="y", linestyle=":", alpha=0.5)
    ax_gray.legend(loc="upper right", frameon=True, framealpha=0.92)

    # ------------------------------------------------------------------
    # Panel D: Paired CPU batch=1 1T / 8T median latency (ms)
    # ------------------------------------------------------------------
    x_lat = np.arange(4)
    lat_kan = [
        h1_mlp["cpu_latency_batch1"]["kan_ref_1T"]["median_ms"],
        h1_mlp["cpu_latency_batch1"]["kan_ref_8T"]["median_ms"],
        h3_mlp["cpu_latency_batch1"]["kan_ref_1T"]["median_ms"],
        h3_mlp["cpu_latency_batch1"]["kan_ref_8T"]["median_ms"],
    ]
    lat_mlp = [
        h1_mlp["cpu_latency_batch1"]["mlp_1T"]["median_ms"],
        h1_mlp["cpu_latency_batch1"]["mlp_8T"]["median_ms"],
        h3_mlp["cpu_latency_batch1"]["mlp_1T"]["median_ms"],
        h3_mlp["cpu_latency_batch1"]["mlp_8T"]["median_ms"],
    ]
    base_1t = baseline_test["benchmark"]["cpu_batch1_threads1"]["median_ms"]

    for i in range(4):
        ax_lat.bar(x_lat[i] - bar_w / 2, lat_kan[i], width=bar_w, color=kan_colors_4[i], zorder=3, **edge_kw)
        ax_lat.bar(x_lat[i] + bar_w / 2, lat_mlp[i], width=bar_w, color=mlp_colors_4[i], hatch="///", zorder=3, **edge_kw)
        ax_lat.text(x_lat[i] - bar_w / 2, lat_kan[i] + 0.03, f"{lat_kan[i]:.2f}", ha="center", va="bottom", fontsize=8.4, fontweight="bold")
        ax_lat.text(x_lat[i] + bar_w / 2, lat_mlp[i] + 0.03, f"{lat_mlp[i]:.2f}", ha="center", va="bottom", fontsize=8.4)
        ratio = lat_kan[i] / lat_mlp[i]
        pair_color = MODEL_COLORS["H1"] if i < 2 else MODEL_COLORS["H3"]
        _annotate_pair_delta(ax_lat, x_lat[i], max(lat_kan[i], lat_mlp[i]), f"{ratio:.2f}x", pair_color, dy_offset=0.18)

    ax_lat.axvline(1.5, color="#CCCCCC", linestyle="-", lw=1.0, zorder=1)
    ax_lat.axhline(base_1t, color=MODEL_COLORS["Baseline"], linestyle="--", lw=1.4, zorder=2,
                   label=f"Baseline 1T median: {base_1t:.2f} ms")
    ax_lat.set_xticks(x_lat)
    ax_lat.set_xticklabels(["H1 (1T)", "H1 (8T)", "H3 (1T)", "H3 (8T)"])
    ax_lat.set_ylim(0, 2.58)
    ax_lat.set_ylabel("Paired CPU batch=1 Median Latency (ms) [lower is faster]")
    ax_lat.set_title("D. Paired FP32 CPU Inference Latency (batch=1)")
    ax_lat.grid(True, axis="y", linestyle=":", alpha=0.5)
    ax_lat.legend(loc="upper left", frameon=True, framealpha=0.92)

    # Shared legend for head type & architecture
    legend_handles = [
        mpatches.Patch(facecolor=MODEL_COLORS["H1"], label="H1: FastRes-SE + KAN [32,12,2] (76,406 params)", **edge_kw),
        mpatches.Patch(facecolor=MODEL_COLORS["H1_light"], hatch="///", label="H1-MLP: FastRes-SE + MLP [32,203,2] (76,401 params)", **edge_kw),
        mpatches.Patch(facecolor=MODEL_COLORS["H3"], label="H3: MBConv-SE + KAN [64,16,2] (98,600 params)", **edge_kw),
        mpatches.Patch(facecolor=MODEL_COLORS["H3_light"], hatch="///", label="H3-MLP: MBConv-SE + MLP [64,267,2] (98,563 params)", **edge_kw),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.055),
        ncol=2,
        frameon=True,
        framealpha=0.95,
        fontsize=9.2,
    )
    fig.suptitle(
        "Paired Iso-Parameter Ablation: CNN + B-Spline KAN vs. CNN + MLP (independent_test, n = 4,000)",
        fontsize=13.2,
        fontweight="bold",
        y=1.095,
    )

    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig2_multiseed_stability(data: Dict, out_path: Path) -> None:
    """Figure 2: Multi-seed stability (seeds 42, 43, 44; mean +/- std, ddof=1) for H2 and H3."""
    exp2 = data["exp2_summary"]
    val_base = data["val_summary"]["models"]["Baseline"]
    test_base = data["test_metrics"]["models"]["Baseline"]

    fig, axes = plt.subplots(1, 3, figsize=(15.4, 5.6), constrained_layout=True)

    panel_specs = [
        {
            "key": "accuracy_pct",
            "title": "A. Accuracy @0.50 (%)",
            "ylabel": "Accuracy @0.50 (%) [higher is better]",
            "base_val": val_base["metrics_at_0_5"]["accuracy"] * 100.0,
            "base_test": test_base["metrics_at_0_5"]["accuracy_pct"],
            "ylim": (80.0, 90.0),
            "fmt": "{:.2f}%",
            "text_dy": 0.45,
        },
        {
            "key": "roc_auc",
            "title": "B. ROC-AUC",
            "ylabel": "ROC-AUC [higher is better]",
            "base_val": val_base["roc_auc"],
            "base_test": test_base["roc_auc"],
            "ylim": (0.890, 0.958),
            "fmt": "{:.4f}",
            "text_dy": 0.0032,
        },
        {
            "key": "person_f1",
            "title": "C. Person F1 @0.50",
            "ylabel": "Person F1 @0.50 [higher is better]",
            "base_val": val_base["metrics_at_0_5"]["person_f1"],
            "base_test": test_base["metrics_at_0_5"]["person"]["f1"],
            "ylim": (0.788, 0.896),
            "fmt": "{:.4f}",
            "text_dy": 0.0048,
        },
    ]

    seed_markers = ["o", "^", "s"]
    seed_offsets = [-0.055, 0.0, 0.055]
    seeds = exp2["seeds"]

    for ax, spec in zip(axes, panel_specs):
        mkey = spec["key"]
        split_centers = np.array([0.0, 1.0])
        model_shift = {"H2": -0.21, "H3": 0.21}
        model_map = {"H2": "fastres_se_wide", "H3": "mbconv_se_isoparam"}

        # Baseline reference segments per split
        ax.plot([-0.36, 0.36], [spec["base_val"], spec["base_val"]],
                color=MODEL_COLORS["Baseline"], linestyle="--", lw=1.7, zorder=2, label="Baseline (seed=42)")
        ax.plot([0.64, 1.36], [spec["base_test"], spec["base_test"]],
                color=MODEL_COLORS["Baseline"], linestyle="--", lw=1.7, zorder=2)

        val_str = spec["fmt"].format(spec["base_val"])
        test_str = spec["fmt"].format(spec["base_test"])
        ax.text(0.0, spec["base_val"] + spec["text_dy"] * 0.45, f"Baseline val: {val_str}",
                ha="center", va="bottom", fontsize=8.1, color=MODEL_COLORS["Baseline"], fontweight="bold")
        ax.text(1.0, spec["base_test"] + spec["text_dy"] * 0.45, f"Baseline test: {test_str}",
                ha="center", va="bottom", fontsize=8.1, color=MODEL_COLORS["Baseline"], fontweight="bold")

        for s_idx, split in enumerate(["val", "independent_test"]):
            cx = split_centers[s_idx]
            for alias in ("H2", "H3"):
                entry = exp2["models"][model_map[alias]][split]["at_0_5"][mkey]
                mean_v = entry["mean"]
                std_v = entry["std"]
                vals = entry["values"]
                px = cx + model_shift[alias]
                col = MODEL_COLORS[alias]

                # Shaded ±1 std band and error bar
                ax.errorbar(
                    [px], [mean_v], yerr=[std_v],
                    fmt="D", color=col, ecolor=col, elinewidth=2.2,
                    capsize=6, capthick=1.6, markersize=6.8,
                    markeredgecolor="black", markeredgewidth=0.8, zorder=4,
                )

                # Individual seed dots slightly jittered horizontally
                for k_i, (val_i, mk, dx) in enumerate(zip(vals, seed_markers, seed_offsets)):
                    ax.scatter(
                        [px + dx], [val_i],
                        marker=mk, s=34, facecolor="white", edgecolor=col,
                        linewidth=1.4, zorder=5,
                    )

                mean_txt = spec["fmt"].format(mean_v).rstrip("%")
                std_txt = f"{std_v:.2f}%" if mkey == "accuracy_pct" else f"{std_v:.4f}"
                y_label_pos = max(max(vals), mean_v + std_v) + spec["text_dy"]
                ax.text(
                    px, y_label_pos,
                    f"{alias}\n{mean_txt}±{std_txt}",
                    ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=col,
                )

        ax.axvline(0.5, color="#D8DEE9", linestyle="-", lw=1.0, zorder=1)
        ax.set_xticks(split_centers)
        ax.set_xticklabels(["val\n(n = 4,830)", "independent_test\n(n = 4,000)"])
        ax.set_xlim(-0.52, 1.52)
        ax.set_ylim(*spec["ylim"])
        ax.set_ylabel(spec["ylabel"])
        ax.set_title(spec["title"])
        ax.grid(True, axis="y", linestyle=":", alpha=0.5)

    # Shared legend
    legend_handles = [
        plt.Line2D([0], [0], marker="D", color=MODEL_COLORS["H2"], lw=2.0, markersize=7,
                   markeredgecolor="black", label="H2: fastres_se_wide (mean ± std, ddof=1)"),
        plt.Line2D([0], [0], marker="D", color=MODEL_COLORS["H3"], lw=2.0, markersize=7,
                   markeredgecolor="black", label="H3: mbconv_se_isoparam (mean ± std, ddof=1)"),
        plt.Line2D([0], [0], color=MODEL_COLORS["Baseline"], linestyle="--", lw=1.7,
                   label="Baseline reference (seed 42)"),
    ] + [
        plt.Line2D([0], [0], marker=mk, color="none", markerfacecolor="white",
                   markeredgecolor="#444444", markeredgewidth=1.4, markersize=6.5, label=f"Seed {sd}")
        for sd, mk in zip(seeds, seed_markers)
    ]

    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.12),
        ncol=3,
        frameon=True,
        framealpha=0.95,
        fontsize=9.0,
    )
    fig.suptitle(
        "Multi-Seed Training Stability Across 3 Deterministic Seeds (42, 43, 44; Operating Point @0.50)",
        fontsize=13.0,
        fontweight="bold",
        y=1.175,
    )

    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig3_h1_edge_quant_lut(data: Dict, out_path: Path) -> None:
    """Figure 3: H1 edge quantization & LUT-KAN memory-accuracy trade-off + IVANO-04 LUT comparison."""
    exp3 = data["exp3_edge"]
    ivano = data["ivano04_csv"]

    fp = exp3["fp32_reference"]
    dyn = exp3["dynamic_int8_linear_only"]
    s_qnn = exp3["static_int8_ptq_cnn"]["qnnpack"]
    s_x86 = exp3["static_int8_ptq_cnn"]["x86"]
    luts = exp3["ivano04_lut_kan"]["variants"]

    # Dynamic INT8 raw bytes: quantizes only projection.1 (3,584 weights: 4 bytes -> 1 byte)
    dyn_raw_bytes = fp["raw_total_bytes"] - 3 * 3584

    rows = [
        ("FP32 CPU (Ref.)", fp["raw_cnn_bytes"] / 1000.0, fp["raw_kan_bytes"] / 1000.0,
         fp["test_at_0_5"]["accuracy_pct"], fp["test_at_0_5"]["roc_auc"], "PyKAN FP32"),
        ("Dynamic INT8 (Linear)", (fp["raw_cnn_bytes"] - 3 * 3584) / 1000.0, fp["raw_kan_bytes"] / 1000.0,
         dyn["test_at_0_5"]["accuracy_pct"], dyn["test_at_0_5"]["roc_auc"], "PyKAN FP32"),
        ("Static INT8 (qnnpack) + FP32 KAN", s_qnn["cnn_raw_bytes"]["total_raw_bytes"] / 1000.0, fp["raw_kan_bytes"] / 1000.0,
         s_qnn["test_at_0_5"]["accuracy_pct"], s_qnn["test_at_0_5"]["roc_auc"], "PyKAN FP32"),
        ("Static INT8 (x86) + FP32 KAN", s_x86["cnn_raw_bytes"]["total_raw_bytes"] / 1000.0, fp["raw_kan_bytes"] / 1000.0,
         s_x86["test_at_0_5"]["accuracy_pct"], s_x86["test_at_0_5"]["roc_auc"], "PyKAN FP32"),
        ("FP32 CNN + LUT-KAN (L=16)", fp["raw_cnn_bytes"] / 1000.0, luts["fp32_cnn_lut_uniform_L16"]["lut_bytes"] / 1000.0,
         luts["fp32_cnn_lut_uniform_L16"]["test_at_0_5"]["accuracy_pct"], luts["fp32_cnn_lut_uniform_L16"]["test_at_0_5"]["roc_auc"], "LUT-KAN"),
        ("FP32 CNN + LUT-KAN (L=8)", fp["raw_cnn_bytes"] / 1000.0, luts["fp32_cnn_lut_uniform_L8"]["lut_bytes"] / 1000.0,
         luts["fp32_cnn_lut_uniform_L8"]["test_at_0_5"]["accuracy_pct"], luts["fp32_cnn_lut_uniform_L8"]["test_at_0_5"]["roc_auc"], "LUT-KAN"),
        ("Static INT8 (x86) + LUT (L=16)", s_x86["cnn_raw_bytes"]["total_raw_bytes"] / 1000.0, luts["int8_x86_cnn_lut_uniform_L16"]["lut_bytes"] / 1000.0,
         luts["int8_x86_cnn_lut_uniform_L16"]["test_at_0_5"]["accuracy_pct"], luts["int8_x86_cnn_lut_uniform_L16"]["test_at_0_5"]["roc_auc"], "LUT-KAN"),
        ("Static INT8 (x86) + LUT (L=8)", s_x86["cnn_raw_bytes"]["total_raw_bytes"] / 1000.0, luts["int8_x86_cnn_lut_uniform_L8"]["lut_bytes"] / 1000.0,
         luts["int8_x86_cnn_lut_uniform_L8"]["test_at_0_5"]["accuracy_pct"], luts["int8_x86_cnn_lut_uniform_L8"]["test_at_0_5"]["roc_auc"], "LUT-KAN"),
    ]
    assert abs((dyn_raw_bytes / 1000.0) - (rows[1][1] + rows[1][2])) < 1e-9

    # Plot top-to-bottom in the exact logical order
    rows_plot = list(reversed(rows))
    y_pos = np.arange(len(rows_plot))

    fig = plt.figure(figsize=(16.8, 6.2), constrained_layout=True)
    gs = fig.add_gridspec(1, 4, width_ratios=[1.55, 0.88, 0.88, 1.18])
    ax_mem = fig.add_subplot(gs[0, 0])
    ax_acc = fig.add_subplot(gs[0, 1], sharey=ax_mem)
    ax_auc = fig.add_subplot(gs[0, 2], sharey=ax_mem)
    ax_lut = fig.add_subplot(gs[0, 3])

    cnn_vals = np.array([r[1] for r in rows_plot])
    head_vals = np.array([r[2] for r in rows_plot])
    tot_vals = cnn_vals + head_vals
    acc_vals = np.array([r[3] for r in rows_plot])
    auc_vals = np.array([r[4] for r in rows_plot])
    labels_y = [r[0] for r in rows_plot]

    cnn_colors = ["#7B9EC4" if "FP32 CNN" in lbl or "FP32 CPU" in lbl or "Dynamic" in lbl else "#1F77B4" for lbl in labels_y]
    head_colors = ["#D95F02" if r[5] == "LUT-KAN" else "#4C566A" for r in rows_plot]

    # Panel A: Memory Footprint (kB)
    ax_mem.barh(y_pos, cnn_vals, height=0.58, color=cnn_colors, edgecolor="#222222", linewidth=0.85, zorder=3)
    ax_mem.barh(y_pos, head_vals, left=cnn_vals, height=0.58, color=head_colors, edgecolor="#222222", linewidth=0.85, zorder=3)

    fp32_tot_kb = fp["raw_total_bytes"] / 1000.0
    ax_mem.axvline(fp32_tot_kb, color="#555555", linestyle="--", lw=1.2, zorder=2, label=f"FP32 ref: {fp32_tot_kb:.2f} kB")

    for idx, (tot, lbl) in enumerate(zip(tot_vals, labels_y)):
        prefix = "~" if "Dynamic" in lbl else ""
        ratio_txt = f" ({fp32_tot_kb / tot:.2f}x)" if tot < 200 else ""
        fw = "bold" if "LUT (L=8)" in lbl or "qnnpack" in lbl else "normal"
        ax_mem.text(tot + 6.0, y_pos[idx], f"{prefix}{tot:.2f} kB{ratio_txt}", va="center", ha="left", fontsize=8.4, fontweight=fw)

    ax_mem.set_yticks(y_pos)
    ax_mem.set_yticklabels(labels_y, fontsize=9.0)
    ax_mem.set_xlim(0, 480)
    ax_mem.set_xlabel("Raw Model Weights + LUT Memory (kB) [lower is smaller]")
    ax_mem.set_title("A. H1 Edge Memory Breakdown")
    ax_mem.grid(True, axis="x", linestyle=":", alpha=0.5)
    mem_leg = [
        mpatches.Patch(facecolor="#7B9EC4", edgecolor="#222222", label="CNN (FP32 / Dyn.)"),
        mpatches.Patch(facecolor="#1F77B4", edgecolor="#222222", label="CNN (Static INT8)"),
        mpatches.Patch(facecolor="#4C566A", edgecolor="#222222", label="PyKAN FP32 Head"),
        mpatches.Patch(facecolor="#D95F02", edgecolor="#222222", label="LUT-KAN (uint8/FP16)"),
    ]
    ax_mem.legend(handles=mem_leg, loc="center right", bbox_to_anchor=(0.99, 0.56), frameon=True, framealpha=0.95, fontsize=7.9)

    # Panel B: Test Accuracy @0.5
    fp32_acc = fp["test_at_0_5"]["accuracy_pct"]
    ax_acc.axvline(fp32_acc, color="#555555", linestyle="--", lw=1.2, zorder=2)
    for idx, acc in enumerate(acc_vals):
        col = "#D95F02" if "LUT" in labels_y[idx] else "#1F77B4"
        ax_acc.hlines(y_pos[idx], 85.0, acc, color=col, lw=2.0, alpha=0.55, zorder=2)
        ax_acc.scatter([acc], [y_pos[idx]], color=col, s=62, edgecolor="#222222", linewidth=0.9, zorder=4)
        ax_acc.text(acc + 0.045, y_pos[idx], f"{acc:.2f}%", va="center", ha="left", fontsize=8.4, fontweight="bold")
    ax_acc.set_xlim(85.0, 86.25)
    ax_acc.set_xlabel("Test Acc @0.50 (%)")
    ax_acc.set_title("B. Test Accuracy Preservation")
    ax_acc.grid(True, axis="x", linestyle=":", alpha=0.5)
    plt.setp(ax_acc.get_yticklabels(), visible=False)

    # Panel C: Test ROC-AUC
    fp32_auc = fp["test_at_0_5"]["roc_auc"]
    ax_auc.axvline(fp32_auc, color="#555555", linestyle="--", lw=1.2, zorder=2)
    for idx, auc_v in enumerate(auc_vals):
        col = "#D95F02" if "LUT" in labels_y[idx] else "#1F77B4"
        ax_auc.hlines(y_pos[idx], 0.924, auc_v, color=col, lw=2.0, alpha=0.55, zorder=2)
        ax_auc.scatter([auc_v], [y_pos[idx]], color=col, s=62, edgecolor="#222222", linewidth=0.9, zorder=4)
        ax_auc.text(auc_v + 0.00035, y_pos[idx], f"{auc_v:.4f}", va="center", ha="left", fontsize=8.4, fontweight="bold")
    ax_auc.set_xlim(0.924, 0.9322)
    ax_auc.set_xlabel("Test ROC-AUC")
    ax_auc.set_title("C. Test ROC-AUC Preservation")
    ax_auc.grid(True, axis="x", linestyle=":", alpha=0.5)
    plt.setp(ax_auc.get_yticklabels(), visible=False)

    # Panel D: LUT-KAN Head Size Comparison (IVANO-04 Baseline vs H1)
    base_l16_kb = float(ivano["lut_uniform_l16"]["lut_bytes"]) / 1000.0
    base_l8_kb = float(ivano["lut_uniform_l8"]["lut_bytes"]) / 1000.0
    h1_l16_kb = luts["fp32_cnn_lut_uniform_L16"]["lut_bytes"] / 1000.0
    h1_l8_kb = luts["fp32_cnn_lut_uniform_L8"]["lut_bytes"] / 1000.0

    x_g = np.arange(2)
    bw = 0.34
    base_bars = [base_l16_kb, base_l8_kb]
    h1_bars = [h1_l16_kb, h1_l8_kb]

    ax_lut.bar(x_g - bw / 2, base_bars, width=bw, color=MODEL_COLORS["Baseline"], edgecolor="#222222", linewidth=0.9,
               zorder=3, label="IVANO-04 Baseline [64,24,16,8,2]\n(2,064 edges)")
    ax_lut.bar(x_g + bw / 2, h1_bars, width=bw, color=MODEL_COLORS["H1"], edgecolor="#222222", linewidth=0.9,
               zorder=3, label="H1 [32,12,2] (408 edges)")

    for i in range(2):
        ax_lut.text(x_g[i] - bw / 2, base_bars[i] + 8.0, f"{base_bars[i]:.2f}\nkB", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=MODEL_COLORS["Baseline"])
        ax_lut.text(x_g[i] + bw / 2, h1_bars[i] + 8.0, f"{h1_bars[i]:.2f}\nkB", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=MODEL_COLORS["H1"])
        red = base_bars[i] / h1_bars[i]
        ax_lut.text(
            x_g[i] + bw / 2, h1_bars[i] + 55.0,
            f"-{red:.2f}x",
            ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=MODEL_COLORS["H1"],
            bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor=MODEL_COLORS["H1"], alpha=0.92),
        )

    ax_lut.annotate(
        f"L=8 H1 vs L=16 Base:\n{base_l16_kb / h1_l8_kb:.2f}x smaller",
        xy=(x_g[1] + bw / 2, h1_l8_kb + 102.0),
        xytext=(0.73, 0.72),
        textcoords="axes fraction",
        ha="center",
        fontsize=8.1,
        fontweight="bold",
        color="#B22222",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#FFF5F5", edgecolor="#B22222", linewidth=0.9),
        arrowprops=dict(arrowstyle="->", color="#B22222", lw=1.1, connectionstyle="arc3,rad=-0.12"),
        zorder=6,
    )

    ax_lut.set_xticks(x_g)
    ax_lut.set_xticklabels(["Uniform L=16", "Uniform L=8"])
    ax_lut.set_ylim(0, 610)
    ax_lut.set_ylabel("LUT-KAN Head Size (kB) [lower is smaller]")
    ax_lut.set_title("D. LUT-KAN Head: Baseline vs. H1")
    ax_lut.grid(True, axis="y", linestyle=":", alpha=0.5)
    ax_lut.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=8.0)

    fig.suptitle(
        "H1 Edge Deployment: Static INT8 PTQ + IVANO-04 LUT-KAN Compression vs. Detection Quality (n = 4,000)",
        fontsize=13.0,
        fontweight="bold",
        y=1.05,
    )
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig4_e2e_latency_breakdown(data: Dict, out_path: Path) -> None:
    """Figure 4: End-to-End CPU batch=1 latency breakdown (1T and 8T) for H1."""
    exp3 = data["exp3_edge"]
    test_m = data["test_metrics"]["models"]
    m_only = exp3["latency_model_only"]
    e2e = exp3["latency_end_to_end_jpeg_resize"]
    base_1t = test_m["Baseline"]["benchmark"]["cpu_batch1_threads1"]["median_ms"]
    base_8t = test_m["Baseline"]["benchmark"]["cpu_batch1_threads8"]["median_ms"]

    fig, (ax_1t, ax_8t) = plt.subplots(1, 2, figsize=(14.4, 6.0), sharey=True, constrained_layout=True)

    modes = [
        ("Model-only\n(Tensor)", None),
        ("128×128\nJPEG\n(RAM)", "prepared_128_mem"),
        ("128×128\nJPEG\n(Disk)", "prepared_128_disk"),
        ("Raw COCO\n~562×491\n(RAM)", "raw_coco_mem"),
        ("Raw COCO\n~562×491\n(Disk)", "raw_coco_disk"),
    ]

    c_fwd = MODEL_COLORS["H1"]
    c_res = "#E69F00"
    c_dec = "#D55E00"
    edge_kw = dict(edgecolor="#222222", linewidth=0.85)

    for ax, thread_suffix, title_str, base_ref in [
        (ax_1t, "1T", "A. CPU 1-Thread (IoT Edge Target)", base_1t),
        (ax_8t, "8T", "B. CPU 8-Thread (Desktop / Gateway)", base_8t),
    ]:
        x = np.arange(len(modes))
        bw = 0.56

        for i, (_, key_prefix) in enumerate(modes):
            if key_prefix is None:
                fwd_ms = m_only[f"fp32_{thread_suffix}"]["median_ms"]
                res_ms = 0.0
                dec_ms = 0.0
                tot_ms = fwd_ms
                fps_med = 1000.0 / tot_ms
            else:
                entry = e2e[f"{key_prefix}_{thread_suffix}"]
                fwd_ms = entry["model_forward_softmax"]["median_ms"]
                res_ms = entry["resize_tensor_norm"]["median_ms"]
                dec_ms = entry["jpeg_decode"]["median_ms"]
                tot_ms = entry["total_e2e"]["median_ms"]
                fps_med = entry["e2e_fps_median"]

            # Stacked bottom-to-top: Model Forward -> Resize & Norm -> JPEG Decode
            ax.bar(x[i], fwd_ms, width=bw, color=c_fwd, zorder=3, **edge_kw)
            if res_ms > 0:
                ax.bar(x[i], res_ms, bottom=fwd_ms, width=bw, color=c_res, zorder=3, **edge_kw)
            if dec_ms > 0:
                ax.bar(x[i], dec_ms, bottom=fwd_ms + res_ms, width=bw, color=c_dec, zorder=3, **edge_kw)

            # Segment labels inside tall segments
            if fwd_ms >= 0.45:
                ax.text(x[i], fwd_ms / 2.0, f"{fwd_ms:.2f}", ha="center", va="center", color="white", fontsize=8.4, fontweight="bold", zorder=5)
            if res_ms >= 0.45:
                ax.text(x[i], fwd_ms + res_ms / 2.0, f"{res_ms:.2f}", ha="center", va="center", color="#1A1A1A", fontsize=8.3, fontweight="bold", zorder=5)
            if dec_ms >= 0.45:
                ax.text(x[i], fwd_ms + res_ms + dec_ms / 2.0, f"{dec_ms:.2f}", ha="center", va="center", color="white", fontsize=8.4, fontweight="bold", zorder=5)

            # Total median ms + E2E FPS above bar
            stack_top = fwd_ms + res_ms + dec_ms
            if key_prefix is not None and (dec_ms + res_ms) < 0.35:
                pre_pct = (dec_ms + res_ms) / stack_top * 100.0
                top_txt = f"{tot_ms:.2f} ms\n({fps_med:.0f} FPS)\n[pre: {dec_ms + res_ms:.2f} ms, {pre_pct:.0f}%]"
            elif key_prefix is not None:
                pre_pct = (dec_ms + res_ms) / stack_top * 100.0
                top_txt = f"{tot_ms:.2f} ms\n({fps_med:.0f} FPS)\n[pre: {pre_pct:.0f}%]"
            else:
                top_txt = f"{tot_ms:.2f} ms\n({fps_med:.0f} FPS)"

            ax.text(
                x[i], stack_top + 0.08, top_txt,
                ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#1A1A1A",
                bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.88),
                zorder=6,
            )

        ax.axhline(base_ref, color=MODEL_COLORS["Baseline"], linestyle="--", lw=1.4, zorder=2,
                   label=f"Baseline Model-only ({thread_suffix}): {base_ref:.2f} ms")
        ax.set_xticks(x)
        ax.set_xticklabels([m[0] for m in modes], fontsize=8.7)
        ax.set_title(title_str)
        ax.grid(True, axis="y", linestyle=":", alpha=0.5)
        ax.legend(loc="upper left", frameon=True, framealpha=0.93, fontsize=8.6)

    ax_1t.set_ylim(0, 4.95)
    ax_1t.set_ylabel("Median Latency per Frame (ms, batch=1) [lower is faster]")

    stage_handles = [
        mpatches.Patch(facecolor=c_dec, label="1. JPEG Decode (PIL)", **edge_kw),
        mpatches.Patch(facecolor=c_res, label="2. Resize (128×128) & Normalize", **edge_kw),
        mpatches.Patch(facecolor=c_fwd, label="3. H1 Forward + Softmax (FP32 CPU)", **edge_kw),
    ]
    fig.legend(
        handles=stage_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.06),
        ncol=3,
        frameon=True,
        framealpha=0.95,
        fontsize=9.2,
    )
    fig.suptitle(
        "H1 Real-World End-to-End CPU Latency Breakdown (batch = 1, 500 frames; FPS = 1000 / median ms)",
        fontsize=13.0,
        fontweight="bold",
        y=1.11,
    )

    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate 300 DPI Stage 3.3 follow-up figures.")
    parser.add_argument("--fig_dir", type=str, default=str(DEFAULT_FIG_DIR))
    args = parser.parse_args()

    setup_style()
    fig_dir = Path(args.fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    data = load_inputs()

    outputs = [
        (fig_dir / "fig_f1_kan_vs_mlp.png", plot_fig1_kan_vs_mlp),
        (fig_dir / "fig_f2_multiseed_stability.png", plot_fig2_multiseed_stability),
        (fig_dir / "fig_f3_h1_edge_quant_lut.png", plot_fig3_h1_edge_quant_lut),
        (fig_dir / "fig_f4_e2e_latency_breakdown.png", plot_fig4_e2e_latency_breakdown),
    ]
    for path, fn in outputs:
        fn(data, path)
        print(f"Saved figure: {path} ({path.stat().st_size / 1000.0:.1f} kB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
