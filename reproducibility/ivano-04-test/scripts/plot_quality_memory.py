"""Plot quality and LUT memory from an IVANO-04 evaluation CSV."""

import argparse
import csv
from math import isfinite
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.colors import is_color_like
from matplotlib.markers import MarkerStyle
from matplotlib.ticker import FormatStrFormatter, MaxNLocator


TEST_DIR = Path(__file__).resolve().parents[1]
DEFAULT_HIGHLIGHTS = (
    ("lut_uniform_l8", "o", 75, "#4681B5"),
    ("lut_uniform_l16", "s", 120, "#915015"),
    ("lut_selected", "D", 120, "#087A62"),
)
METRICS = (
    ("person_recall", "Person recall (%)", 100, ".2f"),
    ("person_precision", "Person precision (%)", 100, ".3f"),
    ("person_f1", "Person F1 (%)", 100, ".3f"),
    ("false_positives", "False positives (images)", 1, ".0f"),
)


def read_results(csv_path):
    with csv_path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        required = {"name", "lut_bytes", "lut_samples_per_segment",
                    *(metric for metric, *_ in METRICS)}
        missing = required.difference(reader.fieldnames or ())
        if missing:
            raise ValueError(f"Missing evaluation CSV columns: {', '.join(sorted(missing))}")
        csv_rows = list(reader)

    rows = {row["name"]: row for row in csv_rows}
    if len(rows) != len(csv_rows) or "fp32" not in rows or len(rows) < 2:
        raise ValueError("Expected unique run names, an fp32 reference and at least one LUT run")

    return rows


def read_highlights(specs, rows):
    highlights = {}
    for spec in specs:
        if len(spec) > 4:
            raise ValueError("--highlight accepts RUN [MARKER] [SIZE] [COLOR]")
        name, marker, size, color = (*spec, *("D", 120, "#087A62")[len(spec) - 1:])
        if name == "fp32" or name not in rows or name in highlights:
            raise ValueError(f"--highlight requires a unique LUT run name from the CSV: {name}")
        MarkerStyle(marker)
        size = float(size)
        if not isfinite(size) or size <= 0 or not is_color_like(color):
            raise ValueError(f"{name}: marker size must be positive and color must be a Matplotlib color")
        highlights[name] = marker, size, color
    return highlights


def plot_metric(rows, highlights, metric, ylabel, scale, precision, output_dir, pdf):
    values = {name: float(row[metric]) * scale for name, row in rows.items()}
    memory = {name: int(row["lut_bytes"]) / 1000 for name, row in rows.items() if name != "fp32"}
    padding = max(max(values.values()) - min(values.values()), 0.001) * 0.55
    figure, axis = plt.subplots(figsize=(8.5, 4.9), layout="constrained")
    axis.set_title(f"{ylabel.split(' (')[0]} vs. LUT memory", loc="left", fontsize=13, pad=12)
    baseline = axis.axhline(values["fp32"], linestyle="--", color="#637485", label="FP32 quality reference",
                            linewidth=1.2, zorder=1)

    normal = [name for name in memory if name not in highlights]
    markers = []
    if normal:
        markers.append(axis.scatter([memory[name] for name in normal], [values[name] for name in normal],
                                    label="Other LUT configurations", marker="o", s=32,
                                    color="#4681B5", alpha=0.75, zorder=2))
    highlighted_markers = {}
    for name in sorted(highlights, key=lambda name: -highlights[name][1]):
        marker, size, color = highlights[name]
        allocation = ", ".join(rows[name]["lut_samples_per_segment"].split())
        highlighted_markers[name] = axis.scatter(
            memory[name], values[name], label=f"L = [{allocation}]", marker=marker, s=size,
            color=color, linewidths=1.2, zorder=3,
        )
    markers.extend(highlighted_markers[name] for name in highlights)

    axis.set(xlabel="Persistent LUT memory (kB)", ylabel=ylabel,
             ylim=(min(values.values()) - padding, max(values.values()) + padding))
    axis.margins(x=0.10)
    if metric == "false_positives" and min(values.values()) == max(values.values()):
        axis.set_yticks([values["fp32"]])
    else:
        axis.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=scale == 1))
    axis.yaxis.set_major_formatter(FormatStrFormatter(f"%{precision}"))
    axis.grid(color="#e4eaf0", linewidth=0.8)
    axis.set_axisbelow(True)
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(handles=[*markers, baseline], loc="upper center", bbox_to_anchor=(0.5, -0.17),
                ncol=2, frameon=False, fontsize=8, markerscale=0.75, handletextpad=0.5)
    stem = output_dir / f"{metric}-vs-memory"
    figure.savefig(stem.with_suffix(".png"), dpi=300)
    if pdf:
        figure.savefig(stem.with_suffix(".pdf"))
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=TEST_DIR / "results/test-results.csv",
                        help="Evaluation CSV. Defaults to the saved independent test CSV.")
    parser.add_argument("--output-dir", type=Path, help="Figure directory. Defaults to figures/ beside the results directory.")
    parser.add_argument("--highlight", action="append", nargs="+", metavar="VALUE",
                        help="RUN [MARKER] [SIZE] [COLOR]. Repeat to mark multiple runs. "
                             "Use Matplotlib markers and colors. Size is in points squared.")
    parser.add_argument("--pdf", action="store_true", help="Also write vector PDF figures.")
    args = parser.parse_args()
    output_dir = args.output_dir or args.csv.parent.parent / "figures"
    try:
        rows = read_results(args.csv)
        specs = args.highlight or [spec for spec in DEFAULT_HIGHLIGHTS if spec[0] in rows]
        highlights = read_highlights(specs, rows)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))

    output_dir.mkdir(parents=True, exist_ok=True)
    for metric, ylabel, scale, precision in METRICS:
        plot_metric(rows, highlights, metric, ylabel, scale, precision, output_dir, args.pdf)


if __name__ == "__main__":
    main()

