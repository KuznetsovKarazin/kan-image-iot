"""Independent loop over all 64,000 paired cases in the 16 matched PTQ runs."""

import argparse
import csv
from pathlib import Path

import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "folder", nargs="?", type=Path, default=Path(__file__).resolve().parent / "results"
)
src = parser.parse_args().folder
records = list(csv.DictReader((src / "calibration_summary.csv").open()))
gated = list(csv.DictReader((src / "selective.csv").open()))
count = 0
for row in records:
    model = row["model"]
    fmt = row["precision"]
    subset = row["calibration"]
    (gate,) = [
        r
        for r in gated
        if [r[k] for k in ("model", "precision", "calibration")] == [model, fmt, subset]
    ]
    w = float(gate["width"])
    z = np.load(src / f"{model}_{fmt}_{subset}.npz")
    got = dict.fromkeys(("correct", "D", "FP", "FN"), 0)
    tg = dict.fromkeys(
        (
            "correct_x",
            "D_before",
            "D_after",
            "FP",
            "FN",
            "second_x",
            "second_Rx",
            "changed_to_correct",
            "changed_to_wrong",
        ),
        0,
    )
    for y, (a, b) in zip(z["y"].tolist(), z["scores"].tolist()):
        x, r = a >= 0.5, b >= 0.5
        g, h = abs(a - 0.5) <= w, abs(b - 0.5) <= w
        full = (a + b) / 2 >= 0.5
        x1, z1 = (full if g else x), (full if h else r)
        got["correct"] += x == y
        got["D"] += x != r
        got["FP"] += x > y
        got["FN"] += x < y
        tg["correct_x"] += x1 == y
        tg["D_before"] += x != r
        tg["D_after"] += x1 != z1
        tg["FP"] += x1 > y
        tg["FN"] += x1 < y
        tg["second_x"] += g
        tg["second_Rx"] += h
        tg["changed_to_correct"] += x != r and x1 == z1 == y
        tg["changed_to_wrong"] += x != r and x1 == z1 != y
        count += 1
    for x, y in [(got, row), (tg, gate)]:
        if not all(t == int(y[k]) for k, t in x.items()):
            raise ValueError((x, y))
if count != 64000:
    raise ValueError("incomplete paired scores")
print("PASS", count, "paired cases in 16 calibration/precision runs")
