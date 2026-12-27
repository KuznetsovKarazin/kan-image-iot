"""Validation-selected mixed precision follow-up. Same block exclusion for all H3 variants."""

import argparse
import csv
from pathlib import Path

import torch
from diagnose import variant
from infer import evaluate, read
from mixed_summary import MODELS, summarize
from network import load


def run(work, manifests, stage):
    cal = read("cal", work, manifests)[1]
    sets = {part: read(part, work, manifests) for part in ("test", "val")}
    for name in MODELS:
        body, head = load(name, work / "weights")
        quant, n = variant(body, cal, stage)
        for part, (rows, x, flags) in sets.items():
            scores = evaluate(quant, head, x)
            filename = work / "generated" / f"{name}_mixed_{part}.csv"
            with filename.open("w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(
                    ["image_id", "label", "p", "p_reflected", "x_is_lex_min"]
                )
                for r, (a, b), c in zip(rows, scores, flags):
                    writer.writerow([r["coco_id"], r["label"], a, b, c])
            print(name, part, stage, n, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("work", type=Path)
    ap.add_argument("manifests", type=Path)
    a = ap.parse_args()
    torch.manual_seed(42)
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    with (a.work / "ptq_screen.csv").open() as f:
        rows = list(csv.DictReader(f))
    best = min(rows, key=lambda r: float(r["mae"]))["excluded"]
    if best != "stages.2":
        raise ValueError(
            "Screen differs from published pilot. Inspect before substituting a stage."
        )
    run(a.work, a.manifests, best)
    summarize(a.work, a.work)
