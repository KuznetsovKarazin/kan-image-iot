"""Lossless compact publication of independently generated paired probabilities.

Each NPZ contains all scores, ID order, binary labels and HWC lexicographic flag
for a single model/format. Loading never enables pickle.
"""

import argparse
import csv
from pathlib import Path

import numpy as np
from analyze import MODELS, record


def names():
    for m in MODELS:
        for f in ("fp32", "int8"):
            yield "generated", m + "_" + f, "_"
    for m in ["H3_KAN", "H3_KAN_s43", "H3_KAN_s44", "H3_MLP"]:
        yield "generated", m + "_mixed", "_"
    for s in (42, 43, 44):
        for h in ("MLP", "KAN"):
            for a in (0, 1):
                yield "probes", f"probe_{h}_s{s}_aug{a}", "."


def pack(work, cache):
    cache.mkdir(parents=True, exist_ok=True)
    for folder, name, sep in names():
        result = {}
        for split, n in [("val", 4830), ("test", 4000)]:
            file = work / folder / (name + sep + split + ".csv")
            ids, y, c, p, q = record(file, n)
            result[split + "_id"] = ids.astype("<i4")
            result[split + "_bits"] = (y * 2 + c).astype("u1")
            result[split + "_scores"] = np.column_stack([p, q]).astype("<f8")
        np.savez_compressed(cache / (name + ".npz"), **result)
    (cache / "training.json").write_bytes((work / "probes/training.json").read_bytes())


def unpack(cache, work):
    for folder, name, sep in names():
        dest = work / folder
        dest.mkdir(exist_ok=True, parents=True)
        with np.load(cache / (name + ".npz"), allow_pickle=False) as data:
            for split in ["val", "test"]:
                target = dest / (name + sep + split + ".csv")
                ids, bits, pq = (
                    data[split + "_" + field] for field in ("id", "bits", "scores")
                )
                with target.open("w", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow(
                        ["image_id", "label", "p", "p_reflected", "x_is_lex_min"]
                    )
                    for i, b, (p, q) in zip(ids, bits, pq, strict=True):
                        writer.writerow([i, b // 2, p, q, b % 2])
    (work / "probes/training.json").write_bytes((cache / "training.json").read_bytes())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=["pack", "unpack"])
    ap.add_argument("source", type=Path)
    ap.add_argument("destination", type=Path)
    a = ap.parse_args()
    (pack if a.action == "pack" else unpack)(a.source, a.destination)
