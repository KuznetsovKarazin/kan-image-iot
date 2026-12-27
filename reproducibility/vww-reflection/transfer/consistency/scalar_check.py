"""Independent scalar checks of all trained-control decision counts and settings."""

import argparse
import csv
import gzip
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def validation(rows, labels):
    pairs = sorted(zip(rows, labels, strict=True), reverse=True)
    total = sum(labels)
    t = None
    numerator = 0
    denominator = 1
    pos = 0
    for i, (p, y) in enumerate(pairs, 1):
        pos += y
        if i < len(pairs) and pairs[i][0] == p:
            continue
        if pos * denominator > numerator * (total + i):
            t = p
            numerator, denominator = pos, total + i
    return t


def counts(values, y, t, w, method):
    hit = flipped = fp = fn = disagreements = queries = 0
    for (p, q), target in zip(values, y, strict=True):
        combined = (p + q) * 0.5 >= t
        x = p >= t
        z = q >= t
        if method == "full" or (method == "margin10" and abs(p - t) <= w):
            x = combined
            queries += 1
        if method == "full" or (method == "margin10" and abs(q - t) <= w):
            z = combined
            queries += 1
        hit += x == target
        flipped += z == target
        fp += x and not target
        fn += not x and target
        disagreements += x != z
    return len(y), hit, flipped, fp, fn, disagreements, queries


def read(d, s, m, n):
    chunks = []
    for j in range(0, n, 4500):
        with np.load(d / f"{s}_{m}_{j:05d}.npz", allow_pickle=False) as rec:
            chunks.append(rec["prob"])
    return np.concatenate(chunks)


def run(scores, results):
    with (results / "metrics.csv").open() as f:
        rows = list(csv.DictReader(f))
    columns = ("n", "correct", "correct_R", "FP", "FN", "D", "Q")
    sets = {}
    for s in ("train", "val", "confirm", "test", "external"):
        with np.load(scores / f"{s}_ids.npz", allow_pickle=False) as rec:
            sets[s] = rec["y"].tolist()
    with gzip.open(HERE.parent / "external/exclusions.csv.gz", "rt") as f:
        keep = [x["exclude"] == "0" for x in csv.DictReader(f)]
    subsets = {s: None for s in sets}
    subsets["screened"] = keep
    checked = set()
    for model in (
        "finetune",
        "H1_KAN",
        "H1_MLP",
        "H3_KAN",
        "H3_KAN_s43",
        "H3_KAN_s44",
        "H3_MLP",
    ):
        trial = (0.0, 0.1) if model == "finetune" else (0.0, 0.01, 0.1, 1.0)
        dev = read(scores, "val", model, len(sets["val"]))
        options = {}
        for j, lam in enumerate(trial):
            initial = dev[:, 0, j].tolist()
            for rule, t in [
                ("fixed", 0.5),
                ("val_F1", validation(initial, sets["val"])),
            ]:
                w = sorted(abs(p - t) for p in initial)[(len(initial) - 1) // 10]
                options[rule, lam] = (t, w)
        for sample, mask in subsets.items():
            src = "external" if mask is not None else sample
            y = sets[src]
            pred = read(scores, src, model, len(y))
            if mask is not None:
                pred = pred[mask]
                y = [v for v, ok in zip(y, mask, strict=True) if ok]
            for r in rows:
                if r["sample"] != sample or r["model"] != model:
                    continue
                method, rule, lam = r["policy"], r["rule"], float(r["penalty"])
                cand = (sample, model, method, rule, lam)
                if cand in checked or method not in ("single", "margin10", "full"):
                    raise ValueError(cand)
                t, w = options[rule, lam]
                if (float(r["threshold"]), float(r["half_width"])) != (t, w):
                    raise ValueError((cand, "threshold or width"))
                measured = counts(
                    pred[:, :, trial.index(lam)].tolist(), y, t, w, method
                )
                if measured != tuple(int(r[c]) for c in columns):
                    raise ValueError((cand, "policy counts"))
                checked.add(cand)
    if len(checked) != len(rows) or len(checked) != 6 * 26 * 2 * 3:
        raise ValueError("Missing or repeated results")
    print("PASS. Scalar recount of", len(checked), "training control rows.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scores", type=Path, default=HERE / "scores")
    p.add_argument("--results", type=Path, default=HERE / "results")
    a = p.parse_args()
    run(a.scores, a.results)
