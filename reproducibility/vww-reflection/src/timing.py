"""Exploratory one-thread batch-one CPU benchmark. Input is a normalized tensor."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from analyze import dump, record, thresholds, width
from infer import norm, quantize, read
from network import load
from timing_summary import summarize


def run(name, fmt, work, cal, pix, y, ids):
    body, head = load(name, work / "weights")
    if fmt == "int8":
        body = quantize(body, cal)
    _, vy, _, v, _ = record(work / "generated" / (name + "_fp32_val.csv"), 4830)
    t = thresholds(v, vy)["val_F1"]
    w = width(v, t, "margin", 10)
    p = record(work / "generated" / (name + "_" + fmt + "_test.csv"), 4000)[3:]
    methods = ["single", "selective", "full", "exact"]
    raw = []

    @torch.inference_mode()
    def loops():
        def score(x):
            return torch.softmax(head(body(x)).double(), dim=1)[0, 1].item()

        def classify(x, method):
            a = score(x)
            g = (
                method == "full"
                or (method == "selective" and abs(a - t) <= w)
                or (method == "exact" and (a / 2 >= t) != ((a + 1) / 2 >= t))
            )
            return ((a + score(x.flip(3))) / 2 if g else a) >= t, g

        rng = np.random.default_rng(20261227)
        subset = np.concatenate(
            [rng.choice(np.flatnonzero(y == k), 128, replace=False) for k in (0, 1)]
        )
        inputs = {i: norm(pix[i : i + 1]) for i in subset}
        for j in range(32):
            classify(inputs[subset[j]], "full")
        for rep in range(3):
            for i in rng.permutation(subset):
                x = inputs[i]
                for ix in rng.permutation(4):
                    m = methods[ix]
                    start = time.perf_counter_ns()
                    decision, g = classify(x, m)
                    ns = time.perf_counter_ns() - start
                    a, b = p[0][i], p[1][i]
                    ref_repeat = (
                        m == "full"
                        or (m == "selective" and abs(a - t) <= w)
                        or (m == "exact" and (a / 2 >= t) != ((a + 1) / 2 >= t))
                    )
                    ref = ((a + b) / 2 if ref_repeat else a) >= t
                    raw.append(
                        dict(
                            model=name,
                            precision=fmt,
                            method=m,
                            repetition=rep,
                            image_id=ids[i],
                            time_ns=ns,
                            repeat=int(g),
                            correct=int(decision == y[i]),
                            different_from_batch64=int(ref != decision),
                            gate_difference=int(ref_repeat != g),
                        )
                    )

    loops()
    return raw


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("work", type=Path)
    ap.add_argument("manifests", type=Path)
    args = ap.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(42)
    w = args.work
    cal = read("cal", w, args.manifests)[1]
    rows, x, _ = read("test", w, args.manifests)
    y = np.array([int(r["label"]) for r in rows])
    ids = np.array([int(r["coco_id"]) for r in rows])
    raw = []
    for name in ["H3_KAN", "H3_MLP"]:
        for fmt in ["fp32", "int8"]:
            raw += run(name, fmt, w, cal, x, y, ids)
            print(name, fmt, len(raw), flush=True)
    dump(w / "timing_raw.csv", raw)
    dump(w / "timing_summary.csv", summarize(raw))
