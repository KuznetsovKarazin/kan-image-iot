"""Exploratory one-thread single-request Wake Vision benchmark and offline recount."""

import argparse
import csv
import gzip
import hashlib
import io
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
T = 0.45884487499287313
W = 0.12818091694697703
METHODS = ("single", "margin", "full", "exact")


def require(ok, where):
    if not ok:
        raise ValueError(where)


def load_arrays():
    raw = gzip.decompress((HERE / "external/manifest.csv.gz").read_bytes())
    rows = list(csv.DictReader(io.StringIO(raw.decode())))
    with np.load(HERE / "scores/H3_MLP_fp32.npz", allow_pickle=False) as rec:
        require(rec["manifest"].item() == hashlib.sha256(raw).hexdigest(), "IDs")
        scores = rec["scores"]
    return rows, scores


def selected(n):
    rng = np.random.default_rng(20261227)
    subset = rng.choice(n, 1024, replace=False)
    return rng, subset


def schedule(n):
    rng, subset = selected(n)
    for rep in range(3):
        for i in rng.permutation(subset):
            for m in rng.permutation(len(METHODS)):
                yield rep, i, METHODS[m]


def repeat(p, method):
    return (
        method == "full"
        or (method == "margin" and abs(p - T) <= W)
        or (method == "exact" and p / 2 < T <= (1 + p) / 2)
    )


def bench(work, images, dest):
    import torch

    sys.path.insert(0, str(HERE.parent / "src"))
    from infer import norm
    from network import load

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    model = torch.nn.Sequential(*load("H3_MLP", work / "weights")).eval()

    def classify(x, method):
        p = model(x).double().softmax(1)[0, 1].item()
        gate = repeat(p, method)
        if gate:
            p = (p + model(x.flip(3)).double().softmax(1)[0, 1].item()) / 2
        return p >= T, gate

    rows, _ = load_arrays()
    pixels = np.load(images, mmap_mode="r", allow_pickle=False)
    _, subset = selected(len(rows))
    inputs = {}
    for i in subset:
        require(
            hashlib.sha256(pixels[i].tobytes()).hexdigest() == rows[i]["rgb_sha256"],
            "pixel digest",
        )
        inputs[i] = norm(pixels[i : i + 1].transpose(0, 3, 1, 2).copy())
    raw = io.StringIO()
    writer = csv.writer(raw, lineterminator="\n")
    writer.writerow(["rep", "id", "method", "ns", "decision", "repeat"])
    with torch.inference_mode():
        for i in subset[:32]:
            classify(inputs[i], "full")
        for rep, i, m in schedule(len(rows)):
            x = inputs[i]
            start = time.perf_counter_ns()
            b, g = classify(x, m)
            ns = time.perf_counter_ns() - start
            writer.writerow([rep, rows[i]["id"], m, ns, int(b), int(g)])
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("xb") as f:
        f.write(gzip.compress(raw.getvalue().encode("ascii"), mtime=0))


def recount(src):
    rows, scores = load_arrays()
    groups = {m: [] for m in METHODS}
    with gzip.open(src, "rt") as f:
        for record, (rep, i, m) in zip(
            csv.DictReader(f), schedule(len(rows)), strict=True
        ):
            require(
                (int(record["rep"]), record["id"], record["method"])
                == (rep, rows[i]["id"], m),
                "trace order",
            )
            p, q = scores[i]
            ref = repeat(p, m)
            label = ((p + q) / 2 if ref else p) >= T
            ms = int(record["ns"]) / 1e6
            g = int(record["repeat"])
            b = int(record["decision"])
            require(ms > 0 and b in (0, 1) and g in (0, 1), "record")
            groups[m].append((ms, g, int(g != ref), int(b != label)))
    out = io.StringIO()
    w = csv.writer(out, lineterminator="\n")
    w.writerow(
        [
            "method",
            "requests",
            "extra_calls",
            "mean_ms",
            "p50_ms",
            "p95_ms",
            "p99_ms",
            "gate_mismatch",
            "label_mismatch",
        ]
    )
    for m in METHODS:
        t, g, a, b = np.array(groups[m]).T
        w.writerow(
            [
                m,
                len(t),
                int(g.sum()),
                *[round(o, 6) for o in (t.mean(), *np.quantile(t, [0.5, 0.95, 0.99]))],
                int(a.sum()),
                int(b.sum()),
            ]
        )
    return out.getvalue()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", nargs=2, type=Path, metavar=("WORK", "IMAGES_NPY"))
    p.add_argument("--dest", type=Path, default=HERE / "timing")
    a = p.parse_args()
    raw = a.dest / "requests.csv.gz"
    summary = a.dest / "summary.csv"
    if a.run:
        bench(*a.run, raw)
        with summary.open("x") as out:
            out.write(recount(raw))
    result = recount(raw)
    require(summary.read_text() == result, "latency table")
    print(result)
