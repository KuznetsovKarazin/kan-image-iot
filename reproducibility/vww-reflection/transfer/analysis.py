"""Recount Wake Vision policies without downloading images or running a network."""

import argparse
import csv
import gzip
import hashlib
import io
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from retrospective import recount as rev

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path.insert(0, str(BASE / "followup/paired"))
from report import intervals, stats

PRIMARY = "H3_MLP"
FROZEN = "049d6b93a6f0b5f9cc63274bfed522bced9d7bd912993219ca4a9fb41e6124ea"


def metadata():
    tables = []
    for stem in ("manifest", "exclusions", "depictions"):
        raw = gzip.decompress((HERE / "external" / f"{stem}.csv.gz").read_bytes())
        if stem == "manifest":
            rev.require(hashlib.sha256(raw).hexdigest() == FROZEN, "manifest")
        tables.append(list(csv.DictReader(io.StringIO(raw.decode("ascii")))))
    rows, flags, dep = tables
    ids = np.array([r["id"] for r in rows])
    rev.require(sorted(set(ids)) == list(ids) and len(ids) == 6971, "duplicate/order")
    for tab in (flags, dep):
        rev.require([r["id"] for r in tab] == list(ids), "order")
    y = np.array([int(r["label"]) for r in rows])
    rev.require(
        np.array_equal(y, [int(r["label"]) for r in dep]) and y.sum() == 3460, "labels"
    )
    kept = np.array([not int(r["exclude"]) for r in flags])
    rev.require(kept.sum() == 6927, "screen")
    shard = np.array([int(r["shard"]) for r in rows])
    cat = np.array(
        [int(r["person_depiction"]) + 2 * int(r["other_depiction"]) for r in dep]
    )
    rev.require(not np.any(y[cat != 0]) and cat.max() == 2, "depictions")
    return ids, y, kept, shard, cat


def load(scores, name, fmt):
    with np.load(scores / f"{name}_{fmt}.npz", allow_pickle=False) as rec:
        rev.require(rec["manifest"].item() == FROZEN, "score alignment")
        x = rec["scores"]
        rev.require(x.shape == (6971, 2) and ((x >= 0) & (x <= 1)).all(), name)
    return x


def models_for(scores, info, part, mask, formats):
    models = {}
    for name in rev.MODELS:
        for fmt in formats if name.startswith("H3") else ("fp32",):
            x = load(scores, name, fmt)[mask]
            with np.load(
                BASE / "data" / f"{name}_{fmt}.npz", allow_pickle=False
            ) as ref:
                rev.require(
                    np.array_equal(ref["val_id"], info["val"][0]), "validation order"
                )
                rev.require(
                    np.array_equal(ref["val_bits"] // 2, info["val"][1]), "validation y"
                )
                v = ref["val_scores"]
            ts = rev.fit_thresholds(v[:, 0], info["val"][1])[0]
            models[name, fmt] = ({"val": v, part: x}, ts)
    return models


def policies(out, part, model, x, y, t, w, e, rule):
    p, q = x.T
    z = np.zeros(len(y), bool)
    gates = [
        ("single", z, z),
        ("margin10", abs(p - t) <= w, abs(q - t) <= w),
        ("entropy10", abs(p - 0.5) <= e, abs(q - 0.5) <= e),
        ("exact", (p / 2 < t) & ((p + 1) / 2 >= t), (q / 2 < t) & ((q + 1) / 2 >= t)),
        ("full", ~z, ~z),
    ]
    for method, g, h in gates:
        row, _ = stats(
            p, q, y, t, method, g, h, None, dict(sample=part, model=model, rule=rule)
        )
        row["pooled_pct"] = 50 * (row["correct_x"] + row["correct_R"]) / len(y)
        row["width"] = w if method == "margin10" else e if method == "entropy10" else ""
        row["calls_original_pct"] = 100 * row["qx"] / len(y)
        out["policies"].append(row)
    if model == PRIMARY and rule == "val_F1":
        rev.require(
            (t, w) == (0.45884487499287313, 0.12818091694697703), "primary drift"
        )
        if len(set(y)) == 2:
            for r in intervals(p, q, y, t, w):
                out["primary_intervals"].append(dict(sample=part, **r))


def whole(out, part, info, models):
    y = info[part][1]
    rev.gates(out, part, info, models)
    rev.threshold_sensitivity(out, part, info, models)
    for name in rev.MODELS:
        scores, ts = models[name, "fp32"]
        v = scores["val"][:, 0]
        e = np.quantile(abs(v - 0.5), 0.1, method="lower")
        for rule in ("val_F1", "fixed", "val_FPR05"):
            t = ts[rule]
            w = np.quantile(abs(v - t), 0.1, method="lower")
            policies(out, part, name, scores[part], y, t, w, e, rule)
    for rule in ("val_F1", "fixed", "val_FPR05"):
        for method in ("single", "margin10", "entropy10", "full"):
            group = [
                r
                for r in out["policies"]
                if r["rule"] == rule and r["sample"] == part and r["method"] == method
            ]
            rev.require(len(group) == 6, "model coverage")
            counts = {
                k: sum(r[k] for r in group)
                for k in (
                    "n",
                    "D",
                    "correct_x",
                    "correct_R",
                    "FP_x",
                    "FN_x",
                    "FP_R",
                    "FN_R",
                    "qx",
                    "qr",
                )
            }
            out["aggregate"].append(
                dict(
                    sample=part,
                    rule=rule,
                    method=method,
                    **counts,
                    original_pct=100 * counts["correct_x"] / counts["n"],
                    pooled_pct=50
                    * (counts["correct_x"] + counts["correct_R"])
                    / counts["n"],
                    repeat_pct=50 * (counts["qx"] + counts["qr"]) / counts["n"],
                )
            )


def primary(out, scores, jpeg):
    ids, y, kept, shard, cat = metadata()
    x = load(scores, PRIMARY, "fp32")
    with np.load(BASE / "data/H3_MLP_fp32.npz", allow_pickle=False) as src:
        v = src["val_scores"][:, 0]
    t = 0.45884487499287313
    w = 0.12818091694697703
    e = np.quantile(abs(v - 0.5), 0.1, method="lower")
    subsets = {"all": y >= 0, "screen": kept, "flagged": ~kept}
    subsets.update({f"shard_{s}": shard == s for s in np.unique(shard)})
    subsets.update(
        {
            "person_depiction": cat == 1,
            "other_depiction": cat == 2,
            "other_negatives": (cat == 0) & (y == 0),
            "positives": y == 1,
        }
    )
    tmp = defaultdict(list)
    for label, mask in subsets.items():
        policies(tmp, label, PRIMARY, x[mask], y[mask], t, w, e, "val_F1")
    if jpeg:
        policies(
            tmp, "jpeg", PRIMARY, load(scores, PRIMARY, "jpeg"), y, t, w, e, "val_F1"
        )
    out["sensitivity"] = tmp["policies"]
    out["sensitivity_intervals"] = tmp["primary_intervals"]
    # Pair-level decisions including direction order for a standard-library cross-check.
    for ident, (p, q), target, keep in zip(ids, x, y, kept, strict=True):
        a, b = p >= t, q >= t
        g, h = abs(p - t) <= w, abs(q - t) <= w
        m = p + q >= 2 * t
        out["primary_images"].append(
            dict(
                id=ident,
                label=target,
                kept=int(keep),
                p=repr(float(p)),
                q=repr(float(q)),
                x=int(a),
                r=int(b),
                ask_x=int(g),
                ask_r=int(h),
                select_x=int(m if g else a),
                select_r=int(m if h else b),
                full=int(m),
            )
        )


def run(a):
    out = defaultdict(list)
    primary(out, a.scores, not a.partial)
    if not a.partial:
        ids, y, kept, _, _ = metadata()
        for part, mask in [("external", y >= 0), ("screened", kept)]:
            info = {"val": rev.read_ids()["val"], part: (ids[mask], y[mask])}
            formats = ["fp32"] if a.no_ptq else ["fp32", "int8", "mixed"]
            models = models_for(a.scores, info, part, mask, formats)
            whole(out, part, info, models)
            if part == "external":
                rev.equal_budget(out, info, models, part)
            if not a.no_ptq:
                rev.precision_comparisons(out, part, info, models)
    rev.require(
        not (
            (a.partial or a.no_ptq) and a.dest.resolve() == (HERE / "results").resolve()
        ),
        "use a separate exploratory destination",
    )
    rev.write_tables(out, check=a.check, dest=a.dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scores", type=Path, default=HERE / "scores")
    p.add_argument("--dest", type=Path, default=HERE / "results")
    p.add_argument("--check", action="store_true")
    p.add_argument(
        "--partial",
        action="store_true",
        help="Only primary scores, no JPEG sensitivity",
    )
    p.add_argument("--no-ptq", action="store_true", help="Skip quantized scores")
    run(p.parse_args())
