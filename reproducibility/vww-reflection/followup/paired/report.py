"""Recount all follow-up comparisons offline, keeping the image as sampling unit."""

import csv
import math
import sys
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE.parent / "src"))
from analyze import dump, thresholds, width


def require(cond, why):
    if not cond:
        raise AssertionError(why)


def ci(z, y):
    # z is a vector of integer scores per image, shared by both orientations.
    rng = np.random.default_rng(20261227)
    draws = np.zeros(20000)
    for k in range(2):
        u, n = np.unique(z[y == k], return_counts=True)
        draws += rng.multinomial(int(n.sum()), n / n.sum(), size=len(draws)) @ u
    return np.quantile(draws / len(y), [0.025, 0.975])


def wilson(p, n):
    z = 1.959963984540054
    d = 1 + z * z / n
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    c = p + z * z / (2 * n)
    return ((c - h) / d, (c + h) / d)


def labels(t, p, q, g, h):
    m = p + q >= 2 * t
    return np.where(g, m, p >= t), np.where(h, m, q >= t)


def stats(p, q, y, t, method, g, h, first, details):
    x, z = labels(t, p, q, g, h)
    canonical = method in ("min", "max")
    if canonical:
        x = z = np.where(first == (method == "min"), p, q) >= t
    count = np.count_nonzero
    m = p + q >= 2 * t
    a, b = p >= t, q >= t
    resolved = (a != b) & (x == z)
    c, e = count(resolved & (x == y)), count(resolved & (x != y))
    d = count(x != z)
    diff = count(x != m) + count(z != m)
    before = count(a != b)
    if not canonical:
        require(d == diff and before == d + c + e, "pair identity")
        require(
            count(x == y) + count(z == y) - count(a == y) - count(b == y) == c - e,
            "accuracy identity",
        )
    if method == "exact":
        require(not diff, "exact")
    result = dict(
        **details,
        method=method,
        n=len(y),
        threshold=t,
        D_before=before,
        D=d,
        correct_x=count(x == y),
        correct_R=count(z == y),
        lost=count((x == y) & (z != y)),
        gained=count((x != y) & (z == y)),
        FP_x=count(x & (y == 0)),
        FN_x=count(~x & (y == 1)),
        FP_R=count(z & (y == 0)),
        FN_R=count(~z & (y == 1)),
        qx=count(g),
        qr=count(h),
        repeats_pct=50 * (count(g) + count(h)) / len(y),
        corrected_x=count((a != y) & (x == y)),
        new_errors_x=count((a == y) & (x != y)),
        resolved_right=c,
        resolved_wrong=e,
        full_gap_directions=diff,
        full_gap_pct=50 * diff / len(y),
        accuracy_pct=100 * count(x == y) / len(y),
    )
    return result, (x, z)


def intervals(p, q, y, t, w):
    g, h = abs(p - t) <= w, abs(q - t) <= w
    x, z = labels(t, p, q, g, h)
    a, b = p >= t, q >= t
    m = (p + q) >= 2 * t
    n = len(y)
    rows = []
    for name, v, den in [
        ("gap_vs_full", (x != z).astype(int), 2),
        ("repeat", g.astype(int) + h, 2),
        ("D_before", (a != b).astype(int), 1),
        ("D_after", (x != z).astype(int), 1),
        ("lost", ((a == y) & (b != y)).astype(int), 1),
        ("gained", ((a != y) & (b == y)).astype(int), 1),
        ("corrected_x", ((a != y) & (x == y)).astype(int), 1),
        ("new_errors_x", ((a == y) & (x != y)).astype(int), 1),
        ("resolved_right", ((a != b) & (x == z) & (x == y)).astype(int), 1),
        ("resolved_wrong", ((a != b) & (x == z) & (x != y)).astype(int), 1),
        ("delta_accuracy", (x == y).astype(int) - (a == y), 1),
        ("delta_accuracy_vs_full", (x == y).astype(int) - (m == y), 1),
        ("delta_FP_per_image", (x & (y == 0)).astype(int) - (a & (y == 0)), 1),
        ("delta_FN_per_image", ((~x) & (y == 1)).astype(int) - ((~a) & (y == 1)), 1),
    ]:
        lo, hi = 100 * ci(v, y) / den
        row = dict(
            measure=name,
            estimate_pct=100 * v.mean() / den,
            low_pct=lo,
            high_pct=hi,
            wilson_low_pct="",
            wilson_high_pct="",
            p_exact="",
        )
        if name == "gap_vs_full":
            l, r = wilson(v.mean(), n)
            row.update(wilson_low_pct=50 * l, wilson_high_pct=50 * r)
        if name.startswith("delta"):
            discord = np.count_nonzero(v)
            row["p_exact"] = (
                binomtest(np.count_nonzero(v > 0), discord).pvalue if discord else 1.0
            )
        rows.append(row)
    return rows


def analyze(data, out, partial=False):
    out.mkdir(exist_ok=True, parents=True)
    records = []
    primary = []
    sensitivity = []
    paired = {}
    examples = []
    quotas = []
    info = {}
    for s in ("confirm", "test", "val"):
        f = data / ("ids_" + s + ".npz")
        if not f.exists() and partial:
            continue
        with np.load(f, allow_pickle=False) as d:
            ids, y, first = [d[k] for k in ("id", "y", "first")]
        info[s] = (ids, y, first)
        require(
            len(ids) == len(set(ids)) == {"confirm": 2000, "test": 4000, "val": 4830}[s]
            and y.sum() == len(y) // 2
            and np.isin(y, [0, 1]).all(),
            "sample audit",
        )
    manifest = list(csv.DictReader((BASE / "holdout/holdout.csv").open()))
    alt = list(csv.DictReader((BASE / "holdout/sensitivity.csv").open()))
    for tab in manifest, alt:
        require(
            np.array_equal([int(r["coco_id"]) for r in tab], info["confirm"][0])
            and np.array_equal([int(r["label"]) for r in tab], info["confirm"][1]),
            "manifest",
        )
    for f in sorted(data.glob("*.npz")):
        if f.stem.startswith("ids_"):
            continue
        model, fmt = f.stem.rsplit("_", 1)
        new = model.split("_")[0] in ("MLP", "KAN")
        with np.load(f, allow_pickle=False) as d:
            if new:
                vv = d["val"][:, 0]
                vy = info["val"][1]
                require(np.array_equal(d["val_id"], info["val"][0]), "val alignment")
            else:
                with np.load(
                    BASE.parent / "data" / f"{model}_fp32.npz", allow_pickle=False
                ) as ref:
                    vv = ref["val_scores"][:, 0]
                    vy = ref["val_bits"] // 2
                    require(
                        not set(info["confirm"][0])
                        & (set(ref["test_id"]) | set(ref["val_id"])),
                        "overlap",
                    )
            for split in ("confirm", "test") if new else ("confirm",):
                ids, y, first = info[split]
                p, q = d[split].T
                require(
                    np.array_equal(d[split + "_id"], ids)
                    and np.all((d[split] >= 0) & (d[split] <= 1)),
                    "predictions",
                )
                for rule, t in thresholds(vv, vy).items():
                    main = (
                        split == "confirm"
                        and model == "H3_MLP"
                        and fmt == "fp32"
                        and rule == "val_F1"
                    )
                    details = dict(sample=split, model=model, precision=fmt, rule=rule)
                    w = width(vv, t, "margin", 10)
                    if main:
                        require(
                            t == 0.45884487499287313 and w == 0.12818091694697703,
                            "primary lock",
                        )
                        primary = intervals(p, q, y, t, w)
                        for field in ("label", "bbox_label", "individual_label"):
                            yy = np.array([int(r[field]) for r in alt])
                            for j in ("single", "selective", "full"):
                                a = (
                                    abs(p - t)
                                    <= dict(single=-1, selective=w, full=1)[j]
                                )
                                b = (
                                    abs(q - t)
                                    <= dict(single=-1, selective=w, full=1)[j]
                                )
                                row, _ = stats(
                                    p,
                                    q,
                                    yy,
                                    t,
                                    j,
                                    a,
                                    b,
                                    first,
                                    dict(
                                        label_rule=field,
                                        changed=np.count_nonzero(yy != y),
                                    ),
                                )
                                sensitivity.append(row)
                        gx, gr = abs(p - t) <= w, abs(q - t) <= w
                        xx, zz = labels(t, p, q, gx, gr)
                        for i, coco in enumerate(ids):
                            examples.append(
                                dict(
                                    id=coco,
                                    label=y[i],
                                    p=p[i],
                                    q=q[i],
                                    x=int(p[i] >= t),
                                    r=int(q[i] >= t),
                                    ask_x=int(gx[i]),
                                    ask_r=int(gr[i]),
                                    select_x=int(xx[i]),
                                    select_r=int(zz[i]),
                                    full=int(p[i] + q[i] >= 2 * t),
                                )
                            )
                    e = width(vv, t, "entropy", 10)
                    both = np.ones(len(p), bool)
                    no = ~both
                    for name, g, h in [
                        ("single", no, no),
                        ("margin10", abs(p - t) <= w, abs(q - t) <= w),
                        ("entropy10", abs(p - 0.5) <= e, abs(q - 0.5) <= e),
                        ("full", both, both),
                        (
                            "exact",
                            (p / 2 < t) & ((1 + p) / 2 >= t),
                            (q / 2 < t) & ((1 + q) / 2 >= t),
                        ),
                        ("min", no, no),
                        ("max", no, no),
                    ]:
                        row, (x, z) = stats(p, q, y, t, name, g, h, first, details)
                        row["band"] = {"margin10": w, "entropy10": e}.get(name, "")
                        records.append(row)
                        if new and name in ("single", "margin10", "full"):
                            paired[split, model, rule, name] = np.stack(
                                [x == y, x != z, (x == y) & (z == y)], axis=0
                            ).astype(int)
                    if split == "confirm" and not new and fmt == "fp32":
                        for b in (5, 10, 20):
                            for name, center in [("margin", t), ("entropy", 0.5)]:
                                # Fixed offline quota over all 2N first-view scores paired by image. Secondary tie-breaker ID and side.
                                v = np.r_[p, q]
                                distance = abs(v - center)
                                order = np.lexsort(
                                    (np.arange(len(v)), np.tile(ids, 2), distance)
                                )
                                chosen = np.zeros(len(v), bool)
                                chosen[order[: len(v) * b // 100]] = True
                                row, _ = stats(
                                    p,
                                    q,
                                    y,
                                    t,
                                    name,
                                    chosen[: len(y)],
                                    chosen[len(y) :],
                                    first,
                                    dict(**details, quota_pct=b),
                                )
                                quotas.append(row)
    if primary:
        dump(out / "primary_ci.csv", primary)
        dump(out / "primary_images.csv", examples)
        dump(out / "alternate_labels.csv", sensitivity)
    dump(out / "decisions.csv", records)
    if quotas:
        dump(out / "offline_quota.csv", quotas)
    if not partial:
        require(
            len(records) == (6 + 8 + 12) * 3 * 7
            and len(quotas) == 108
            and len(examples) == 2000,
            "coverage",
        )
        contrasts = []
        for split in ("confirm", "test"):
            y = info[split][1]
            for rule in ("fixed", "val_F1", "val_FPR05"):
                for name in ("single", "margin10", "full"):
                    for k, what in enumerate(["accuracy", "D", "both_right"]):

                        def arm(h):
                            return np.stack(
                                [
                                    paired[split, f"{h}_{i}", rule, name][k]
                                    for i in [42, 43, 44]
                                ]
                            )

                        a, b = arm("KAN"), arm("MLP")
                        delta = a - b
                        seed = 100 * delta.mean(axis=1)
                        lo, hi = 100 * ci(delta.sum(axis=0), y) / 3
                        contrasts.append(
                            dict(
                                sample=split,
                                rule=rule,
                                method=name,
                                endpoint=what,
                                KAN_pct=100 * a.mean(),
                                MLP_pct=100 * b.mean(),
                                KAN_minus_MLP_pp=seed.mean(),
                                s42_pp=seed[0],
                                s43_pp=seed[1],
                                s44_pp=seed[2],
                                lo_pp=lo,
                                hi_pp=hi,
                            )
                        )
        dump(out / "matched_heads.csv", contrasts)
    print(
        len(records),
        "policy rows,",
        len(quotas),
        "matched-count comparisons,",
        len(examples),
        "primary images",
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scores", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--partial", action="store_true")
    a = parser.parse_args()
    analyze(a.scores, a.out, a.partial)
