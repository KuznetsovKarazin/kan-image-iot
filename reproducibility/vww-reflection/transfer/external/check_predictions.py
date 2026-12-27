"""Recount Wake Vision from individual probability pairs, without study imports.

The scalar decisions and validation thresholds are independent of the production
analysis. Percentile intervals use the stated NumPy RNG and resampling convention.
For quota comparisons this check covers the rankings, counts and point contrasts,
not the separate bootstrap that reselects each quota within every draw.
"""

import argparse
import csv
import gzip
import hashlib
import math
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import groupby
from pathlib import Path
from statistics import NormalDist, variance

import numpy as np

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
COCO = STUDY.parent
DIGEST = "049d6b93a6f0b5f9cc63274bfed522bced9d7bd912993219ca4a9fb41e6124ea"
MODELS = ("H1_KAN", "H1_MLP", "H3_KAN", "H3_KAN_s43", "H3_KAN_s44", "H3_MLP")
METHODS = ("single", "margin10", "entropy10", "full", "exact")
PRIMARY = "H3_MLP"
T = 0.45884487499287313
W = 0.12818091694697703
Z = NormalDist().inv_cdf(0.975)


def require(ok, where):
    if not ok:
        raise ValueError(where)


def verify(row, **values):
    for name, value in values.items():
        cell = row[name]
        if isinstance(value, str):
            ok = value == cell
        elif isinstance(value, int):
            ok = str(value) == cell
        else:
            ok = math.isclose(float(cell), value, rel_tol=1e-10, abs_tol=1e-11)
        require(
            ok,
            (row.get("sample"), row.get("model"), row.get("method"), name, value, cell),
        )


def read(path):
    with gzip.open(path, "rt") if path.suffix == ".gz" else path.open() as f:
        return list(csv.DictReader(f))


def metadata():
    p = HERE / "manifest.csv.gz"
    require(
        hashlib.sha256(gzip.decompress(p.read_bytes())).hexdigest() == DIGEST,
        "unstable manifest",
    )
    rows = read(p)
    ids = [r["id"] for r in rows]
    y = [int(r["label"]) for r in rows]
    require(
        len(rows) == 6971 and ids == sorted(set(ids)) and sum(y) == 3460, "identifiers"
    )
    masks = defaultdict(list)
    for i, (r, s, d) in enumerate(
        zip(
            rows,
            read(HERE / "exclusions.csv.gz"),
            read(HERE / "depictions.csv.gz"),
            strict=True,
        )
    ):
        require(
            r["id"] == s["id"] == d["id"] and r["label"] == d["label"], "row linkage"
        )
        mask = any(int(s[k]) for k in ("prior_flickr", "near_hash", "within_hash"))
        require(mask == int(s["exclude"]), ids[i])
        cat = (
            "positives"
            if y[i]
            else (
                "person_depiction"
                if int(d["person_depiction"])
                else "other_depiction"
                if int(d["other_depiction"])
                else "other_negatives"
            )
        )
        for part in (
            "all",
            "flagged" if mask else "screen",
            "shard_" + r["shard"],
            cat,
        ):
            masks[part].append(i)
    require(len(masks["screen"]) == 6927, "filtered size")
    return ids, y, masks


def predictions(scores, model, fmt="fp32"):
    with np.load(scores / f"{model}_{fmt}.npz", allow_pickle=False) as f:
        require(str(f["manifest"].item()) == DIGEST, "score manifest")
        data = f["scores"]
        require(
            data.shape == (6971, 2) and np.all((0 <= data) & (data <= 1)), (model, fmt)
        )
        return data.tolist()


@lru_cache(maxsize=None)
def validation(model, fmt="fp32"):
    with np.load(COCO / "data" / f"{model}_{fmt}.npz", allow_pickle=False) as f:
        y = (f["val_bits"] >> 1).tolist()
        s = f["val_scores"][:, 0].tolist()
        require(len(y) == len(s) == 4830 and sum(y) == 2415, (model, fmt, "validation"))
    # Compare F1 using integers and keep the first maximum while descending.
    p = sum(y)
    tp = fp = 0
    best_correct = 0
    f_num, f_den = 0, 1
    options = []
    for score, entries in groupby(sorted(zip(s, y), reverse=True), key=lambda a: a[0]):
        for _, positive in entries:
            tp += positive
            fp += 1 - positive
        if tp * f_den > f_num * (p + tp + fp):
            f_num, f_den = tp, p + tp + fp
            f1 = score
        correct = tp + len(y) - p - fp
        if correct > best_correct:
            best_correct = correct
            options.clear()
        if correct == best_correct:
            options.append(score)
    negatives = sorted((a for a, b in zip(s, y) if not b), reverse=True)
    opt = sorted(options)
    t = {
        "fixed": 0.5,
        "val_F1": f1,
        "val_accuracy": opt[0],
        "val_FPR05": math.nextafter(negatives[len(negatives) // 20], math.inf),
    }
    w = {k: sorted(abs(a - cut) for a in s)[(len(s) - 1) // 10] for k, cut in t.items()}
    at_half = sum((a >= 0.5) == b for a, b in zip(s, y))
    return t, w, opt, best_correct, at_half


def histogram_ci(values, y, scale):
    rng = np.random.default_rng(20261227)
    draws = np.zeros(20000, dtype=np.int64)
    for cls in (0, 1):
        dist = Counter(v for v, k in zip(values, y, strict=True) if k == cls)
        n = sum(dist.values())
        require(n, "empty stratum")
        keys = sorted(dist)
        sample = rng.multinomial(n, [dist[k] / n for k in keys], size=len(draws))
        for j, k in enumerate(keys):
            draws += sample[:, j] * k
    draws.sort()

    def percentile(q):
        i, r = divmod((len(draws) - 1) * q, 1000)
        return ((1000 - r) * int(draws[i]) + r * int(draws[i + 1])) * (scale / 1000)

    return sum(values) * scale, percentile(25), percentile(975)


def delta(values, y, den=1):
    m, lo, hi = histogram_ci(values, y, 100 / (len(y) * den))
    return dict(delta_pp=m, low_pp=lo, high_pp=hi)


def measure_ci(name, v, y):
    n = len(y)
    factor = 50 if name in ("gap_vs_full", "repeat") else 100
    est, lo, hi = histogram_ci(v, y, factor / n)
    low = high = pval = ""
    if name == "gap_vs_full":
        k = sum(v)
        center = (k + Z * Z / 2) / (n + Z * Z)
        rad = Z * math.sqrt(k * (n - k) / n + Z * Z / 4) / (n + Z * Z)
        low, high = 50 * (center - rad), 50 * (center + rad)
    if name.startswith("delta"):
        small = min(v.count(1), v.count(-1))
        changes = sum(abs(x) for x in v)
        pval = min(
            1.0, 2 * sum(math.comb(changes, j) for j in range(small + 1)) / 2**changes
        )
    return dict(
        estimate_pct=est,
        low_pct=lo,
        high_pct=hi,
        wilson_low_pct=low,
        wilson_high_pct=high,
        p_exact=pval,
    )


def requests(x, t, w, e, method):
    if method == "margin10":
        return abs(x - t) <= w
    if method == "entropy10":
        return abs(x - 0.5) <= e
    if method == "exact":
        return x / 2 < t <= (x + 1) / 2
    require(method in ("full", "single"), method)
    return method == "full"


def evaluate(scores, truth, t, w, e, method, *, quota=None, images=None, collect=False):
    c = Counter()
    values = defaultdict(list)
    diff = []
    n = len(truth)
    for i, ((p, q), y) in enumerate(zip(scores, truth, strict=True)):
        if quota is not None:
            g, h = (i, 0) in quota, (i, 1) in quota
        else:
            g, h = (requests(s, t, w, e, method) for s in (p, q))
        a, b = p >= t, q >= t
        m = (p + q) / 2 >= t
        x = m if g else a
        z = m if h else b
        if images is not None:
            verify(
                images[i],
                x=int(a),
                r=int(b),
                ask_x=int(g),
                ask_r=int(h),
                select_x=int(x),
                select_r=int(z),
                full=int(m),
            )
        require((x != z) == (x != m) + (z != m), (i, "direction count"))
        require((a != b) == (x != z) + (x != a) + (z != b), (i, "resolution"))
        if method == "exact":
            require(x == m == z, (i, "exact"))
        initial = a != b
        resolved = initial and x == z
        gain = (x == y) - (a == y)
        diff.append(gain)
        c["D_before"] += initial
        c["D"] += x != z
        c["correct_x"] += x == y
        c["correct_R"] += z == y
        c["lost"] += x == y != z
        c["gained"] += x != y == z
        c["FP_x"] += x > y
        c["FN_x"] += x < y
        c["FP_R"] += z > y
        c["FN_R"] += z < y
        c["qx"] += g
        c["qr"] += h
        c["corrected_x"] += gain == 1
        c["new_errors_x"] += gain == -1
        c["resolved_right"] += resolved and x == y
        c["resolved_wrong"] += resolved and x != y
        c["full_gap_directions"] += (x != m) + (z != m)
        if collect:
            for k, v in dict(
                gap_vs_full=(x != m) + (z != m),
                repeat=g + h,
                D_before=initial,
                D_after=x != z,
                lost=a == y != b,
                gained=a != y == b,
                corrected_x=gain == 1,
                new_errors_x=gain == -1,
                resolved_right=resolved and x == y,
                resolved_wrong=resolved and x != y,
                delta_accuracy=gain,
                delta_accuracy_vs_full=(x == y) - (m == y),
                delta_FP_per_image=(x > y) - (a > y),
                delta_FN_per_image=(x < y) - (a < y),
            ).items():
                values[k].append(int(v))
    require(
        c["D_before"] == c["D"] + c["resolved_right"] + c["resolved_wrong"],
        "pair balance",
    )
    c = dict(c)
    c.update(
        n=n,
        threshold=t,
        width=w if method == "margin10" else e if method == "entropy10" else "",
        repeats_pct=50 * (c["qx"] + c["qr"]) / n,
        full_gap_pct=50 * c["full_gap_directions"] / n,
        accuracy_pct=100 * c["correct_x"] / n,
        pooled_pct=50 * (c["correct_x"] + c["correct_R"]) / n,
        calls_original_pct=100 * c["qx"] / n,
    )
    return c, diff, values


def profile(data, ids, y, masks, images):
    primary = set(masks["screen"])
    require(len(images) == len(y), "primary images")
    for i, ((p, q), r) in enumerate(zip(data, images, strict=True)):
        verify(r, id=ids[i], label=y[i], kept=int(i in primary))
        require((p, q) == (float(r["p"]), float(r["q"])), (ids[i], "probabilities"))


def subset(a, indices):
    return [a[j] for j in indices]


def audit_primary(args, ids, y, masks):
    t, w, *_ = validation(PRIMARY)
    require((t["val_F1"], w["val_F1"]) == (T, W), "prespecified point")
    data = predictions(args.scores, PRIMARY)
    images = read(args.results / "primary_images.csv")
    profile(data, ids, y, masks, images)
    policy = read(args.results / "sensitivity.csv")
    intervals = read(args.results / "sensitivity_intervals.csv")
    groups = dict(masks)
    if not args.primary_only:
        groups["jpeg"] = masks["all"]
    expected = set()
    expected_ci = set()
    for part, index in groups.items():
        a = (
            predictions(args.scores, PRIMARY, "jpeg")
            if part == "jpeg"
            else subset(data, index)
        )
        b = subset(y, index)
        for method in METHODS:
            need_ci = method == "margin10" and len(set(b)) == 2
            row, _, measures = evaluate(
                a,
                b,
                T,
                W,
                w["fixed"],
                method,
                images=images if part == "all" and method == "margin10" else None,
                collect=need_ci,
            )
            expected.add((part, method))
            target = one(policy, sample=part, method=method)
            verify(target, model=PRIMARY, rule="val_F1", **row)
            for name, v in measures.items():
                expected_ci.add((part, name))
                verify(
                    one(intervals, sample=part, measure=name), **measure_ci(name, v, b)
                )
            if part in ("all", "screen") and method == "margin10":
                print(
                    f"{part}: n={len(b)}, D={row['D_before']}->{row['D']}, calls={row['qx'] + row['qr']}, correct originals={row['correct_x']}, gained/lost={row['corrected_x']}/{row['new_errors_x']}"
                )
    if not args.primary_only:
        require(
            len(expected) == len(policy) and len(expected_ci) == len(intervals),
            "sensitivity coverage",
        )
    print(
        f"PASS. {len(images)} pairs, {len(expected)} subset-policy rows and {len(expected_ci)} intervals."
    )


def one(rows, **filters):
    found = [r for r in rows if all(r[k] == v for k, v in filters.items())]
    require(len(found) == 1, filters)
    return found[0]


def totals(rows, fields):
    return {k: sum(r[k] for r in rows) for k in fields.split()}


def gate_stats(row, d, y):
    return dict(
        n=len(y),
        calls_x=row["qx"],
        calls_R=row["qr"],
        D_before=row["D_before"],
        D=row["D"],
        correct_before=row["correct_x"] - sum(d),
        correct_after=row["correct_x"],
        corrected=d.count(1),
        damaged=d.count(-1),
    )


def check_models(out, part, y, pairs):
    n = len(y)
    sums = defaultdict(list)
    gains = defaultdict(list)
    for model, raw in pairs.items():
        t, w, *_ = validation(model)
        for rule in ("val_F1", "fixed", "val_FPR05", "val_accuracy"):
            key = dict(sample=part, model=model, rule=rule)
            for method in METHODS if rule != "val_accuracy" else ("margin10",):
                row, d, detail = evaluate(
                    raw,
                    y,
                    t[rule],
                    w[rule],
                    w["fixed"],
                    method,
                    collect=(model, rule, method) == (PRIMARY, "val_F1", "margin10"),
                )
                if rule != "val_accuracy":
                    verify(one(out["policies"], method=method, **key), **row)
                    sums[rule, method].append(row)
                for k, v in detail.items():
                    verify(
                        one(out["primary_intervals"], sample=part, measure=k),
                        **measure_ci(k, v, y),
                    )
                if method == "margin10" and rule != "val_FPR05":
                    counts = gate_stats(row, d, y)
                    verify(
                        one(out["gates"], **key),
                        threshold=t[rule],
                        width=w[rule],
                        **counts,
                        **delta(d, y),
                    )
                    gains[rule].append((counts, d))
    for (rule, method), rows in sums.items():
        if method == "exact":
            continue
        c = totals(rows, "n D correct_x correct_R FP_x FN_x FP_R FN_R qx qr")
        verify(
            one(out["aggregate"], sample=part, rule=rule, method=method),
            original_pct=100 * c["correct_x"] / c["n"],
            pooled_pct=50 * (c["correct_x"] + c["correct_R"]) / c["n"],
            repeat_pct=50 * (c["qx"] + c["qr"]) / c["n"],
            **c,
        )
    for rule, rows in gains.items():
        c, effects = zip(*rows)
        diffs = [sum(v) for v in zip(*effects, strict=True)]
        verify(
            one(out["gates"], sample=part, rule=rule, model="all_six"),
            **totals(c, " ".join(c[0])),
            **delta(diffs, y, len(MODELS)),
        )
    t, w, *_ = validation(PRIMARY)
    first = None
    for decision in ("val_F1", "fixed"):
        for src in ("val_F1", "fixed"):
            a = t[decision]
            s = pairs[PRIMARY]
            row, d, _ = evaluate(s, y, a, w[src], w["fixed"], "margin10")
            if first is None:
                first = d
            full = sum(((p + q) / 2 >= a) == label for (p, q), label in zip(s, y))
            verify(
                one(
                    out["threshold"],
                    sample=part,
                    decision_rule=decision,
                    width_source=src,
                ),
                threshold=a,
                width=w[src],
                n=n,
                calls=row["qx"] + row["qr"],
                initial=row["correct_x"] - sum(d),
                selective=row["correct_x"],
                full=full,
                D=row["D"],
                gain_pp=sum(d) * 100 / n,
                **delta([v - z for v, z in zip(d, first)], y),
            )


def rankings(out, ids, y, pairs):
    n = len(y)
    quota = n // 5
    for rule in ("val_F1", "val_FPR05"):
        overall = {}
        for method in ("margin", "entropy"):
            group = []
            for model, raw in pairs.items():
                t = validation(model)[0][rule]
                center = t if method == "margin" else 0.5
                order = sorted(
                    (abs(p - center), ids[i], s, i)
                    for i, sc in enumerate(raw)
                    for s, p in enumerate(sc)
                )
                selected = {(i, s) for _, _, s, i in order[:quota]}
                row, _, _ = evaluate(raw, y, t, None, None, method, quota=selected)
                c = {
                    k: row[k]
                    for k in (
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
                c.update(
                    n_pairs=n,
                    correct_both_views_total=c["correct_x"] + c["correct_R"],
                    FP_total=c["FP_x"] + c["FP_R"],
                    FN_total=c["FN_x"] + c["FN_R"],
                )
                require(c["qx"] + c["qr"] == quota, "quota")
                verify(
                    one(
                        out["rankings"],
                        sample="external",
                        rule=rule,
                        model=model,
                        method=method,
                    ),
                    threshold=t,
                    **c,
                )
                group.append(c)
            overall[method] = totals(group, " ".join(group[0]))
            verify(
                one(
                    out["rankings"],
                    sample="external",
                    rule=rule,
                    model="all_six",
                    method=method,
                ),
                **overall[method],
            )
        for endpoint, multiplier in [("D", 1), ("correct_both_views_total", 2)]:
            v = overall["margin"][endpoint]
            z = overall["entropy"][endpoint]
            den = multiplier * n * len(MODELS)
            verify(
                one(
                    out["ranking_effects"],
                    sample="external",
                    rule=rule,
                    endpoint=endpoint,
                ),
                margin=v,
                entropy=z,
                delta=v - z,
                denominator=den,
                delta_pp=100 * (v - z) / den,
            )


def roc(scores, y):
    """Sweep tied score blocks and collect placements and minimum misses per FP cap."""
    npos = sum(y)
    nneg = len(y) - npos
    misses = [npos] * (nneg + 1)
    p = n = credit = 0
    placement = [None] * len(y)
    order = sorted(range(len(y)), key=lambda i: scores[i][0], reverse=True)
    for _, g in groupby(order, key=lambda i: scores[i][0]):
        g = list(g)
        u = sum(y[i] for i in g)
        v = len(g) - u
        credit += u * (2 * (nneg - n) - v)
        for i in g:
            placement[i] = (nneg - n - v / 2) / nneg if y[i] else (p + u / 2) / npos
        p += u
        n += v
        misses[n] = npos - p
    for i in range(1, len(misses)):
        misses[i] = min(misses[i - 1], misses[i])
    return credit / (2 * nneg * npos), placement, misses


def quantized(args, out, part, indices, y):
    total = 0
    for model in MODELS[2:]:
        profiles = {}
        labels = {}
        for fmt in ("fp32", "mixed", "int8"):
            scores = subset(predictions(args.scores, model, fmt), indices)
            t, _, opt, max_train, at_half = validation(model, fmt)
            profiles[fmt] = roc(scores, y)
            for i, a in enumerate([t["fixed"]] + opt):
                rule = "val_accuracy" if i else "fixed"
                b = [p >= a for p, q in scores]
                if i <= 1:
                    labels[fmt, rule] = b
                fp = sum(x > z for x, z in zip(b, y))
                fn = sum(x < z for x, z in zip(b, y))
                row = one(
                    out["precision"],
                    sample=part,
                    model=model,
                    precision=fmt,
                    rule=rule,
                    ascending_optimum=str(i) if i else "",
                )
                verify(
                    row,
                    n=len(y),
                    threshold=a,
                    n_optima=len(opt) if i else "",
                    val_correct=max_train if i else at_half,
                    auc=profiles[fmt][0],
                    FP=fp,
                    FN=fn,
                    correct=len(y) - fp - fn,
                    D=sum((p >= a) != (q >= a) for p, q in scores),
                )
                total += 1
        for first, second in [("mixed", "int8"), ("mixed", "fp32"), ("int8", "fp32")]:
            key = dict(sample=part, model=model, first=first, second=second)
            a, u, m = profiles[first]
            b, v, n = profiles[second]
            d = [i - j for i, j in zip(m, n)]
            groups = [[i - j for i, j, z in zip(u, v, y) if z == k] for k in (0, 1)]
            err = Z * math.sqrt(sum(variance(g) / len(g) for g in groups))
            verify(
                one(out["roc"], **key),
                delta_auc=a - b,
                low_auc=a - b - err,
                high_auc=a - b + err,
                FP_caps=len(d),
                fewer_FN=sum(q < 0 for q in d),
                same_FN=d.count(0),
                more_FN=sum(q > 0 for q in d),
                min_delta_FN=min(d),
                max_delta_FN=max(d),
            )
            for rule in ("fixed", "val_accuracy"):
                x, r = labels[first, rule], labels[second, rule]
                d = [(a == z) - (b == z) for a, b, z in zip(x, r, y)]
                verify(
                    one(out["precision_effects"], rule=rule, **key),
                    n=len(y),
                    better=d.count(1),
                    worse=d.count(-1),
                    delta_FP=-sum(i for i, z in zip(d, y) if z == 0),
                    delta_FN=-sum(i for i, z in zip(d, y) if z == 1),
                    **delta(d, y),
                )
    return total


def audit_full(args, ids, y, masks):
    counts = dict(
        policies=180,
        gates=42,
        threshold=8,
        aggregate=24,
        primary_intervals=28,
        rankings=28,
        ranking_effects=4,
    )
    if not args.no_ptq:
        counts.update(precision=0, precision_effects=48, roc=24)
    out = {k: read(args.results / f"{k}.csv") for k in counts}
    pairs = {m: predictions(args.scores, m) for m in MODELS}
    for part, mask in [("external", "all"), ("screened", "screen")]:
        indices = masks[mask]
        b = subset(y, indices)
        check_models(out, part, b, {k: subset(v, indices) for k, v in pairs.items()})
        if not args.no_ptq:
            counts["precision"] += quantized(args, out, part, indices, b)
    rankings(out, ids, y, pairs)
    for k, n in counts.items():
        require(len(out[k]) == n, (k, n, len(out[k])))
    print("PASS. All-model checks:", counts)
    print(
        "Quota intervals were not replayed. Both rankings and their observed effects were checked."
    )


def run(args):
    ids, y, masks = metadata()
    audit_primary(args, ids, y, masks)
    if not args.primary_only:
        audit_full(args, ids, y, masks)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scores", type=Path, default=STUDY / "scores")
    p.add_argument("--results", "--dest", type=Path, default=STUDY / "results")
    p.add_argument("--primary-only", action="store_true")
    p.add_argument(
        "--no-ptq",
        action="store_true",
        help="Skip precision analyses when only FP32 scores are present",
    )
    run(p.parse_args())
