"""Independent scalar recount of the saved scores, no training or inference.

Run with Python and NumPy. By default compare all decision counts, quota
comparisons, alternate labels, primary per-image decisions, primary point
estimates and Wilson limits, and three-seed contrasts against results/.
Bootstrap draws and model execution are outside this check. For the primary
gap, also compute percentile limits directly from the two binomial laws.
Use --primary-only --scores-only to inspect the locked operating point
without the other prediction files or any result tables.
"""

import argparse
import csv
import hashlib
import math
from collections import Counter
from pathlib import Path
from statistics import NormalDist

import numpy as np

BASE = Path(__file__).resolve().parents[1]
MANIFEST = "a5787c9dd9c3faacae19adddcb76265874f77204b5199e0a141c799eddaafe53"
PRIMARY = "H3_MLP", "fp32", "confirm", "val_F1"
OLD = ("H3_MLP", "H3_KAN", "H3_KAN_s43", "H3_KAN_s44", "H1_KAN", "H1_MLP")
NEW = tuple(f"{h}_{s}" for h in ["MLP", "KAN"] for s in range(42, 45))


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def table(file):
    with file.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def verify(row, expected, key):
    for k, v in expected.items():
        check(
            math.isclose(float(row[k]), v, rel_tol=0, abs_tol=1e-10),
            (key, k, row[k], v),
        )


def cuts(values, truth):
    # Compare F1 ratios by integer cross-products. Ascending thresholds
    # and replacement on equality give priority to the largest tied score.
    grouped = Counter(zip(values, truth))
    pos = sum(truth)
    tp, total = pos, pos + len(values)
    top_num, top_den = -1, 1
    for v in sorted(set(values)):
        if tp * top_den >= top_num * total:
            threshold, top_num, top_den = v, tp, total
        tp -= grouped[v, 1]
        total -= grouped[v, 1] + grouped[v, 0]
    negatives = sorted((v for v, y in zip(values, truth) if y == 0), reverse=True)
    boundary = math.nextafter(negatives[len(negatives) // 20], math.inf)
    return dict(fixed=0.5, val_F1=threshold, val_FPR05=boundary)


def band(values, t):
    return sorted(abs(v - t) for v in values)[(len(values) - 1) // 10]


def wilson_half_percent(k, n):
    # Invert the score test on the N image pairs, then scale by 100 / 2.
    z2 = NormalDist().inv_cdf(0.975) ** 2
    a, b, c = n * (n + z2), -(2 * k * n + n * z2), k * k
    radius = math.sqrt(b * b - 4 * a * c)
    return 50 * (-b - radius) / (2 * a), 50 * (-b + radius) / (2 * a)


def recount(pairs, truth, first, t, mode, w=0, quota=None, details=None):
    counts = dict.fromkeys(
        (
            "D_before D correct_x correct_R FP_x FN_x FP_R FN_R "
            "lost gained qx qr corrected_x new_errors_x resolved_right resolved_wrong "
            "full_gap_directions both_right both_wrong"
        ).split(),
        0,
    )

    def ask(u, i, side):
        if quota is not None:
            return (i, side) in quota
        if mode == "exact":
            return u / 2 < t <= (u + 1) / 2
        if mode in ("margin10", "selective"):
            return abs(u - t) <= w
        if mode == "entropy10":
            return abs(u - 0.5) <= w
        return mode == "full"

    for i, ((p, q), y, flag) in enumerate(zip(pairs, truth, first, strict=True)):
        a, b = int(p >= t), int(q >= t)
        m = int((p + q) / 2 >= t)
        g, h = ask(p, i, 0), ask(q, i, 1)
        if mode in ("min", "max"):
            x = r = a if flag == (mode == "min") else b
        else:
            x, r = (m if g else a), (m if h else b)
            check((x != r) == ((x != m) + (r != m)), (i, mode, "direction count"))
        if details is not None:
            details.append((p, q, a, b, g, h, x, r, m))
        counts["D_before"] += a != b
        counts["D"] += x != r
        counts["correct_x"] += x == y
        counts["correct_R"] += r == y
        counts["lost"] += x == y != r
        counts["gained"] += r == y != x
        counts["FP_x"] += x > y
        counts["FN_x"] += x < y
        counts["FP_R"] += r > y
        counts["FN_R"] += r < y
        counts["qx"] += g
        counts["qr"] += h
        counts["corrected_x"] += a != x == y
        counts["new_errors_x"] += a == y != x
        counts["both_right"] += x == r == y
        counts["both_wrong"] += x == r != y
        counts["resolved_right"] += a != b and x == r == y
        counts["resolved_wrong"] += a != b and x == r != y
        counts["full_gap_directions"] += (x != m) + (r != m)
    n = len(pairs)
    if mode == "exact":
        check(counts["full_gap_directions"] == 0, "early exit changed full label")
    counts.update(
        n=n,
        threshold=t,
        repeats_pct=50 * (counts["qx"] + counts["qr"]) / n,
        full_gap_pct=50 * counts["full_gap_directions"] / n,
        accuracy_pct=100 * counts["correct_x"] / n,
    )
    return counts


def exact_gap_percentiles(y, examples):
    # A stratified bootstrap of D sums two independent binomial counts.
    # This checks the percentile targets without using an RNG.
    law = np.array([1.0])
    for label in [0, 1]:
        observations = [r[6] != r[7] for u, r in zip(y, examples) if u == label]
        n = len(observations)
        p = sum(observations) / n
        # Coefficients of ((1-p)+p*x)**n, built without large factorials.
        pmf = np.array([1.0])
        for _ in range(n):
            pmf = np.convolve(pmf, [1 - p, p])
        law = np.convolve(law, pmf)
    return 50 * np.searchsorted(np.cumsum(law), [0.025, 0.975]) / len(y)


def audit_primary(results, ids, y, examples, counts):
    n = len(y)
    single = counts[(*PRIMARY, "single")]
    target = counts[(*PRIMARY, "margin10")]
    full = counts[(*PRIMARY, "full")]
    lo, hi = wilson_half_percent(target["D"], n)
    print(
        f"Primary D = {single['D']} -> {target['D']} of {n}, "
        f"queries = {target['qx'] + target['qr']} of {2 * n}, "
        f"full gap = {target['full_gap_pct']:.4f}%, "
        f"Wilson 95% = [{lo:.6f}, {hi:.6f}]%"
    )
    lower, upper = exact_gap_percentiles(y, examples)
    print(
        f"Exact stratified bootstrap percentiles for gap = [{lower:.6f}, {upper:.6f}]%"
    )
    if results is None:
        return
    images = table(results / "primary_images.csv")
    fields = "p q x r ask_x ask_r select_x select_r full".split()
    for i, label, details, row in zip(ids, y, examples, images, strict=True):
        verify(
            row, dict(id=i, label=label, **dict(zip(fields, details, strict=True))), i
        )
    points = dict(
        gap_vs_full=target["full_gap_pct"],
        repeat=target["repeats_pct"],
        D_before=100 * single["D"] / n,
        D_after=100 * target["D"] / n,
        delta_accuracy=target["accuracy_pct"] - single["accuracy_pct"],
        delta_accuracy_vs_full=target["accuracy_pct"] - full["accuracy_pct"],
        delta_FP_per_image=100 * (target["FP_x"] - single["FP_x"]) / n,
        delta_FN_per_image=100 * (target["FN_x"] - single["FN_x"]) / n,
    )
    for k in ("lost", "gained"):
        points[k] = 100 * single[k] / n
    for k in ("corrected_x", "new_errors_x", "resolved_right", "resolved_wrong"):
        points[k] = 100 * target[k] / n
    # Exact, two-sided conditional McNemar tests, using unrounded counts.
    deltas = {
        "delta_accuracy": [
            (x == u) - (a == u) for u, (_, _, a, _, _, _, x, _, _) in zip(y, examples)
        ],
        "delta_accuracy_vs_full": [
            (x == u) - (m == u) for u, (_, _, _, _, _, _, x, _, m) in zip(y, examples)
        ],
        "delta_FP_per_image": [
            x - a for u, (_, _, a, _, _, _, x, _, _) in zip(y, examples) if u == 0
        ],
        "delta_FN_per_image": [
            a - x for u, (_, _, a, _, _, _, x, _, _) in zip(y, examples) if u == 1
        ],
    }
    for row in table(results / "primary_ci.csv"):
        key = row["measure"]
        verify(row, dict(estimate_pct=points.pop(key)), key)
        if key in deltas:
            a, b = deltas[key].count(1), deltas[key].count(-1)
            tail = sum(math.comb(a + b, i) for i in range(min(a, b) + 1))
            verify(row, dict(p_exact=min(1.0, (2 * tail) / (1 << (a + b)))), key)
        if key == "gap_vs_full":
            verify(row, dict(wilson_low_pct=lo, wilson_high_pct=hi), key)
    check(not points, ("missing estimates", list(points)))


def audit_heads(results, counts):
    seen = set()
    for row in table(results / "matched_heads.csv"):
        sample, rule, mode, endpoint = (
            row[k] for k in ["sample", "rule", "method", "endpoint"]
        )
        key = sample, rule, mode, endpoint
        check(key not in seen, key)
        seen.add(key)
        measure = {"accuracy": "correct_x", "D": "D", "both_right": "both_right"}[
            endpoint
        ]
        n = 2000 if sample == "confirm" else 4000

        def values(h):
            return [
                counts[f"{h}_{s}", "fp32", sample, rule, mode][measure]
                for s in (42, 43, 44)
            ]

        a, b = values("KAN"), values("MLP")
        diffs = {
            f"s{i}_pp": 100 * (x - z) / n for i, (x, z) in enumerate(zip(a, b), 42)
        }
        verify(
            row,
            dict(
                KAN_pct=100 * sum(a) / (3 * n),
                MLP_pct=100 * sum(b) / (3 * n),
                KAN_minus_MLP_pp=100 * (sum(a) - sum(b)) / (3 * n),
                **diffs,
            ),
            key,
        )
    check(len(seen) == 54, "head comparisons")


def compare_rows(file, expected, key):
    todo = expected.copy()
    for row in table(file):
        k = key(row)
        counts = todo.pop(k)
        verify(
            row,
            {
                f: v
                for f, v in counts.items()
                if f not in ("both_right", "both_wrong") or f in row
            },
            k,
        )
    check(not todo, ("missing rows", list(todo)[:3]))


def load_ids(src, s):
    with np.load(src / f"ids_{s}.npz", allow_pickle=False) as rec:
        ids, y, first = [rec[k].tolist() for k in ("id", "y", "first")]
    n = {"confirm": 2000, "val": 4830, "test": 4000}[s]
    check(
        len(ids) == len(set(ids)) == len(first) == n
        and set(first) <= {0, 1}
        and Counter(y) == Counter({0: n // 2, 1: n // 2}),
        s,
    )
    return ids, y, first


def main(src, results, primary_only):
    manifest = BASE / "holdout/holdout.csv"
    check(hashlib.sha256(manifest.read_bytes()).hexdigest() == MANIFEST, "manifest SHA")
    ids, y, first = load_ids(src, "confirm")
    alt = table(BASE / "holdout/sensitivity.csv")
    for records in table(manifest), alt:
        check(
            [(int(r["coco_id"]), int(r["label"])) for r in records]
            == list(zip(ids, y)),
            "ID or label mismatch",
        )
    info = {"confirm": (ids, y, first)}
    required = [(OLD[0], "fp32")]
    if not primary_only:
        for s in ("val", "test"):
            info[s] = load_ids(src, s)
        required += [(h, "fp32") for h in OLD[1:] + NEW]
        required += [(h, f) for h in OLD[:4] for f in ("int8", "mixed")]
    counts, quotas, alternates, examples = {}, {}, {}, []
    for model, fmt in required:
        with np.load(src / f"{model}_{fmt}.npz", allow_pickle=False) as rec:
            if model in NEW:
                check(rec["val_id"].tolist() == info["val"][0], "validation IDs")
                values = rec["val"][:, 0].tolist()
                truth = info["val"][1]
            else:
                with np.load(
                    BASE.parent / "data" / f"{model}_fp32.npz", allow_pickle=False
                ) as ref:
                    for part in ("val", "test"):
                        refids = ref[part + "_id"].tolist()
                        check(not set(refids).intersection(ids), "overlap")
                        if part in info:
                            bits = ref[part + "_bits"]
                            check(
                                (refids, (bits // 2).tolist(), (bits % 2).tolist())
                                == info[part],
                                ("old sample", part),
                            )
                    values = ref["val_scores"][:, 0].tolist()
                    truth = (ref["val_bits"] // 2).tolist()
            check(all(0 <= p <= 1 for p in values), "invalid val score")
            rules = cuts(values, truth)
            for s in ("confirm", "test") if model in NEW else ("confirm",):
                idx, labels, flags = info[s]
                check(rec[s + "_id"].tolist() == idx, (s, model))
                pairs = rec[s].tolist()
                check(all(0 <= a <= 1 and 0 <= b <= 1 for a, b in pairs), "probability")
                for rule, t in rules.items():
                    key = model, fmt, s, rule
                    w = band(values, t)
                    if key == PRIMARY:
                        check(
                            t == 0.45884487499287313 and w == 0.12818091694697703,
                            "lock",
                        )
                        for field in ("label", "bbox_label", "individual_label"):
                            other = [int(r[field]) for r in alt]
                            for mode in ("single", "selective", "full"):
                                out = recount(pairs, other, first, t, mode, w)
                                out["changed"] = sum(i != j for i, j in zip(other, y))
                                alternates[field, mode] = out
                    if primary_only and key != PRIMARY:
                        continue
                    for mode in [
                        "single",
                        "margin10",
                        "entropy10",
                        "full",
                        "exact",
                        "min",
                        "max",
                    ]:
                        details = (
                            examples if key == PRIMARY and mode == "margin10" else None
                        )
                        window = band(values, 0.5) if mode == "entropy10" else w
                        c = recount(
                            pairs, labels, flags, t, mode, window, details=details
                        )
                        if mode in ("margin10", "entropy10"):
                            c["band"] = window
                        counts[(*key, mode)] = c
                    if primary_only or fmt != "fp32" or model in NEW:
                        continue
                    for mode, center in [("margin", t), ("entropy", 0.5)]:
                        ranked = sorted(
                            (abs(v - center), idx[i], side, i)
                            for i, pair in enumerate(pairs)
                            for side, v in enumerate(pair)
                        )
                        for percent in (5, 10, 20):
                            limit = len(ranked) * percent // 100
                            chosen = {(i, k) for _, _, k, i in ranked[:limit]}
                            quotas[(*key, mode, percent)] = recount(
                                pairs, labels, flags, t, mode, quota=chosen
                            )
    audit_primary(results, ids, y, examples, counts)
    if results is None:
        return
    compare_rows(
        results / "alternate_labels.csv",
        alternates,
        lambda r: (r["label_rule"], r["method"]),
    )
    if primary_only:
        print(
            "PASS: primary points, Wilson limits, image-level decisions and label controls"
        )
        return

    def key(r):
        return tuple(r[f] for f in ["model", "precision", "sample", "rule", "method"])

    compare_rows(results / "decisions.csv", counts, key)
    compare_rows(
        results / "offline_quota.csv", quotas, lambda r: (*key(r), int(r["quota_pct"]))
    )
    audit_heads(results, counts)
    print(
        f"PASS: {len(counts)} policy rows, {len(quotas)} quotas, 54 head comparisons, "
        "9 label controls, 2000 primary cases, primary point estimates and Wilson limits"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, default=BASE / "scores")
    parser.add_argument("--results", type=Path, default=BASE / "results")
    parser.add_argument("--primary-only", action="store_true")
    parser.add_argument("--scores-only", action="store_true")
    args = parser.parse_args()
    main(args.scores, None if args.scores_only else args.results, args.primary_only)
