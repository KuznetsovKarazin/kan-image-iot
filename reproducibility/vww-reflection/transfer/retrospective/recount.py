"""Exploratory COCO sensitivity analyses from recorded probabilities. No inference."""

import argparse
import csv
import io
from collections import defaultdict
from pathlib import Path
from statistics import NormalDist

import numpy as np
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
COCO = BASE / "followup"
MODELS = ("H1_KAN", "H1_MLP", "H3_KAN", "H3_KAN_s43", "H3_KAN_s44", "H3_MLP")
SIZES = {"val": 4830, "test": 4000, "confirm": 2000}
DRAWS = 20000
SEED = 20261227
Z = NormalDist().inv_cdf(0.975)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def table(file):
    with file.open(encoding="utf-8", newline="") as src:
        return list(csv.DictReader(src))


def count(test):
    return int(np.count_nonzero(test))


def read_ids():
    info = {}
    seen = set()
    for part, n in SIZES.items():
        with np.load(COCO / "scores" / f"ids_{part}.npz", allow_pickle=False) as src:
            ids, y = src["id"], src["y"].astype(int)
        require(
            len(set(ids)) == len(ids) == len(y) == n and not seen.intersection(ids),
            part,
        )
        require(np.isin(y, (0, 1)).all() and y.sum() == n // 2, part)
        seen.update(ids)
        info[part] = ids, y
    return info


def read_scores(info, model, precision):
    name = f"{model}_{precision}.npz"
    arrays = {}
    with np.load(BASE / "data" / name, allow_pickle=False) as src:
        for part in ("val", "test"):
            ids, y = info[part]
            require(np.array_equal(ids, src[part + "_id"]), name)
            require(np.array_equal(y, src[part + "_bits"] // 2), name)
            arrays[part] = src[part + "_scores"]
    with np.load(COCO / "scores" / name, allow_pickle=False) as src:
        require(np.array_equal(src["confirm_id"], info["confirm"][0]), name)
        arrays["confirm"] = src["confirm"]
    for part, a in arrays.items():
        require(a.shape == (SIZES[part], 2) and ((a >= 0) & (a <= 1)).all(), name)
    return arrays


def fit_thresholds(v, y):
    """Sweep descending observed validation scores, preserving all ties at a score."""
    order = np.argsort(-v)
    scores = v[order]
    last = np.r_[scores[:-1] != scores[1:], True]
    positives = np.arange(1, len(y) + 1)[last]
    tp = np.cumsum(y[order])[last]
    fp = positives - tp
    thresholds = scores[last]
    accuracy_count = tp + count(y == 0) - fp
    require(
        accuracy_count.max() > count(y == 0), "All-negative rule needs consideration"
    )
    best = thresholds[accuracy_count == accuracy_count.max()]
    neg = np.sort(v[y == 0])
    choices = {
        "val_F1": thresholds[np.argmax(2 * tp / (positives + y.sum()))],
        "fixed": 0.5,
        "val_accuracy": best[-1],
        "val_FPR05": np.nextafter(neg[-(len(neg) // 20) - 1], np.inf),
    }
    return choices, best, int(accuracy_count.max())


def summaries(d, y, denominator=1):
    """Class-stratified paired bootstrap via the histogram of integer contributions."""
    rng = np.random.default_rng(SEED)
    sums = np.zeros(DRAWS, dtype=int)
    for k in (0, 1):
        values, counts = np.unique(d[y == k], return_counts=True)
        sums += (
            rng.multinomial(int(counts.sum()), counts / counts.sum(), size=DRAWS)
            @ values
        )
    scale = 100.0 / (len(y) * denominator)
    low, high = np.quantile(sums * scale, [0.025, 0.975])
    return dict(delta_pp=scale * d.sum(), low_pp=low, high_pp=high)


def original_effect(before, after, y):
    return (after == y).astype(int) - (before == y).astype(int)


def interventions(output, part, model, rule, y, before, after, queries, t, width):
    old, new = before[0], after[0]
    diff = original_effect(old, new, y)
    output["gates"].append(
        dict(
            sample=part,
            rule=rule,
            model=model,
            n=len(y),
            threshold=t,
            width=width,
            calls_x=count(queries[0]),
            calls_R=count(queries[1]),
            D_before=count(before[0] != before[1]),
            D=count(after[0] != after[1]),
            correct_before=count(old == y),
            correct_after=count(new == y),
            corrected=count(diff == 1),
            damaged=count(diff == -1),
            **summaries(diff, y),
        )
    )
    return diff


def gates(output, part, info, models, reference=None):
    ids, y = info[part]
    for rule in ("val_F1", "fixed", "val_accuracy"):
        effects = []
        for model in MODELS:
            scores, thresholds = models[model, "fp32"]
            t = thresholds[rule]
            width = np.quantile(abs(scores["val"][:, 0] - t), 0.10, method="lower")
            x = scores[part].T
            queries = abs(x - t) <= width
            before = x >= t
            after = np.where(queries, x.sum(axis=0) >= 2 * t, before)
            d = interventions(
                output, part, model, rule, y, before, after, queries, t, width
            )
            effects.append(d)
            if reference is not None and rule != "val_accuracy":
                ref = reference[part, model, rule]
                require(
                    (count(after[0] == y), count(after[0] != after[1]), t, width)
                    == ref,
                    (part, model, rule),
                )
            if part == "confirm" and rule == "val_F1" and model == "H3_MLP":
                alternative_labels(output, ids, y, before, after)
        group = [
            r for r in output["gates"] if r["sample"] == part and r["rule"] == rule
        ]
        require(len(group) == len(MODELS), "Coverage")
        fields = (
            "calls_x",
            "calls_R",
            "D_before",
            "D",
            "correct_before",
            "correct_after",
            "corrected",
            "damaged",
        )
        output["gates"].append(
            dict(
                sample=part,
                rule=rule,
                model="all_six",
                n=len(y) * len(group),
                threshold="",
                width="",
                **{k: sum(r[k] for r in group) for k in fields},
                **summaries(np.sum(effects, axis=0), y, len(group)),
            )
        )


def threshold_sensitivity(output, part, info, models):
    """Vary the primary model decision threshold and margin width separately."""
    scores, thresholds = models["H3_MLP", "fp32"]
    x = scores[part].T
    y = info[part][1]
    ref = None
    for decision in ("val_F1", "fixed"):
        t = thresholds[decision]
        for width_rule in ("val_F1", "fixed"):
            w = np.quantile(
                abs(scores["val"][:, 0] - thresholds[width_rule]), 0.10, method="lower"
            )
            queries = abs(x - t) <= w
            before = x >= t
            after = np.where(queries, x.sum(axis=0) >= 2 * t, before)
            gain = original_effect(before[0], after[0], y)
            if ref is None:
                ref = gain
            output["threshold"].append(
                dict(
                    sample=part,
                    decision_rule=decision,
                    width_source=width_rule,
                    threshold=t,
                    width=w,
                    n=len(y),
                    calls=count(queries),
                    initial=count(before[0] == y),
                    selective=count(after[0] == y),
                    full=count((x.sum(axis=0) >= 2 * t) == y),
                    D=count(after[0] != after[1]),
                    gain_pp=100 * gain.mean(),
                    **summaries(gain - ref, y),
                )
            )


def alternative_labels(output, ids, y, before, after):
    rows = table(COCO / "holdout" / "sensitivity.csv")
    require(np.array_equal(ids, [int(r["coco_id"]) for r in rows]), "Label ID mismatch")
    d = original_effect(before[0], after[0], y)
    for name in ("label", "bbox_label", "individual_label"):
        alt = np.array([int(r[name]) for r in rows])
        changed = alt != y
        require(name != "label" or not changed.any(), "Baseline label")
        alt_diff = original_effect(before[0], after[0], alt)
        require(np.array_equal(alt_diff, np.where(changed, -d, d)), "Invalid flip")
        output["labels"].append(
            dict(
                label_rule=name,
                n=len(y),
                relabeled=count(changed),
                among_disagreements=count(changed & (before[0] != before[1])),
                among_changes=count(changed & (d != 0)),
                among_corrections=count(changed & (d == 1)),
                among_damages=count(changed & (d == -1)),
                corrected=count(alt_diff == 1),
                damaged=count(alt_diff == -1),
                correct_single=count(before[0] == alt),
                correct_selective=count(after[0] == alt),
                delta_pp=100 * alt_diff.mean(),
            )
        )


def auc_components(scores, y):
    """Positive and negative placement values with half credit for tied scores."""
    pos, neg = (np.sort(scores[y == k]) for k in (1, 0))

    def mid(x, ref):
        return (np.searchsorted(ref, x, "left") + np.searchsorted(ref, x, "right")) / (
            2 * len(ref)
        )

    a = mid(scores[y == 1], neg)
    b = 1 - mid(scores[y == 0], pos)
    auc = (rankdata(scores)[y == 1].sum() - len(pos) * (len(pos) + 1) / 2) / (
        len(pos) * len(neg)
    )
    require(
        abs(a.mean() - auc) < 1e-12 and abs(b.mean() - auc) < 1e-12, "AUC placements"
    )
    return auc, a, b


def delong(a, b):
    # The two AUC estimates use exactly the same positives and negatives.
    dif = a[0] - b[0]
    se = np.sqrt(sum(np.var(u - v, ddof=1) / len(u) for u, v in zip(a[1:], b[1:])))
    return dict(delta_auc=dif, low_auc=dif - Z * se, high_auc=dif + Z * se)


def fn_frontier(scores, y):
    """Minimum FN for each integer FP cap via attainable deterministic thresholds."""
    order = np.argsort(-scores)
    sv = scores[order]
    last = np.r_[sv[1:] != sv[:-1], True]
    fp = np.r_[0, np.cumsum(y[order] == 0)[last]]
    fn = np.r_[y.sum(), y.sum() - np.cumsum(y[order])[last]]
    frontier = fn[np.searchsorted(fp, np.arange(count(y == 0) + 1), side="right") - 1]
    # Independent check. At budget k, exclude the (k+1)-st largest negative and all ties.
    pos, neg = (np.sort(scores[y == k]) for k in (1, 0))
    exact = np.r_[np.searchsorted(pos, neg[::-1], side="right"), 0]
    require(np.array_equal(exact, frontier), "FP envelope")
    return frontier


def precision_comparisons(output, part, info, models):
    y = info[part][1]
    for model in MODELS[2:]:
        aucs = {}
        fronts = {}
        decisions = {}
        for fmt in ("fp32", "int8", "mixed"):
            scores, _ = models[model, fmt]
            s = scores[part][:, 0]
            thresholds, options, opt = fit_thresholds(
                scores["val"][:, 0], info["val"][1]
            )
            aucs[fmt] = auc_components(s, y)
            fronts[fmt] = fn_frontier(s, y)
            # Retain ALL tied maxima even if the corresponding test errors coincide.
            for j, t in enumerate([thresholds["fixed"], *options[::-1]]):
                rule = "fixed" if j == 0 else "val_accuracy"
                prediction = s >= t
                fp = count(prediction & (y == 0))
                fn = count(~prediction & (y == 1))
                if j <= 1:
                    decisions[fmt, rule] = prediction
                output["precision"].append(
                    dict(
                        sample=part,
                        model=model,
                        precision=fmt,
                        rule=rule,
                        threshold=t,
                        ascending_optimum=j if j else "",
                        n_optima=len(options) if j else "",
                        val_correct=opt
                        if j
                        else count((scores["val"][:, 0] >= t) == info["val"][1]),
                        n=len(y),
                        auc=aucs[fmt][0],
                        FP=fp,
                        FN=fn,
                        correct=len(y) - fp - fn,
                        D=count(prediction != (scores[part][:, 1] >= t)),
                    )
                )
        for a, b in (("mixed", "int8"), ("mixed", "fp32"), ("int8", "fp32")):
            z = fronts[a] - fronts[b]
            keys = dict(sample=part, model=model, first=a, second=b)
            output["roc"].append(
                dict(
                    **keys,
                    **delong(aucs[a], aucs[b]),
                    FP_caps=len(z),
                    fewer_FN=count(z < 0),
                    same_FN=count(z == 0),
                    more_FN=count(z > 0),
                    min_delta_FN=int(z.min()),
                    max_delta_FN=int(z.max()),
                )
            )
            for rule in ("fixed", "val_accuracy"):
                x, r = decisions[a, rule], decisions[b, rule]
                d = original_effect(r, x, y)
                output["precision_effects"].append(
                    dict(
                        **keys,
                        rule=rule,
                        n=len(y),
                        better=count(d == 1),
                        worse=count(d == -1),
                        delta_FP=count(x & (y == 0)) - count(r & (y == 0)),
                        delta_FN=count(~x & (y == 1)) - count(~r & (y == 1)),
                        **summaries(d, y),
                    )
                )


def quota_bootstrap(y, plans, quota):
    """Use one class-stratified resample for all 24 rankings in every replicate."""
    rng = np.random.default_rng(SEED)
    by_rule = {r: np.zeros((DRAWS, 2), dtype=np.int32) for r in ("val_F1", "val_FPR05")}
    classes = [np.flatnonzero(y == k) for k in (0, 1)]
    for start in range(0, DRAWS, 256):
        block = slice(start, min(DRAWS, start + 256))
        n = block.stop - block.start
        copies = np.zeros((n, len(y)), dtype=np.int32)
        for group in classes:
            draw = rng.integers(0, len(group), (n, len(group)))
            idx = draw + (np.arange(n) * len(group))[:, None]
            copies[:, group] = np.bincount(
                idx.ravel(), minlength=n * len(group)
            ).reshape(n, -1)
        for rule, sign, order, change in plans:
            # At equal scores, all copies of an ID and direction have the same gain.
            # The first quota+200 positions normally suffice. Fall back if needed.
            size = min(quota + 200, len(order))
            while True:
                mult = copies[:, order[:size]]
                remaining = quota - np.cumsum(mult, axis=1, dtype=np.int32)
                if (remaining[:, -1] <= 0).all():
                    break
                require(size < len(order), "Quota cannot be filled")
                size = len(order)
            used = np.maximum(mult + np.minimum(remaining, 0), 0)
            require((used.sum(axis=1) == quota).all(), "Bootstrap quota")
            contributions = used @ np.stack(
                (change[:size], -abs(change[:size])), axis=1
            )
            if start == 0:
                for i in range(2):
                    explicit = np.repeat(change, copies[i, order])[:quota]
                    require(
                        tuple(contributions[i])
                        == (explicit.sum(), -abs(explicit).sum()),
                        "Multiplicity sorting",
                    )
            by_rule[rule][block] += sign * contributions
    return by_rule


def equal_budget(output, info, models, part="confirm"):
    ids, y = info[part]
    n = len(ids)
    quota = 2 * n // 10
    original = (
        table(COCO / "results" / "offline_quota.csv") if part == "confirm" else []
    )
    archived = {
        (r["model"], r["rule"], r["method"]): r
        for r in original
        if r["quota_pct"] == "10"
    }
    plans = []
    for rule in ("val_F1", "val_FPR05"):
        for method in ("margin", "entropy"):
            group = []
            for model in MODELS:
                scores, thresholds = models[model, "fp32"]
                t = thresholds[rule]
                a = scores[part].T
                base = a >= t
                full = a.sum(axis=0) >= 2 * t
                v = a.ravel()
                center = t if method == "margin" else 0.5
                order = np.lexsort((np.arange(2 * n), np.tile(ids, 2), abs(v - center)))
                query = np.zeros(2 * n, dtype=bool)
                query[order[:quota]] = True
                queries = query.reshape(2, n)
                x, r = np.where(queries, full, base)
                d = (
                    (full == y).astype(np.int32) - (base == y).astype(np.int32)
                ).ravel()[order]
                plans.append((rule, 1 if method == "margin" else -1, order % n, d))
                row = dict(
                    D=count(x != r),
                    correct_x=count(x == y),
                    correct_R=count(r == y),
                    FP_x=count(x & (y == 0)),
                    FN_x=count(~x & (y == 1)),
                    FP_R=count(r & (y == 0)),
                    FN_R=count(~r & (y == 1)),
                    qx=count(queries[0]),
                    qr=count(queries[1]),
                )
                if part == "confirm":
                    ref = archived[model, rule, method]
                    require(
                        all(row[k] == int(ref[k]) for k in row),
                        "Reproduction of quota rows",
                    )
                require(
                    count(base[0] != base[1]) - row["D"] == count(d[:quota]),
                    "Changes and D",
                )
                require(
                    row["correct_x"] + row["correct_R"] - count(base == y)
                    == d[:quota].sum(),
                    "Quota accuracy check",
                )
                row.update(
                    n_pairs=n,
                    correct_both_views_total=row["correct_x"] + row["correct_R"],
                    FP_total=row["FP_x"] + row["FP_R"],
                    FN_total=row["FN_x"] + row["FN_R"],
                )
                output["rankings"].append(
                    dict(
                        sample=part,
                        rule=rule,
                        method=method,
                        model=model,
                        threshold=t,
                        **row,
                    )
                )
                group.append(row)
            totals = {k: sum(r[k] for r in group) for k in group[0]}
            output["rankings"].append(
                dict(
                    sample=part,
                    rule=rule,
                    method=method,
                    model="all_six",
                    threshold="",
                    **totals,
                )
            )
    sampled = quota_bootstrap(y, plans, quota)
    for rule, draws in sampled.items():
        first, second = [
            r
            for r in output["rankings"]
            if r["sample"] == part and r["rule"] == rule and r["model"] == "all_six"
        ]
        for i, k in enumerate(("correct_both_views_total", "D")):
            denom = len(MODELS) * n * (2 if i == 0 else 1)
            delta = first[k] - second[k]
            lo, hi = np.quantile(draws[:, i] * 100 / denom, [0.025, 0.975])
            output["ranking_effects"].append(
                dict(
                    rule=rule,
                    sample=part,
                    endpoint=k,
                    margin=first[k],
                    entropy=second[k],
                    denominator=denom,
                    delta=delta,
                    delta_pp=100 * delta / denom,
                    low_pp=lo,
                    high_pp=hi,
                )
            )


def references():
    ref = {}
    for r in table(COCO / "results" / "decisions.csv"):
        if (
            r["precision"] == "fp32"
            and r["sample"] == "confirm"
            and r["method"] == "margin10"
        ):
            ref["confirm", r["model"], r["rule"]] = (
                int(r["correct_x"]),
                int(r["D"]),
                float(r["threshold"]),
                float(r["band"]),
            )
    for r in table(BASE / "outputs" / "all_policies.csv"):
        if (r["precision"], r["tuning"], r["policy"], r["budget_pct"]) == (
            "fp32",
            "frozen",
            "margin",
            "10",
        ):
            ref["test", r["model"], r["rule"]] = (
                int(r["correct_x"]),
                int(r["disagreements"]),
                float(r["threshold"]),
                float(r["width"]),
            )
    return ref


def write_tables(output, check=False, dest=HERE / "results"):
    for name, rows in sorted(output.items()):
        text = io.StringIO()
        writer = csv.DictWriter(text, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    k: format(v, ".12g") if isinstance(v, (float, np.floating)) else v
                    for k, v in row.items()
                }
            )
        file = Path(dest) / (name + ".csv")
        content = text.getvalue().encode("utf-8")
        if check:
            require(
                file.read_bytes() == content, f"Stored values differ in {file.name}"
            )
        else:
            file.parent.mkdir(exist_ok=True)
            file.write_bytes(content)
        print("Verified" if check else "Wrote", file.name, len(rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Recount in memory and compare instead of writing",
    )
    args = parser.parse_args()
    info = read_ids()
    models = {}
    for model in MODELS:
        for precision in (
            ("fp32", "int8", "mixed") if model.startswith("H3") else ("fp32",)
        ):
            scores = read_scores(info, model, precision)
            choices, _, _ = fit_thresholds(scores["val"][:, 0], info["val"][1])
            models[model, precision] = (scores, choices)
    output = defaultdict(list)
    ref = references()
    for part in ("confirm", "test"):
        gates(output, part, info, models, ref)
        threshold_sensitivity(output, part, info, models)
        precision_comparisons(output, part, info, models)
    equal_budget(output, info, models)
    write_tables(output, args.check)


if __name__ == "__main__":
    main()
