"""Recompute paired metrics from fresh CPU score tables. All thresholds come from val."""

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

MODELS = ["H1_KAN", "H1_MLP", "H3_KAN", "H3_MLP", "H3_KAN_s43", "H3_KAN_s44"]
MODELS += [m + "_BN" for m in ["H3_KAN", "H3_MLP", "H3_KAN_s43", "H3_KAN_s44"]]
BUDGETS = (0, 5, 10, 20, 30, 50, 100)


def check(test, msg):
    if not test:
        raise ValueError(msg)


def dump(path, table):
    with path.open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)


def record(path, n):
    with path.open() as f:
        rows = list(csv.DictReader(f))
    ids = np.array([int(r["image_id"]) for r in rows])
    check(len(rows) == len(set(ids)) == n, "Duplicate or missing ID")
    check(
        all(r["label"] in ("0", "1") and r["x_is_lex_min"] in ("0", "1") for r in rows),
        "Bad binary data",
    )
    y = np.array([int(r["label"]) for r in rows])
    flag = np.array([bool(int(r["x_is_lex_min"])) for r in rows])
    check(y.sum() == n // 2, "Wrong balance")
    p, q = [np.array([float(r[k]) for r in rows]) for k in ["p", "p_reflected"]]
    for a in (p, q):
        check(np.all((0 <= a) & (a <= 1)), "Bad probability")
    return ids, y, flag, p, q


def thresholds(v, y):
    idx = np.argsort(-v)
    sv = v[idx]
    last = np.r_[sv[1:] != sv[:-1], True]
    f = 2 * np.cumsum(y[idx]) / (y.sum() + np.arange(1, len(y) + 1))
    f1 = sv[last][np.argmax(f[last])]
    neg = np.sort(v[y == 0])
    fpr = np.nextafter(neg[-(len(neg) // 20) - 1], np.inf)
    return dict(fixed=0.5, val_F1=f1, val_FPR05=fpr)


def width(v, t, policy, budget):
    if budget == 0:
        return -1
    if budget == 100:
        return 1
    return np.quantile(
        abs(v - (t if policy == "margin" else 0.5)), budget / 100, method="lower"
    )


def gate(p, t, policy, w):
    if policy == "exact":
        return (p / 2 >= t) != ((p + 1) / 2 >= t)
    return np.abs(p - (t if policy == "margin" else 0.5)) <= w


def decisions(p, q, t, policy, w):
    g = gate(p, t, policy, w)
    h = gate(q, t, policy, w)
    full = (p + q) / 2 >= t
    a, b = p >= t, q >= t
    x = np.where(g, full, a)
    r = np.where(h, full, b)
    check(
        np.array_equal(x != r, ((a != full) & ~g) | ((b != full) & ~h)), "Gate identity"
    )
    check(not np.any((x != full) & (r != full)), "Directional identity")
    if policy == "exact":
        check(np.array_equal(x, full) and np.array_equal(r, full), "Exact exit error")
    return x, r, g, h


def count(a):
    return int(np.count_nonzero(a))


def errors(x, y):
    return count(x & (y == 0)), count(~x & (y == 1))


def metrics(p, q, y, t, policy, w, v, u, vy):
    x, r, g, h = decisions(p, q, t, policy, w)
    vx, vr, vg, vh = decisions(v, u, t, policy, w)
    n = len(p)
    a, b = p >= t, q >= t
    full = (p + q) / 2 >= t
    d = count(x != r)
    same = x == r
    fp, fn = errors(x, y)
    fpr, fnr = errors(r, y)
    second = count(g) + count(h)
    before = count(a != b)
    c = count((a != b) & same & (x == y))
    e = count((a != b) & same & (x != y))
    check(before == d + c + e, "Inconsistent outcomes")
    check(
        count(x == y) + count(r == y) - count(a == y) - count(b == y) == c - e,
        "Pooled accuracy identity",
    )
    check(d == count(x != full) + count(r != full), "Reference disagreement identity")
    return dict(
        threshold=t,
        width=w if w >= 0 and policy != "exact" else "",
        second_x=count(g),
        second_Rx=count(h),
        extra_pct_pooled=100 * second / (2 * n),
        second_x_neg=count(g & (y == 0)),
        second_x_pos=count(g & (y == 1)),
        mean_passes_pooled=1 + second / (2 * n),
        correct_x=count(x == y),
        correct_Rx=count(r == y),
        FP_x=fp,
        FN_x=fn,
        FP_Rx=fpr,
        FN_Rx=fnr,
        accuracy_x_pct=100 * count(x == y) / n,
        accuracy_Rx_pct=100 * count(r == y) / n,
        pooled_acc_pct=100 * (count(x == y) + count(r == y)) / (2 * n),
        disagreements=d,
        D_pct=100 * d / n,
        both_correct=count(same & (x == y)),
        both_wrong=count(same & (x != y)),
        lost=count((x == y) & ~same),
        gained=count((r == y) & ~same),
        corrected_x=count((a != y) & (x == y)),
        new_errors_x=count((a == y) & (x != y)),
        resolved_correct=c,
        resolved_wrong=e,
        unequal_to_avg_x=count(x != full),
        unequal_to_avg_Rx=count(r != full),
        changed_per_repeat_pct=100 * (c + e) / second if second else "",
        random_expected_D_count=before * (1 - second / (2 * n)),
        val_second=count(vg),
        val_second_Rx=count(vh),
        val_FP_x=errors(vx, vy)[0],
        val_FN_x=errors(vx, vy)[1],
        val_FP_Rx=errors(vr, vy)[0],
        val_FN_Rx=errors(vr, vy)[1],
    )


def pair(a, b, y):
    diff = a.astype(int) - b.astype(int)
    rng = np.random.default_rng(20261227)
    boot = np.zeros(20000, dtype=int)
    for k in (0, 1):
        block = diff[y == k]
        hist = np.bincount(block + 1, minlength=3) / len(block)
        reps = rng.multinomial(len(block), hist, size=len(boot))
        boot += reps[:, 2] - reps[:, 0]
    lo, hi = np.quantile(boot * 100 / len(y), [0.025, 0.975])
    plus, minus = count(diff > 0), count(diff < 0)
    return dict(
        positive=plus,
        negative=minus,
        difference_pp=100 * (plus - minus) / len(y),
        low_pp=lo,
        high_pp=hi,
        exploratory_p=binomtest(plus, plus + minus).pvalue if plus + minus else 1.0,
    )


def canonical(p, q, t, y, flag):
    avg = (p + q) / 2 >= t
    for side, mask in [("min", flag), ("max", ~flag)]:
        chosen = np.where(mask, p, q) >= t
        fp, fn = errors(chosen, y)
        yield dict(
            side=side,
            correct=count(chosen == y),
            FP=fp,
            FN=fn,
            disagreements=0,
            delta_from_full=count(chosen != avg),
        )


def analyze(src, dest, models):
    dest.mkdir(exist_ok=True, parents=True)
    master = {}
    tables = {
        k: []
        for k in (
            "metrics",
            "all_policies",
            "controls",
            "canonical",
            "pairs",
            "precision",
            "repeat_budget",
            "split_thresholds",
        )
    }
    selected = {}
    packed = []
    for model in models:
        for fmt in ("fp32", "int8"):
            test, val = [
                record(src / f"{model}_{fmt}_{s}.csv", n)
                for s, n in [("test", 4000), ("val", 4830)]
            ]
            for split, data in [("test", test), ("val", val)]:
                ref = master.setdefault(split, data[:3])
                check(
                    all(np.array_equal(a, b) for a, b in zip(ref, data[:3])),
                    f"ID, label or flag mismatch in {model} {split}",
                )
            ids, y, flag, p, q = test
            vid, vy, _, v, u = val
            check(not set(vid) & set(ids), "Split overlap")
            local = thresholds(v, vy)
            if fmt == "fp32":
                anchors = local
                anchor_v = v
                if model in MODELS[:4]:
                    for split, cohort in [("val", val), ("test", test)]:
                        for i, j, pp, qq in zip(
                            cohort[0], cohort[1], cohort[3], cohort[4]
                        ):
                            packed.append(
                                dict(
                                    image_id=i,
                                    label=j,
                                    model=model,
                                    split=split,
                                    p=pp,
                                    p_reflected=qq if split == "test" else "",
                                )
                            )
            setups = [("frozen", anchors, anchor_v)]
            if fmt == "int8":
                setups.append(("retuned", local, v))
            for tuning, cutoffs, fit in setups:
                for rule, t in cutoffs.items():
                    key = dict(model=model, precision=fmt, tuning=tuning, rule=rule)
                    tables["split_thresholds"].append(
                        dict(
                            **key,
                            threshold=t,
                            val_neg=count(vy == 0),
                            val_false_alarms=count((v >= t) & (vy == 0)),
                            mean_abs_score_change=float(abs(p - q).mean()),
                        )
                    )
                    for row in canonical(p, q, t, y, flag):
                        tables["canonical"].append(dict(**key, **row))
                    control = metrics(p, q, y, t, "exact", 0, v, u, vy)
                    tables["controls"].append(dict(**key, **control))
                    for policy in ("margin", "entropy"):
                        for budget in BUDGETS:
                            w = width(fit, t, policy, budget)
                            res = metrics(p, q, y, t, policy, w, v, u, vy)
                            info = dict(**key, policy=policy, budget_pct=budget, **res)
                            tables["all_policies"].append(info)
                            if fmt == "fp32" and model in MODELS[:4]:
                                tables["metrics"].append(info)
                            if budget in (0, 10, 100) and (
                                budget == 10 or policy == "margin"
                            ):
                                x, r, g, h = decisions(p, q, t, policy, w)
                                arms = (x, r, x != r, x == y, (x == y) & (r == y))
                                selected[model, fmt, tuning, rule, policy, budget] = (
                                    arms
                                )
                                if budget == 10 and policy == "margin":
                                    tables["repeat_budget"].append(
                                        dict(
                                            **key,
                                            extra_x_pct=100 * g.mean(),
                                            extra_Rx_pct=100 * h.mean(),
                                            D_base=count((p >= t) != (q >= t)),
                                            D_gate=res["disagreements"],
                                            became_correct=res["resolved_correct"],
                                            became_wrong=res["resolved_wrong"],
                                            delta_correct_x=res["corrected_x"]
                                            - res["new_errors_x"],
                                            FP_x=res["FP_x"],
                                            FN_x=res["FN_x"],
                                            delta_to_full=res["unequal_to_avg_x"],
                                        )
                                    )

    def compare(title, rule, contrast, left, right):
        for i, k in enumerate(["D", "accuracy_x", "both_correct"], 2):
            row = pair(left[i], right[i], y)
            if contrast == "10_minus_single" and k in ("D", "both_correct"):
                row["exploratory_p"] = ""
            tables["pairs"].append(
                dict(model=title, rule=rule, contrast=contrast, metric=k, **row)
            )

    for model in models:
        for rule in ("fixed", "val_F1", "val_FPR05"):
            for budget in (0, 10, 100):
                f = selected[model, "fp32", "frozen", rule, "margin", budget]
                z = selected[model, "int8", "frozen", rule, "margin", budget]
                tables["precision"].append(
                    dict(
                        model=model,
                        rule=rule,
                        budget_pct=budget,
                        correct_fp32=count(f[3]),
                        correct_int8=count(z[3]),
                        switched_x=count(f[0] != z[0]),
                        switched_Rx=count(f[1] != z[1]),
                        D_fp32=count(f[2]),
                        D_int8=count(z[2]),
                        introduced=count(z[2] & ~f[2]),
                        removed=count(f[2] & ~z[2]),
                        removed_to_correct=count(f[2] & z[4]),
                        removed_to_wrong=count(f[2] & ~z[2] & ~z[4]),
                        FP_int8=errors(z[0], y)[0],
                        FN_int8=errors(z[0], y)[1],
                    )
                )
                if budget == 0:
                    compare(model, rule, "int8_minus_fp32", z, f)
            s = selected[model, "fp32", "frozen", rule, "margin", 0]
            m = selected[model, "fp32", "frozen", rule, "margin", 10]
            e = selected[model, "fp32", "frozen", rule, "entropy", 10]
            compare(model, rule, "10_minus_single", m, s)
            compare(model, rule, "margin_minus_entropy_10", m, e)
    for core in ("H1", "H3"):
        for rule in ("fixed", "val_F1", "val_FPR05"):
            a, b = [
                selected[core + "_" + head, "fp32", "frozen", rule, "margin", 0]
                for head in ("KAN", "MLP")
            ]
            compare(core, rule, "KAN_minus_MLP", a, b)
    for name, rows in tables.items():
        dump(dest / (name + ".csv"), rows)
    dump(dest / "pilot.csv", packed)
    print(
        "Analyzed",
        len(models),
        "checkpoints/settings.",
        len(tables["all_policies"]),
        "records in all_policies.csv",
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("scores", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument(
        "--original-only", action="store_true", help="skip the BN intervention"
    )
    args = ap.parse_args()
    analyze(args.scores, args.out, MODELS[:6] if args.original_only else MODELS)
