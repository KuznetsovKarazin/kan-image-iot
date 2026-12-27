"""Scalar audit of a frozen VWW reflection pilot. Python 3.9+, standard library only.

Run: python independent_check.py data/pilot.csv outputs/metrics.csv
The two files are read only. This checks decisions from scores, not model inference.
"""

import argparse
import csv
import math
from collections import Counter
from fractions import Fraction
from itertools import groupby
from pathlib import Path

MODELS = ("H1_KAN", "H1_MLP", "H3_KAN", "H3_MLP")
SIZES = {"val": 4830, "test": 4000}
BUDGETS = (0, 5, 10, 20, 30, 50, 100)
POLICIES = ("margin", "entropy")
RULES = ("fixed", "val_F1", "val_FPR05")
KEY = "model rule policy budget_pct".split()
COUNTS = (
    "second_x second_Rx correct_x correct_Rx FP_x FN_x FP_Rx FN_Rx "
    "disagreements both_correct both_wrong lost gained corrected_x new_errors_x"
).split()


def require(condition, message):
    # Keep the checks effective even with python -O.
    if not condition:
        raise ValueError(message)


def csv_rows(path, fields):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        names = reader.fieldnames or []
        require(len(names) == len(set(names)), f"{path}: duplicated column")
        require(
            set(fields).issubset(names), f"{path}: missing {set(fields) - set(names)}"
        )
        for row in reader:
            require(
                None not in row and None not in row.values(),
                f"{path}:{reader.line_num}: malformed row",
            )
            yield row


def valid_score(text):
    p = float(text)
    require(0 <= p <= 1, f"invalid prediction {text!r}")
    return p


def read_predictions(path):
    data = {m: {s: {} for s in SIZES} for m in MODELS}
    labels = {s: {} for s in SIZES}
    for r in csv_rows(path, "image_id label model split p p_reflected".split()):
        m, s, ident = r["model"], r["split"], r["image_id"]
        require(
            m in MODELS and s in SIZES and ident and ident == ident.strip(),
            f"invalid model, split or ID: {m}, {s}, {ident!r}",
        )
        require(r["label"] in ("0", "1"), f"{ident}: invalid binary label")
        y = int(r["label"])
        require(ident not in data[m][s], f"{m}, {s}: duplicate ID {ident}")
        require(labels[s].setdefault(ident, y) == y, f"{ident}: label mismatch")
        if s == "val":
            require(
                r["p_reflected"] == "",
                f"{ident}: unexpected reflected validation score",
            )
            q = None
        else:
            q = valid_score(r["p_reflected"])
        data[m][s][ident] = (y, valid_score(r["p"]), q)
    require(labels["val"].keys().isdisjoint(labels["test"]), "overlapping val/test IDs")
    for s, n in SIZES.items():
        require(
            len(labels[s]) == n and sum(labels[s].values()) == n // 2,
            f"{s}: unexpected cohort size or class balance",
        )
        for m in MODELS:
            require(data[m][s].keys() == labels[s].keys(), f"{m}, {s}: missing IDs")
    return data


def thresholds(val):
    # Compare exact F1 fractions only after including the whole tied-score block.
    ordered = sorted(((p, y) for y, p, _ in val), reverse=True)
    positives = sum(y for _, y in ordered)
    candidates = []
    tp = selected = 0
    for p, block in groupby(ordered, key=lambda pair: pair[0]):
        for _, y in block:
            tp += y
            selected += 1
        candidates.append((Fraction(2 * tp, positives + selected), p))
    _, best = max(candidates)  # Highest threshold among equal maxima.
    negatives = [p for p, y in ordered if not y]
    allowance = len(negatives) // 20
    fpr_cut = math.nextafter(negatives[allowance], math.inf)
    require(
        sum(p >= fpr_cut for p in negatives) <= allowance, "FPR cap exceeded on val"
    )
    return {"fixed": 0.5, "val_F1": best, "val_FPR05": fpr_cut}


def gate_width(val, center, budget):
    if budget == 0:
        return None  # Disabled even at distance zero.
    if budget == 100:
        return 1.0
    distances = sorted(abs(p - center) for _, p, _ in val)
    # Lower sample quantile, including all observations tied at the cutoff.
    return distances[(len(distances) - 1) * budget // 100]


def tally(test, threshold, center, width):
    count = Counter()
    limit = -1.0 if width is None else width
    for ident, (y, a, b) in test.items():
        first, mirror = a >= threshold, b >= threshold
        repeated = (a + b) / 2 >= threshold
        gx = abs(a - center) <= limit
        gr = abs(b - center) <= limit
        x = repeated if gx else first
        r = repeated if gr else mirror
        # For a discordant pair exactly one single decision differs from the
        # full mean decision. Repeating that orientation alone suffices.
        opposite_gate = gx if first != repeated else gr
        predicted_discord = (first != mirror) and not opposite_gate
        if (x != r) != predicted_discord:
            raise ValueError(f"{ident}: disagreement identity failed")
        if center == threshold:
            outer = min(abs(a - threshold), abs(b - threshold)) > limit
            if (x != r) != (first != mirror and outer):
                raise ValueError(f"{ident}: margin identity failed")
        count["second_x"] += gx
        count["second_Rx"] += gr
        count["correct_x"] += x == y
        count["correct_Rx"] += r == y
        count["FP_x"] += x and y == 0
        count["FN_x"] += not x and y == 1
        count["FP_Rx"] += r and y == 0
        count["FN_Rx"] += not r and y == 1
        count["disagreements"] += x != r
        count["both_correct"] += x == r == y
        count["both_wrong"] += x == r and x != y
        count["lost"] += x == y and r != y
        count["gained"] += x != y and r == y
        count["corrected_x"] += first != y and x == y
        count["new_errors_x"] += first == y and x != y
        count["resolved_correct"] += first != mirror and x == r == y
        count["resolved_wrong"] += first != mirror and x == r and x != y
        count["unequal_to_avg_x"] += x != repeated
        count["unequal_to_avg_Rx"] += r != repeated
    require(
        count["both_correct"] + count["both_wrong"] + count["disagreements"]
        == len(test),
        "pair partition failed",
    )
    require(
        count["lost"] + count["gained"] == count["disagreements"],
        "directional partition failed",
    )
    require(
        count["unequal_to_avg_x"] + count["unequal_to_avg_Rx"]
        == count["disagreements"],
        "full-average partition failed",
    )
    return count


def verify(inputs, metrics):
    data = read_predictions(inputs)
    reported = {}
    for r in csv_rows(metrics, KEY + ["threshold", "width"] + COUNTS):
        key = (r["model"], r["rule"], r["policy"], int(r["budget_pct"]))
        require(key not in reported, f"{key}: duplicate result")
        reported[key] = r
    n = SIZES["test"]
    checked = 0
    for m in MODELS:
        val, test = data[m]["val"].values(), data[m]["test"]
        for rule, t in thresholds(val).items():
            for policy in POLICIES:
                center = t if policy == "margin" else 0.5
                previous = n
                for budget in BUDGETS:
                    key = (m, rule, policy, budget)
                    require(key in reported, f"{key}: missing result")
                    row = reported.pop(key)
                    width = gate_width(val, center, budget)
                    c = tally(test, t, center, width)
                    require(
                        c["disagreements"] <= previous,
                        f"{key}: non-nested disagreements",
                    )
                    previous = c["disagreements"]
                    c["val_second"] = sum(
                        width is not None and abs(p - center) <= width
                        for _, p, _ in val
                    )
                    for field in c:
                        if field in row:
                            require(
                                int(row[field]) == c[field],
                                f"{key}, {field}: reported {row[field]}, expected {c[field]}",
                            )
                    fraction = (c["second_x"] + c["second_Rx"]) / (2 * n)
                    rates = {
                        "threshold": t,
                        "width": width,
                        "accuracy_x_pct": 100 * c["correct_x"] / n,
                        "accuracy_Rx_pct": 100 * c["correct_Rx"] / n,
                        "D_pct": 100 * c["disagreements"] / n,
                        "mean_passes_pooled": 1 + fraction,
                        "extra_pct_pooled": 100 * fraction,
                    }
                    for field, expected in rates.items():
                        if field not in row:
                            continue
                        actual = row[field]
                        if expected is None:
                            ok = actual == ""
                        elif field in ("threshold", "width"):
                            ok = float(actual) == expected
                        else:
                            ok = math.isclose(
                                float(actual), expected, rel_tol=0, abs_tol=1e-10
                            )
                        require(
                            ok,
                            f"{key}, {field}: reported {actual}, expected {expected}",
                        )
                    checked += 1
    require(not reported, f"unexpected results: {list(reported)[:3]}")
    return checked


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("metrics", type=Path)
    args = parser.parse_args()
    try:
        checked = verify(args.inputs, args.metrics)
    except (OSError, ValueError, csv.Error) as error:
        parser.exit(1, f"Verification failed: {error}\n")
    print(
        f"PASS: {checked} policies checked over {SIZES['test']} test pairs per model."
    )


if __name__ == "__main__":
    main()
