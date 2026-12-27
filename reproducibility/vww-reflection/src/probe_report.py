"""Measure the fresh, paired MobileNet feature probe study. Reads scores only."""

import argparse
import json
from pathlib import Path

import numpy as np
from analyze import (
    canonical,
    check,
    decisions,
    dump,
    metrics,
    record,
    thresholds,
    width,
)


def summarize(src, out):
    log = json.loads((src / "training.json").read_text())
    out.mkdir(exist_ok=True, parents=True)
    records, controls, anchors, summary = [], [], {}, []
    expected = {(h, s, a) for h in ("KAN", "MLP") for s in (42, 43, 44) for a in (0, 1)}
    base = None
    for run in log:
        h, s, a = run["head"], run["seed"], run["augmentation"]
        expected.remove((h, s, a))
        name = run["name"]
        ids, y, flag, p, q = record(src / (name + ".test.csv"), 4000)
        vid, vy, vflag, v, u = record(src / (name + ".val.csv"), 4830)
        if base is None:
            base = (ids, y, flag, vid, vy, vflag)
        check(
            all(
                np.array_equal(i, j)
                for i, j in zip(base, (ids, y, flag, vid, vy, vflag))
            ),
            "Unpaired data",
        )
        check(not set(vid) & set(ids), "Validation/test overlap")
        check(
            1 + np.argmin(run["validation_BCE"]) == run["selected_epoch"],
            "Checkpoint mismatch",
        )
        for rule, t in thresholds(v, vy).items():
            key = dict(
                head=h,
                seed=s,
                aug=a,
                rule=rule,
                parameters=run["parameters"],
                epoch=run["selected_epoch"],
            )
            for row in canonical(p, q, t, y, flag):
                controls.append(dict(**key, **row))
            for policy, budgets in [
                ("margin", [0, 5, 10, 20, 30, 50, 100]),
                ("entropy", [5, 10, 20]),
                ("exact", [-1]),
            ]:
                for b in budgets:
                    w = width(v, t, policy, b) if b >= 0 else 0
                    r = metrics(p, q, y, t, policy, w, v, u, vy)
                    records.append(
                        dict(**key, policy=policy, budget_pct=b if b >= 0 else "", **r)
                    )
                    if policy == "margin" and b in (0, 10, 100):
                        x, z, g, k = decisions(p, q, t, policy, w)
                        anchors[h, s, a, rule, b] = np.vstack(
                            [x != z, x == y, (x == y) & (z == y), g]
                        )
    check(not expected, "Missing runs")
    for s in (42, 43, 44):
        for a in [0, 1]:
            check(
                len(
                    set(
                        d["schedule"]
                        for d in log
                        if d["seed"] == s and d["augmentation"] == a
                    )
                )
                == 1,
                "Mismatched schedule",
            )
        for h in ("KAN", "MLP"):
            check(
                len(set(d["init"] for d in log if d["seed"] == s and d["head"] == h))
                == 1,
                "Initialization",
            )
    for rule in ("fixed", "val_F1", "val_FPR05"):
        for h in ("KAN", "MLP"):
            for a in (0, 1):
                for b in [0, 10, 100]:
                    z = np.array([anchors[h, s, a, rule, b] for s in (42, 43, 44)])
                    vals = z.mean(2) * 100
                    row = dict(head=h, aug=a, rule=rule, budget_pct=b)
                    for j, k in enumerate(
                        ["D", "accuracy_x", "both_correct", "second_x"]
                    ):
                        row[k + "_mean_pct"] = vals[:, j].mean()
                        row[k + "_sd_pp"] = vals[:, j].std(ddof=1)
                    summary.append(row)
    contrasts = []
    for rule in ("fixed", "val_F1", "val_FPR05"):
        for name, left, right in [
            ("KAN_aug1_minus_aug0", ("KAN", 1, 0), ("KAN", 0, 0)),
            ("MLP_aug1_minus_aug0", ("MLP", 1, 0), ("MLP", 0, 0)),
            ("KAN_minus_MLP_aug1", ("KAN", 1, 0), ("MLP", 1, 0)),
            ("KAN_repeat_minus_single_aug1", ("KAN", 1, 10), ("KAN", 1, 0)),
            ("MLP_repeat_minus_single_aug1", ("MLP", 1, 10), ("MLP", 1, 0)),
        ]:

            def arm(spec):
                h, a, b = spec
                return np.stack(
                    [anchors[h, s, a, rule, b] for s in (42, 43, 44)]
                ).astype(int)

            delta = arm(left) - arm(right)
            for k, metric in enumerate(["D", "accuracy_x", "both_correct"]):
                # One vector per ID, with within-ID differences summed over seeds.
                scores = delta[:, k, :].sum(0)
                rng = np.random.default_rng(20261227)
                draws = np.zeros(20000)
                for label in [0, 1]:
                    block = scores[y == label]
                    hist = np.bincount(block + 3, minlength=7) / len(block)
                    draws += rng.multinomial(
                        len(block), hist, size=len(draws)
                    ) @ np.arange(-3, 4)
                lo, hi = np.quantile(draws * 100 / (3 * len(scores)), [0.025, 0.975])
                per_seed = delta[:, k, :].mean(1) * 100
                contrasts.append(
                    dict(
                        rule=rule,
                        contrast=name,
                        metric=metric,
                        delta_pp=per_seed.mean(),
                        sd_across_three_seeds_pp=per_seed.std(ddof=1),
                        low_pp=lo,
                        high_pp=hi,
                    )
                )
    for f, rows in [
        ("probe_metrics", records),
        ("probe_canonical", controls),
        ("probe_summary", summary),
        ("probe_contrasts", contrasts),
    ]:
        dump(out / (f + ".csv"), rows)
    print(len(log), "new fits verified,", len(records), "probe policies")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("probes", type=Path)
    ap.add_argument("output", type=Path)
    a = ap.parse_args()
    summarize(a.probes, a.output)
