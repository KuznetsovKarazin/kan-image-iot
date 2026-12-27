"""Summarize matched mixed precision runs without requiring a PyTorch installation."""

from analyze import dump, metrics, record, thresholds, width

MODELS = ["H3_KAN", "H3_KAN_s43", "H3_KAN_s44", "H3_MLP"]


def summarize(work, out):
    import numpy as np

    rows = []
    for name in MODELS:
        vid, vy, _, v, _ = record(work / "generated" / f"{name}_fp32_val.csv", 4830)
        ids, y, _, p, q = record(work / "generated" / f"{name}_fp32_test.csv", 4000)
        for fmt in ["fp32", "int8", "mixed"]:
            mid, my, _, vv, uu = record(
                work / "generated" / f"{name}_{fmt}_val.csv", 4830
            )
            testids, lab, _, a, b = record(
                work / "generated" / f"{name}_{fmt}_test.csv", 4000
            )
            if not all(
                np.array_equal(i, j)
                for i, j in [(ids, testids), (y, lab), (vid, mid), (vy, my)]
            ):
                raise ValueError("Unpaired mixed study")
            for rule, t in thresholds(v, vy).items():
                for budget in (0, 10, 100):
                    w = width(v, t, "margin", budget)
                    row = metrics(a, b, y, t, "margin", w, vv, uu, vy)
                    rows.append(
                        dict(
                            model=name,
                            format=fmt,
                            rule=rule,
                            budget_pct=budget,
                            ungated_changed_x_vs_fp32=int(np.sum((p >= t) != (a >= t))),
                            **row,
                        )
                    )
    dump(out / "mixed.csv", rows)
