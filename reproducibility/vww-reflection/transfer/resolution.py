"""Post hoc comparison of resolved discordant pairs under equal quotas at validation FPR <= 5%.

A pair is resolved only when its labels coincide at output. A second call by
itself need not resolve the pair. For unresolved pairs the mean is hypothetical.
"""

import argparse
import csv
import io
from pathlib import Path

import numpy as np

src = Path(__file__).resolve().parents[1]


def require(ok, label):
    if not ok:
        raise ValueError(label)


def table(path):
    with path.open(encoding="ascii", newline="") as stream:
        return list(csv.DictReader(stream))


def save_rows(writer, part, key, tab):
    for group, (tn, tp, fp, fn) in zip(
        ["neither", "distance_only", "entropy_only", "both"], tab, strict=True
    ):
        writer.writerow(
            (part, key, group, tn + tp + fp + fn, tn + tp, fp + fn, tn, tp, fp, fn)
        )


def recount(writer, part):
    target = src / "transfer" if part == "external" else src / "transfer/retrospective"
    ref = {
        (r["model"], r["method"]): r
        for r in table(target / "results/rankings.csv")
        if r["rule"] == "val_FPR05" and r["sample"] == part
    }
    rows = table(
        src
        / ("followup" if part == "confirm" else "transfer")
        / "results/primary_images.csv"
    )
    label = np.array([int(r["label"]) for r in rows])
    ids = np.array([r["id"] for r in rows], int if part == "confirm" else str)
    n = len(rows)
    tab = np.zeros((4, 4), int)
    for key in ["H1_KAN", "H1_MLP", "H3_KAN", "H3_KAN_s43", "H3_KAN_s44", "H3_MLP"]:
        bymodel = np.zeros((4, 4), int)
        data = np.load(src / "data" / (key + "_fp32.npz"))
        tr = data["val_scores"][:, 0][data["val_bits"] // 2 == 0]
        t = np.nextafter(sorted(tr)[-121], np.inf)
        s = np.load(
            src
            / ("followup" if part == "confirm" else "transfer")
            / "scores"
            / (key + "_fp32.npz")
        )
        x = s["confirm" if part == "confirm" else "scores"].T
        if part == "confirm":
            require(np.array_equal(s["confirm_id"].astype(int), ids), "COCO order")
        else:
            require(
                s["manifest"].item()
                == "049d6b93a6f0b5f9cc63274bfed522bced9d7bd912993219ca4a9fb41e6124ea",
                "Wake order",
            )
        s.close()
        data.close()
        z = x >= t
        mean = x.mean(axis=0) >= t
        which = np.zeros(n, dtype=int)
        for bit, c in [(1, t), (2, 0.5)]:
            order = np.lexsort((np.arange(2 * n), np.tile(ids, 2), abs(x.ravel() - c)))
            ask = np.zeros(2 * n, bool)
            ask[order[: n // 5]] = True
            s = np.where(ask.reshape(2, n), mean, z)
            row = ref[key, "margin" if bit == 1 else "entropy"]
            require((s[0] != s[1]).sum() == int(row["D"]), "Residual disagreements")
            require(
                (s == label).sum() == int(row["correct_both_views_total"]), "Accuracy"
            )
            require(((s == 1) & (label == 0)).sum() == int(row["FP_total"]), "FP")
            require(((s == 0) & (label == 1)).sum() == int(row["FN_total"]), "FN")
            which += (s[0] == s[1]) * bit
        for i in range(n):
            if z[0, i] != z[1, i]:
                bymodel[which[i], int(mean[i] != label[i]) * 2 + int(label[i])] += 1
        tab += bymodel
        save_rows(writer, part, key, bymodel)
    save_rows(writer, part, "all_six", tab)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(
        "sample model resolved_by pairs mean_correct mean_wrong TN TP FP FN".split()
    )
    for sample in ["confirm", "external"]:
        recount(writer, sample)
    target = src / "transfer/results/resolution.csv"
    data = buf.getvalue().encode("ascii")
    if args.check:
        require(target.read_bytes() == data, "Resolution table mismatch")
    else:
        target.write_bytes(data)
    print("Verified paired resolutions against both quota tables.")
