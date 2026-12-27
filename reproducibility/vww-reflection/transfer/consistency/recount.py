"""Recompute the one-pass training controls from paired probabilities, without torch."""

import argparse
import csv
import gzip
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy.special import logit
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
from analyze import dump, thresholds, width

PROBES = ("H3_MLP", "H3_KAN", "H3_KAN_s43", "H3_KAN_s44", "H1_KAN", "H1_MLP")
GROUPS = {"probes": PROBES, "fine": ("finetune",)}
PENALTIES = {"probes": (0.0, 0.01, 0.1, 1.0), "fine": (0.0, 0.1)}
DATASETS = ("train", "val", "test", "confirm", "external")


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def paired_interval(z, y):
    # z is one integer total per image, preserving both the models and views.
    gen = np.random.default_rng(20261227)
    piv = np.zeros(20000)
    for k in (0, 1):
        keys, freq = np.unique(z[y == k], return_counts=True)
        n = int(freq.sum())
        piv += gen.multinomial(n, freq / n, size=20000) @ keys
    return np.quantile(piv, [0.025, 0.975])


def sources(sample, directory):
    with np.load(directory / f"{sample}_ids.npz", allow_pickle=False) as dat:
        ids, y = dat["id"], dat["y"]
    if sample == "train":
        rows = []
        for n in ("calibration_A", "calibration"):
            with (ROOT / f"followup/ptq/results/{n}.csv").open() as f:
                rows.extend(csv.DictReader(f))
        keys = [int(r["coco_id"]) for r in rows]
        label = [int(r["label"]) for r in rows]
    elif sample == "external":
        with gzip.open(
            HERE.parent / "external/manifest.csv.gz", "rt", encoding="utf-8"
        ) as f:
            rows = list(csv.DictReader(f))
        keys = [r["id"] for r in rows]
        label = [int(r["label"]) for r in rows]
    else:
        with np.load(
            ROOT / f"followup/scores/ids_{sample}.npz", allow_pickle=False
        ) as rec:
            keys = rec["id"]
            label = rec["y"]
    require(
        len(set(ids)) == len(ids) and np.array_equal(ids, keys), "ID mismatch " + sample
    )
    require(np.array_equal(y, label) and set(y) == {0, 1}, "Label mismatch " + sample)
    return y


def scores(d, name, s, n, k):
    files = sorted(d.glob(f"{s}_{name}_*.npz"))
    # H3_KAN prefixes also match the s43 and s44 models.
    files = [f for f in files if f.stem.removeprefix(f"{s}_{name}_").isdigit()]
    require(len(files) == (n + 4499) // 4500, "Incomplete shard set")
    parts = []
    for i, fn in enumerate(files):
        require(fn.stem == f"{s}_{name}_{i * 4500:05d}", "Score order")
        with np.load(fn, allow_pickle=False) as z:
            parts.append(z["prob"])
    a = np.concatenate(parts)
    require(a.shape == (n, 2, k) and np.all((0 <= a) & (a <= 1)), "Malformed scores")
    return a


def verify_training(directory):
    rec = json.loads((directory / "fit.json").read_text())
    require(set(rec["probe"]) == set(PROBES), "Expected six frozen extractors")
    for model in PROBES:
        probes = rec["probe"][model]
        require(tuple(p["weight"] for p in probes) == PENALTIES["probes"], "Penalty")
        require(all(p["grad_inf"] < 1.0e-7 for p in probes), "Stationarity")
    a, b = rec["fine"]
    require((a["weight"], b["weight"]) == PENALTIES["fine"], "Penalty")
    require(
        a["bn"] == b["bn"] and a["initial"] == b["initial"], "Unmatched initialization"
    )
    require(len({a["initial"], a["final"], b["final"]}) == 3, "Repeated model")
    for fit in (a, b):
        require(fit["parameters"] == 98563 and len(fit["trace"]) == 3, "Fine-tuning")
    for first, second in zip(a["trace"], b["trace"], strict=True):
        require(first["order"] == second["order"], "Unequal order")


def score_diagnostics(v, y):
    """Exploratory. AUC credits ties half. Standardized gap removes logit-scale compression."""
    require(np.all((v > 0) & (v < 1)), "Infinite empirical logits")
    pos = y == 1
    npos = pos.sum()
    auc = (rankdata(v[:, 0])[pos].sum() - npos * (npos + 1) / 2) / (
        npos * (len(y) - npos)
    )
    z = logit(v)
    rms = np.sqrt(np.mean(np.square(z[:, 0] - z[:, 1])))
    return dict(auc=auc, rms_logit_change_over_sd=rms / z.std())


def outcomes(a, t, w, method):
    p, q = a.T
    avg = (p + q) / 2
    gate = np.abs(a - t) <= w
    if method == "full":
        gate[:] = True
    elif method == "single":
        gate[:] = False
    v = np.where(gate, avg[:, None], a)
    x, r = (v >= t).T
    return x, r, gate, v


def run(directory, out, skip_external=False):
    verify_training(directory)
    out.mkdir(exist_ok=True, parents=True)
    by_model, avg, contrasts = [], [], []
    datasets = DATASETS[:-1] if skip_external else DATASETS
    y = {s: sources(s, directory) for s in datasets}
    masks = {s: slice(None) for s in datasets}
    if not skip_external:
        with gzip.open(
            HERE.parent / "external/exclusions.csv.gz", "rt", encoding="utf-8"
        ) as f:
            flags = list(csv.DictReader(f))
        with np.load(directory / "external_ids.npz", allow_pickle=False) as rec:
            require(
                np.array_equal([r["id"] for r in flags], rec["id"]), "Exclusion order"
            )
        require(set(r["exclude"] for r in flags) <= {"0", "1"}, "Exclusion flag")
        masks["screened"] = np.array([r["exclude"] == "0" for r in flags])
    val = y["val"]
    for typ, models in GROUPS.items():
        weights = PENALTIES[typ]
        dev = {m: scores(directory, m, "val", len(val), len(weights)) for m in models}
        for s, keep in masks.items():
            src = "external" if s == "screened" else s
            labels = y[src][keep]
            n = len(labels)
            values = {
                m: scores(directory, m, src, len(y[src]), len(weights))[keep]
                for m in models
            }
            for rule in ("fixed", "val_F1"):
                groups = {}
                for j, lam in enumerate(weights):
                    configs = {}
                    for m in models:
                        first = dev[m][:, 0, j]
                        t = thresholds(first, val)[rule]
                        configs[m] = (t, width(first, t, "margin", 10))
                    for method in ("single", "margin10", "full"):
                        totals = np.zeros((4, n), dtype=int)
                        tmp = []
                        for m in models:
                            t, w = configs[m]
                            x, r, g, v = outcomes(values[m][:, :, j], t, w, method)
                            totals[0] += x == labels
                            totals[1] += x != r
                            totals[2] += r == labels
                            totals[3] += g.sum(axis=1)
                            row = dict(
                                sample=s,
                                group=typ,
                                model=m,
                                rule=rule,
                                penalty=lam,
                                policy=method,
                                threshold=t,
                                half_width=w,
                                n=n,
                                correct=int((x == labels).sum()),
                                correct_R=int((r == labels).sum()),
                                FP=int((x & (labels == 0)).sum()),
                                FN=int((~x & (labels == 1)).sum()),
                                D=int((x != r).sum()),
                                Q=int(g.sum()),
                                mean_abs_score_difference=float(
                                    np.abs(v[:, 0] - v[:, 1]).mean()
                                ),
                                **score_diagnostics(v, labels),
                            )
                            require(
                                row["correct"] + row["FP"] + row["FN"] == n,
                                "Raw counts",
                            )
                            by_model.append(row)
                            tmp.append(row)
                        groups[lam, method] = totals
                        scale = 100 / (n * len(models))
                        summary = dict(
                            sample=s,
                            group=typ,
                            rule=rule,
                            penalty=lam,
                            policy=method,
                            n=n,
                            model_count=len(models),
                            accuracy_pct=scale * totals[0].sum(),
                            pooled_pct=scale * (totals[0] + totals[2]).sum() / 2,
                            D_pct=scale * totals[1].sum(),
                            repeats_pct=scale * totals[3].sum() / 2,
                            FP_mean=np.mean([r["FP"] for r in tmp]),
                            FN_mean=np.mean([r["FN"] for r in tmp]),
                            mean_abs_score_difference=np.mean(
                                [r["mean_abs_score_difference"] for r in tmp]
                            ),
                            auc=np.mean([r["auc"] for r in tmp]),
                            rms_logit_change_over_sd=np.mean(
                                [r["rms_logit_change_over_sd"] for r in tmp]
                            ),
                        )
                        avg.append(summary)
                if s in ("train", "val"):
                    continue
                for baseline in ("single", "margin10"):
                    effect = groups[0.1, "single"] - groups[0.0, baseline]
                    for name, v, den in [
                        ("accuracy", effect[0], 1),
                        ("D", effect[1], 1),
                        ("pooled_accuracy", effect[0] + effect[2], 2),
                    ]:
                        lo, hi = paired_interval(v, labels)
                        scale = 100 / (den * n * len(models))
                        contrasts.append(
                            dict(
                                sample=s,
                                group=typ,
                                rule=rule,
                                reference=baseline,
                                endpoint=name,
                                pp=scale * v.sum(),
                                lo_pp=scale * lo,
                                hi_pp=scale * hi,
                            )
                        )
    dump(out / "metrics.csv", by_model)
    dump(out / "summary.csv", avg)
    dump(out / "contrasts.csv", contrasts)
    print(
        f"Consistency controls: {len(by_model)} rows, {len(avg)} summaries, {len(contrasts)} paired contrasts."
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scores", type=Path, default=HERE / "scores")
    p.add_argument("--out", type=Path, default=HERE / "results")
    p.add_argument("--check", action="store_true")
    p.add_argument("--skip-external", action="store_true")
    args = p.parse_args()
    if args.check:
        with tempfile.TemporaryDirectory() as d:
            run(args.scores, Path(d), args.skip_external)
            for f in Path(d).iterdir():
                require(
                    f.read_bytes() == (args.out / f.name).read_bytes(),
                    f"Difference in {f.name}",
                )
            print("PASS. Recounted three consistency tables.")
    else:
        run(args.scores, args.out, args.skip_external)
