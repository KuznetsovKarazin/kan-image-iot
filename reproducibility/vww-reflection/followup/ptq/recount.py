"""Recompute the PTQ diagnostics from paired scores, with Python and NumPy only."""

import argparse
import csv
import gzip
import hashlib
import io
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MODELS = ["H3_KAN", "H3_MLP", "H3_KAN_s43", "H3_KAN_s44"]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    with np.load(path, allow_pickle=False) as file:
        return {key: file[key] for key in file}


def older(model, mode):
    return read(ROOT / "data" / f"{model}_{mode}.npz")


def align(saved, ids, y):
    require(
        np.array_equal(saved["ids"], ids) and np.array_equal(saved["y"], y),
        "incompatible IDs/labels",
    )
    for name, scores in saved.items():
        if scores.ndim != 2:
            continue
        required = 256 if name == "A_replay" else len(y)
        require(
            scores.shape == (required, 2) and np.all((scores >= 0) & (scores <= 1)),
            "invalid probabilities",
        )


def policy(scores, t, w):
    gate = abs(scores - t) <= w
    average = scores.sum(axis=1, keepdims=True) >= 2 * t
    single = scores >= t
    return {
        "single": single,
        "gate": gate,
        "selective": np.where(gate, average, single),
        "mean": np.repeat(average, 2, axis=1),
    }


def contrast(a, b, t, w):
    left = policy(a, t, w)
    right = policy(b, t, w)
    result = {
        "max_abs_delta": float(abs(a - b).max()),
        "n_directional_score_changes": int(np.sum(a != b)),
    }
    for k in left:
        diff = left[k] != right[k]
        result[k + "_x"] = int(diff[:, 0].sum())
        result[k + "_Rx"] = int(diff[:, 1].sum())
    return result


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def execution(src):
    hist = rows(src / "histograms.csv")
    with gzip.open(ROOT / "data" / "timing_raw.csv.gz", "rt") as f:
        traces = [r for r in csv.DictReader(f) if r["precision"] == "int8"]
    edges = []
    iso = []
    trace_check = []
    implicated = []
    for name in MODELS[:2]:
        old = older(name, "int8")
        fp = older(name, "fp32")
        y = old["test_bits"] // 2
        rng = np.random.default_rng(20261227)
        ix = np.concatenate(
            [rng.choice(np.flatnonzero(y == k), 128, replace=False) for k in (0, 1)]
        )
        ids = old["test_id"][ix]
        scores = old["test_scores"][ix]
        data = read(src / (name + "_execution.npz"))
        stages = read(src / (name + "_isolation.npz"))
        align(data, ids, y[ix])
        align(stages, ids, y[ix])
        (record,) = [
            r
            for r in rows(ROOT / "outputs" / "metrics.csv")
            if r["model"] == name
            and r["rule"] == "val_F1"
            and r["policy"] == "margin"
            and r["budget_pct"] == "10"
        ]
        t, w = map(float, (record["threshold"], record["width"]))
        v = fp["val_scores"][:, 0]
        require(w == np.quantile(abs(v - t), 0.1, method="lower"), "width drift")
        vy = fp["val_bits"] // 2
        order = np.argsort(-v)
        f1 = 2 * np.cumsum(vy[order]) / (vy.sum() + np.arange(1, len(v) + 1))
        valid = np.r_[v[order][:-1] != v[order][1:], True]
        require(t == v[order][valid][np.argmax(f1[valid])], "threshold drift")
        one = policy(data["c1_b64_t1"], t, w)
        three = policy(data["c3_b64_t1"], t, w)
        for j, iid in enumerate(ids):
            for m, orientation in enumerate(("x", "Rx")):
                delta = {
                    k + "_changed": int(one[k][j, m] != three[k][j, m]) for k in one
                }
                if any(delta.values()):
                    implicated.append(
                        dict(
                            model=name,
                            image_id=int(iid),
                            label=int(y[ix[j]]),
                            orientation=orientation,
                            p_3=float(data["c3_b64_t1"][j, m]),
                            p_1=float(data["c1_b64_t1"][j, m]),
                            **delta,
                        )
                    )
        for c in [1, 3]:
            for b in [1, 64]:
                for i in [1, 3]:
                    a = f"c{c}_b{b}_t{i}"
                    for axis, dev in [
                        ("calibration", f"c1_b{b}_t{i}" if c == 3 else ""),
                        ("batch", f"c{c}_b1_t{i}" if b == 64 else ""),
                        ("inference", f"c{c}_b{b}_t1" if i == 3 else ""),
                    ]:
                        if dev:
                            edges.append(
                                dict(
                                    model=name,
                                    changed=axis,
                                    base=a,
                                    alternative=dev,
                                    t=t,
                                    w=w,
                                    **contrast(data[a], data[dev], t, w),
                                )
                            )
        # Connect the controlled conditions to the parent timing trace.
        ref = policy(scores, t, w)
        timed = policy(data["c1_b1_t1"], t, w)
        old_replay = contrast(scores, data["c3_b64_t3"], t, w)
        lookup = {int(i): j for j, i in enumerate(ids)}

        def action(method, p):
            if method == "exact":
                return (p / 2 >= t) != ((p + 1) / 2 >= t)
            return method == "full" or (method == "selective" and abs(p - t) <= w)

        for method in ("single", "selective", "full", "exact"):
            logs = [r for r in traces if r["model"] == name and r["method"] == method]
            require(
                len(logs) == 768
                and len({(r["image_id"], r["repetition"]) for r in logs}) == 768,
                "trace size",
            )
            key = "mean" if method in ("full", "exact") else method
            changed = timed[key][:, 0] != ref[key][:, 0]
            diffs = []
            for row in logs:
                j = lookup[int(row["image_id"])]
                diffs.append(
                    int(changed[j]) != int(row["different_from_batch64"])
                    or int(timed[key][j, 0] == y[ix[j]]) != int(row["correct"])
                    or int(action(method, data["c1_b1_t1"][j, 0])) != int(row["repeat"])
                    or int(
                        action(method, data["c1_b1_t1"][j, 0])
                        != action(method, scores[j, 0])
                    )
                    != int(row["gate_difference"])
                )
            trace_check.append(
                dict(
                    model=name,
                    method=method,
                    distinct_images=len(ids),
                    trace_requests=len(logs),
                    trace_rows_disagreeing_with_followup=sum(map(int, diffs)),
                    unique_timing_vs_original_batch_labels=int(changed.sum()),
                    parent_b64_max_abs_delta=old_replay["max_abs_delta"],
                    parent_b64_single_x=old_replay["single_x"],
                    parent_b64_selective_x=old_replay["selective_x"],
                )
            )
        extrema = {
            threads: {
                r["module"]: (r["min_value"], r["max_value"])
                for r in hist
                if r["model"] == name and r["observation_threads"] == threads
            }
            for threads in ("1", "3")
        }
        hist1 = {
            r["module"]: r["state"]
            for r in hist
            if r["model"] == name and r["observation_threads"] == "1"
        }
        hist3 = {
            r["module"]: r["state"]
            for r in hist
            if r["model"] == name and r["observation_threads"] == "3"
        }
        require(hist1.keys() == hist3.keys() and len(hist1) > 0, "missing observer")
        for o in (1, 3):
            for vth in (1, 3):
                key = f"o{o}_v{vth}"
                diff = contrast(stages["o3_v3"], stages[key], t, w)
                iso.append(
                    dict(
                        model=name,
                        observer_threads=o,
                        conversion_threads=vth,
                        total_histograms=len(hist1),
                        histograms_changed_1_vs_3=sum(
                            hist1[k] != hist3[k] for k in hist1
                        ),
                        extrema_changed_1_vs_3=sum(
                            extrema["1"][k] != extrema["3"][k] for k in hist1
                        ),
                        observer_sha256=stages[key + "_observer"].item(),
                        body_sha256=stages[key + "_fingerprint"].item(),
                        body_matches_execution_c1=int(
                            stages[key + "_fingerprint"] == data["body1"]
                        ),
                        body_matches_execution_c3=int(
                            stages[key + "_fingerprint"] == data["body3"]
                        ),
                        max_abs_replay_same_observation=float(
                            np.max(abs(stages[key] - data[f"c{o}_b64_t1"]))
                        ),
                        **diff,
                    )
                )
    return dict(
        execution=edges,
        isolation=iso,
        trace_replay=trace_check,
        observer_changes=implicated,
    )


def metrics(scores, y):
    x, r = scores.T >= 0.5
    return dict(
        correct=int((x == y).sum()),
        accuracy_pct=int((x == y).sum()) / 40,
        FP=int((x & (y == 0)).sum()),
        FN=int((~x & (y == 1)).sum()),
        D=int((x != r).sum()),
    )


def gated(scores, y, w):
    result = policy(scores, 0.5, w)
    x, r = result["selective"].T
    a, b = result["single"].T
    g, h = result["gate"].T
    right = x == y
    before = a != b
    after = x != r
    resolved = before & ~after
    delta = np.sum(result["mean"] != result["selective"])
    require(delta == after.sum() and not (after & ~before).any(), "gate identity")
    return dict(
        width=w,
        second_x=int(g.sum()),
        second_Rx=int(h.sum()),
        pooled_repeat_pct=int(g.sum() + h.sum()) / 80,
        correct_x=int(right.sum()),
        accuracy_x_pct=int(right.sum()) / 40,
        FP=int((x & (y == 0)).sum()),
        FN=int((~x & (y == 1)).sum()),
        D_before=int(before.sum()),
        D_after=int(after.sum()),
        changed_to_correct=int((resolved & right).sum()),
        changed_to_wrong=int((resolved & ~right).sum()),
        gap_to_full_pct=int(delta) / 80,
    )


def compare(scores_a, scores_b, y):
    a, r = scores_a.T >= 0.5
    b, s = scores_b.T >= 0.5
    u = a != r
    v = b != s
    return dict(
        gained=int(np.sum((a != y) & (b == y))),
        lost=int(np.sum((a == y) & (b != y))),
        new_D=int(np.sum(~u & v)),
        removed_D=int(np.sum(u & ~v)),
    )


def intervals(pa, pb, y):
    """Fixed-weight exploratory intervals. Resample pairs within each class."""
    a, r = pa.T >= 0.5
    b, s = pb.T >= 0.5
    rng = np.random.default_rng(20261227)
    for endpoint, u, v in [
        ("accuracy_x", a == y, b == y),
        ("D", a != r, b != s),
        ("both_correct", (a == r) & (a == y), (b == s) & (b == y)),
    ]:
        delta = v.astype(int) - u.astype(int)
        sums = np.zeros(20000, dtype=int)
        for k in [0, 1]:
            z = delta[y == k]
            freq = np.bincount(z + 1, minlength=3) / len(z)
            samples = rng.multinomial(len(z), freq, size=len(sums))
            sums += samples[:, 2] - samples[:, 0]
        lo, hi = np.quantile(sums / (len(y) / 100), [0.025, 0.975])
        yield dict(
            metric=endpoint,
            delta_pp=int(delta.sum()) / (len(y) / 100),
            low_pp=lo,
            high_pp=hi,
        )


def calibration(src):
    cases = []
    effects = []
    selective = []
    ci = []
    replay = []
    for fn, sha in [
        (
            "calibration_A.csv",
            "ad91433e5a93d64174caf2ba7eb473ae25d00837c5f6a1cc176ede54d0406fe8",
        ),
        (
            "calibration.csv",
            "a6b1e010ab4b7c34bb1605c6a71233561542d68f991efb770c37af28ed0ce05b",
        ),
    ]:
        require(
            hashlib.sha256(
                (src / fn).read_text(encoding="ascii").encode("ascii")
            ).hexdigest()
            == sha,
            "calibration manifest drift",
        )
    a_ids = {int(r["coco_id"]) for r in rows(src / "calibration_A.csv")}
    manifest = rows(src / "calibration.csv")
    b_ids = {int(r["coco_id"]) for r in manifest}
    require(len(a_ids | b_ids) == 2048, "A/B ID overlap")
    require(
        len(manifest) == len(b_ids) == 1024
        and sum(int(r["label"]) for r in manifest) == 512,
        "bad B manifest",
    )
    for model in MODELS:
        scores = {}
        fp = older(model, "fp32")
        w = np.quantile(abs(fp["val_scores"][:, 0] - 0.5), 0.1, method="lower")
        baseline = fp["test_scores"]
        selective.append(
            dict(
                model=model,
                calibration="none",
                precision="fp32",
                **gated(baseline, fp["test_bits"] // 2, w),
            )
        )
        for fmt in ["int8", "mixed"]:
            a = read(src / f"{model}_{fmt}_A.npz")
            b = read(src / f"{model}_{fmt}_B.npz")
            old = older(model, fmt)
            ids = old["test_id"]
            y = old["test_bits"] // 2
            align(a, ids, y)
            align(b, ids, y)
            require(a["body_A"] == b["body_A"], "A state changed across runs")
            pos = {int(k): i for i, k in enumerate(ids)}
            rng = np.random.default_rng(20261227)
            expected = np.concatenate(
                [rng.choice(np.flatnonzero(y == k), 128, replace=False) for k in (0, 1)]
            )
            require(np.array_equal(ids[expected], b["replay"]), "A replay IDs")
            ix = [pos[int(i)] for i in b["replay"]]
            oldp = old["test_scores"]
            require(
                not (set(ids) | set(old["val_id"])) & (a_ids | b_ids),
                "overlap with test or validation sample",
            )
            require(
                len(ids) == len(set(ids)) == 4000 and int(y.sum()) == 2000,
                "bad reference split",
            )
            delta = abs(a["scores"] - oldp)
            replay.append(
                dict(
                    model=model,
                    precision=fmt,
                    converted_body_A=a["body_A"].item(),
                    converted_body_B=b["body_B"].item(),
                    A_1_vs_3_inference_max=float(delta.max()),
                    A_1_vs_3_inference_diff_labels=int(
                        np.sum((a["scores"] >= 0.5) != (oldp >= 0.5))
                    ),
                    A_1_vs_3_inference_diff_scores=int(np.sum(delta > 0)),
                    A_replay_256_max=float(abs(b["A_replay"] - a["scores"][ix]).max()),
                )
            )
            for label, record in [("A", a), ("B", b)]:
                scores[label, fmt] = record["scores"]
                selective.append(
                    dict(
                        model=model,
                        calibration=label,
                        precision=fmt,
                        **gated(record["scores"], y, w),
                    )
                )
                cases.append(
                    dict(
                        model=model,
                        calibration=label,
                        precision=fmt,
                        **metrics(record["scores"], y),
                    )
                )
            ci.extend(
                dict(model=model, contrast="B_minus_A", fixed=fmt, **r)
                for r in intervals(a["scores"], b["scores"], y)
            )
            effects.append(
                dict(
                    model=model,
                    contrast="B_minus_A",
                    fixed=fmt,
                    **compare(a["scores"], b["scores"], y),
                )
            )
        for cal in ["A", "B"]:
            ci.extend(
                dict(model=model, contrast="mixed_minus_int8", fixed=cal, **r)
                for r in intervals(scores[cal, "int8"], scores[cal, "mixed"], y)
            )
            effects.append(
                dict(
                    model=model,
                    contrast="mixed_minus_int8",
                    fixed=cal,
                    **compare(scores[cal, "int8"], scores[cal, "mixed"], y),
                )
            )
    return dict(
        calibration_summary=cases,
        effects=effects,
        calibration_replay=replay,
        intervals=ci,
        selective=selective,
    )


def verify(src, check=False, task="both"):
    results = {}
    if task != "calibration":
        results.update(execution(src))
    if task != "execution":
        results.update(calibration(src))
    for key, entries in results.items():
        dest = src / (key + ".csv")
        with io.StringIO(newline="") as f:
            fields = (
                entries[0].keys()
                if entries
                else [
                    "model",
                    "image_id",
                    "label",
                    "orientation",
                    "p_3",
                    "p_1",
                    "single_changed",
                    "gate_changed",
                    "selective_changed",
                    "mean_changed",
                ]
            )
            writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
            writer.writeheader()
            writer.writerows(entries)
            content = f.getvalue()
        if check:
            require(dest.read_text() == content, key + " table mismatch")
        else:
            dest.write_text(content, encoding="utf-8")
        print(key, len(entries), "verified" if check else "written")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", nargs="?", type=Path, default=HERE / "results")
    ap.add_argument("--check", action="store_true")
    ap.add_argument(
        "--task", choices=["execution", "calibration", "both"], default="both"
    )
    a = ap.parse_args()
    verify(a.folder, a.check, a.task)
