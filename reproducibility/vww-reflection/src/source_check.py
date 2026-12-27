"""Optional comparison with archived material. Does not execute upstream code."""

import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np
from analyze import dump, record, thresholds


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scores", type=Path)
    parser.add_argument("snapshot", type=Path, help="directory vww-kos-01 in PR 6")
    parser.add_argument(
        "pilot", type=Path, help="prior VWW_KOS_02_Reflection_Pilot/probabilities.csv"
    )
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    base = args.snapshot / "predictions"
    paths = [
        base / "val_predictions.csv",
        base / "independent_test_predictions.csv",
        base / "edge_h1_predictions.csv",
        args.pilot,
    ]
    digests = [
        "2432429d9ec73dca19cce93104211cb71697738f89205f19dc78de4396f82ec1",
        "81a6503e600cad5b127243038c73d522cf60fdfe6a5cb6edc53c46451690948b",
        "478ee9a86446e121aabbacaa5ba0bbf5dc4d6468880ad74ede26bf93d1483ce6",
        "8048c171b3282ba3b377ca18d7251466fc203ef7323e1caf22d8e9356d601006",
    ]
    for path, sha in zip(paths, digests):
        if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
            raise ValueError(f"Source hash differs: {path.name}")
    val, test, edge, pilot = map(rows, paths)
    result = []
    for model in ["H1_KAN", "H1_MLP", "H3_KAN", "H3_MLP", "H3_KAN_s43", "H3_KAN_s44"]:
        name, _, seed = model.partition("_s")
        key = "p_" + name.replace("_KAN", "") + "_seed" + (seed or "42")
        vv = np.array([float(r[key]) for r in val])
        t = thresholds(vv, np.array([int(r["y_true"]) for r in val]))["val_F1"]

        def audit(source, archive, k, split="test", precision="fp32", reflected=False):
            ids, y, flag, p, q = record(
                args.scores / f"{model}_{precision}_{split}.csv", len(archive)
            )
            new = q if reflected else p
            ref = np.array([float(r[k]) for r in archive])
            if not all(
                i == int(r["coco_id"]) and j == int(r.get("label", r.get("y_true")))
                for i, j, r in zip(ids, y, archive, strict=True)
            ):
                raise ValueError("Unpaired reference data")
            result.append(
                dict(
                    model=model,
                    precision=precision,
                    reference=source,
                    orientation="R" if reflected else "x",
                    split=split,
                    n=len(ref),
                    max_abs_delta=np.max(abs(new - ref)),
                    delta_fixed=np.sum((new >= 0.5) != (ref >= 0.5)),
                    historical_t=t,
                    delta_historical_t=np.sum((new >= t) != (ref >= t)),
                    new_correct_at_historical_t=np.sum((new >= t) == y),
                    reference_correct_at_historical_t=np.sum((ref >= t) == y),
                )
            )

        audit("PR6", val, key, "val")
        audit("PR6", test, key)
        if not seed:
            audit("CPU_pilot", pilot, key)
            audit("CPU_pilot", pilot, key + "_reflected", reflected=True)
        if model == "H1_KAN":
            audit("PR6_edge", edge, "p_H1_static_int8_x86", precision="int8")
    dump(args.out, result)


if __name__ == "__main__":
    main()
