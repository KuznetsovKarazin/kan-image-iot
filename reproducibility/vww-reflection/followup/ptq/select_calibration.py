"""Generate calibration B from the two pinned, sorted training trees."""

import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from training_ids import TREES, read_ids, verify


def canonical(path):
    return path.read_text(encoding="ascii").encode("ascii")


A_SHA = "ad91433e5a93d64174caf2ba7eb473ae25d00837c5f6a1cc176ede54d0406fe8"
B_SHA = "a6b1e010ab4b7c34bb1605c6a71233561542d68f991efb770c37af28ed0ce05b"


def draw(work, manifests, target):
    a = canonical(work / "calibration.csv")
    if hashlib.sha256(a).hexdigest() != A_SHA:
        raise ValueError("Calibrator A differs from parent study")

    known = read_ids(work / "calibration.csv")
    val = read_ids(manifests / "val_manifest.csv")
    test = read_ids(manifests / "independent_test_manifest.csv")
    if (
        len(known) != 1024
        or len(val) != 4830
        or len(test) != 4000
        or len(known | val | test) != 9854
    ):
        raise ValueError("bad source sets")
    selected = []
    rng = np.random.default_rng(20261227)
    for y, sha in enumerate(TREES):
        tree = json.loads((work / (sha + ".json")).read_bytes())
        rows = tree["tree"]
        verify(rows, sha)
        eligible = [r for r in rows if int(r["path"][-16:-4]) not in known]
        if len(eligible) != 50000 - 512 or tree["truncated"]:
            raise ValueError("bad tree")
        for i in rng.choice(len(eligible), 512, replace=False):
            entry = eligible[i]
            name = entry["path"]
            selected.append(
                [
                    ("no_person", "person")[y] + "/" + name,
                    entry["sha"],
                    y,
                    int(name[-16:-4]),
                ]
            )
    ids = {r[-1] for r in selected}
    if len(ids) != 1024 or ids & (known | val | test):
        raise ValueError("calibrator overlap")
    target.mkdir(exist_ok=True, parents=True)
    with (target / "calibration.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["filename", "git_blob", "label", "coco_id"])
        writer.writerows(selected)
    if hashlib.sha256(canonical(target / "calibration.csv")).hexdigest() != B_SHA:
        raise ValueError("Calibrator B draw differs from reference")
    (target / "calibration_A.csv").write_bytes(a)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["work", "manifests", "target"]:
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    draw(args.work, args.manifests, args.target)
