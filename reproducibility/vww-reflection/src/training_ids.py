"""Audit filename IDs of the pinned dataset and materialize a calibration manifest."""

import argparse
import csv
import hashlib
import json
import re
from pathlib import Path
from urllib.request import urlopen

import numpy as np

TREES = (
    "2052e7b286622388c6256573d9660e7df350fb82",
    "77ba95ac86a8bf6e1caffed5c7046732a09f3c9e",
)


def verify(rows, sha):
    raw = b"".join(
        b"100644 " + r["path"].encode() + b"\0" + bytes.fromhex(r["sha"]) for r in rows
    )
    if hashlib.sha1(f"tree {len(raw)}\0".encode() + raw).hexdigest() != sha:
        raise ValueError("Training tree mismatch")


def read_ids(path):
    with path.open() as f:
        return {int(r["coco_id"]) for r in csv.DictReader(f)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifests", type=Path)
    parser.add_argument("cache", type=Path)
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    selected = []
    train = set()
    for label, sha in enumerate(TREES):
        path = args.cache / (sha + ".json")
        if not path.exists():
            with urlopen(
                "https://api.github.com/repos/KuznetsovKarazin/kan-image-iot/git/trees/"
                + sha,
                timeout=100,
            ) as f:
                path.write_bytes(f.read())
        r = json.loads(path.read_bytes())
        rows = r["tree"]
        verify(rows, sha)
        if r["truncated"] or len(rows) != 50000:
            raise ValueError("Expected exactly 50000 images per class")
        for row in rows:
            m = re.fullmatch(r"COCO_(train|val)2014_([0-9]{12})\.jpg", row["path"])
            if not m or int(m[2]) in train:
                raise ValueError("Invalid or duplicate ID")
            train.add(int(m[2]))
        folder = ("no_person", "person")[label]
        for j in rng.choice(len(rows), size=512, replace=False):
            entry = rows[j]
            selected.append(
                [
                    folder + "/" + entry["path"],
                    entry["sha"],
                    label,
                    int(entry["path"][-16:-4]),
                ]
            )
    val = read_ids(args.manifests / "val_manifest.csv")
    test = read_ids(args.manifests / "independent_test_manifest.csv")
    audit = {
        "train": len(train),
        "val": len(val),
        "test": len(test),
        "train_val": len(train & val),
        "train_test": len(train & test),
        "val_test": len(val & test),
    }
    print(audit)
    if (
        any([train & val, train & test, val & test])
        or len(val) != 4830
        or len(test) != 4000
    ):
        raise ValueError("ID audit failed")
    (args.cache / "split_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    with (args.cache / "calibration.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(("filename", "git_blob", "label", "coco_id"))
        w.writerows(selected)


if __name__ == "__main__":
    main()
