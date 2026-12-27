"""Optional prepared-file duplicate audit without inference or image downloads.

From reproducibility/vww-reflection, using the same inputs as the holdout selection:
python followup/holdout/duplicates.py work work/manifests work/cal_b work/holdout work/duplicates.json

Only compare files after preprocessing. Git blob IDs refer to complete JPEG bytes,
not COCO IDs, raw originals or decoded pixel arrays. The pinned training tree
commits to all 100,000 JPEG Git blobs. For validation, IVANO-03 and the new
holdout, verify each actual JPEG against its SHA-256 manifest and calculate the
same Git blob digest locally. Multiple appearances inside the single training
split are listed separately from any cross-split matches. The two subsets A and
B are annotations on training IDs, never counted as additional data.
"""

import csv
import hashlib
import json
from argparse import ArgumentParser
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

TREES = (
    "2052e7b286622388c6256573d9660e7df350fb82",
    "77ba95ac86a8bf6e1caffed5c7046732a09f3c9e",
)
MANIFESTS = {
    "validation": (
        "445d7275b328a19327368f934816e5008d43b14b30ceb48af8b876b23de64abc",
        4830,
    ),
    "ivano03": (
        "26edcbcd3ccb9a9eb0999f9d190f12b4b85fc6bcbeced2f8f80e4152df53365c",
        4000,
    ),
    "holdout": (
        "a5787c9dd9c3faacae19adddcb76265874f77204b5199e0a141c799eddaafe53",
        2000,
    ),
}


def git(data, kind="blob"):
    return hashlib.sha1(f"{kind} {len(data)}\0".encode() + data).hexdigest()


def main():
    ap = ArgumentParser(description=__doc__)
    for field in ("work", "manifests", "cal_b", "images", "output"):
        ap.add_argument(field, type=Path)
    args = ap.parse_args()
    cohorts = {}
    for split, root in [("A", args.work), ("B", args.cal_b)]:
        with (root / "calibration.csv").open() as f:
            for row in csv.DictReader(f):
                i = int(row["coco_id"])
                if i in cohorts:
                    raise ValueError(i)
                cohorts[i] = (split, row["git_blob"])
    if Counter(x[0] for x in cohorts.values()) != {"A": 1024, "B": 1024}:
        raise ValueError("calibration")
    by = defaultdict(list)
    unique = defaultdict(set)
    ids = set()

    def collect(split, digest, i, label):
        if i in ids:
            raise ValueError(f"ID overlap: {i}")
        ids.add(i)
        if i in cohorts and (split != "train" or digest != cohorts[i][1]):
            raise ValueError(i)
        by[digest].append(
            dict(
                split=split,
                coco_id=i,
                label=label,
                calibration=cohorts[i][0] if i in cohorts else None,
            )
        )
        unique[split].add(digest)

    for label, tree in enumerate(TREES):
        data = json.loads((args.work / (tree + ".json")).read_bytes())
        raw = b"".join(
            b"100644 " + r["path"].encode() + b"\0" + bytes.fromhex(r["sha"])
            for r in data["tree"]
        )
        if git(raw, "tree") != tree or data["truncated"] or len(data["tree"]) != 50000:
            raise ValueError(tree)
        for row in data["tree"]:
            collect("train", row["sha"], int(row["path"][-16:-4]), label)
    if not cohorts.keys() <= ids:
        raise ValueError("calibration ID missing")
    for split, src, target in [
        ("validation", args.manifests / "val_manifest.csv", args.work / "val"),
        (
            "ivano03",
            args.manifests / "independent_test_manifest.csv",
            args.work / "test",
        ),
        ("holdout", Path(__file__).with_name("holdout.csv"), args.images),
    ]:
        if hashlib.sha256(src.read_bytes()).hexdigest() != MANIFESTS[split][0]:
            raise ValueError(src)
        with src.open() as f:
            rows = list(csv.DictReader(f))
        if len(rows) != MANIFESTS[split][1]:
            raise ValueError(split)
        for r in rows:
            b = (target / r["filename"]).read_bytes()
            if hashlib.sha256(b).hexdigest() != r["sha256"]:
                raise ValueError(r["filename"])
            collect(split, git(b), int(r["coco_id"]), int(r["label"]))
    groups = [
        dict(git_blob=d, records=rs) for d, rs in sorted(by.items()) if len(rs) > 1
    ]
    data = dict(
        image_ids=len(ids),
        unique_prepared_files=len(by),
        distinct_prepared_files_by_split={k: len(v) for k, v in unique.items()},
        shared_prepared_files={
            a + "_" + b: len(unique[a] & unique[b]) for a, b in combinations(unique, 2)
        },
        repeated_groups=len(groups),
        conflicting_groups=sum(
            len({r["label"] for r in g["records"]}) > 1 for g in groups
        ),
        repeated_group_members_in_A_or_B=sum(
            r["calibration"] is not None for g in groups for r in g["records"]
        ),
        groups=groups,
    )
    args.output.write_text(
        json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print({k: v for k, v in data.items() if k != "groups"})


if __name__ == "__main__":
    main()
