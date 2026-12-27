"""Cross-check frozen labels and minival membership against the project's own VWW manifests."""

import argparse
import csv
import hashlib
import json
import zipfile
from pathlib import Path

BASE = "kan-image-iot-6cefe6211157227da189a5d3582bf93e7aa7d8cb/data/processed/vww/annotations/instances_"
EXPECTED = {
    "val": ("7430d6cf36d73796e4d4cd44ebeb1c76743c1a66777fb60cc62842d5e4fa7d0c", 5000),
    "train": (
        "a48e8f4d8302a82c31e4b199732c6048e177e325ccfc213b4c85ed09c6feaa8e",
        118287,
    ),
}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("training_archive", type=Path)
    ap.add_argument(
        "--manifest", type=Path, default=Path(__file__).with_name("holdout.csv")
    )
    args = ap.parse_args()
    with args.manifest.open() as f:
        rows = list(csv.DictReader(f))
        index = {int(r["coco_id"]): r for r in rows}
    if len(index) != 2000 or len(rows) != 2000:
        raise ValueError("holdout count")
    with zipfile.ZipFile(args.training_archive) as z:
        for split, (sha, n) in EXPECTED.items():
            blob = z.read(BASE + split + ".json")
            if hashlib.sha256(blob).hexdigest() != sha:
                raise ValueError("annotation checksum")
            source = json.loads(blob)
            ids = {m["id"]: m for m in source["images"]}
            labels = {m["image_id"]: m["category_id"] for m in source["annotations"]}
            if len(ids) != n or ids.keys() != labels.keys():
                raise ValueError("source IDs")
            if split == "val":
                if index.keys() & ids.keys() or any(
                    "val2014" not in m["file_name"] for m in ids.values()
                ):
                    raise ValueError("minival conflict")
            else:
                for i, r in index.items():
                    if (
                        labels[i] != int(r["label"])
                        or Path(r["filename"]).name != ids[i]["file_name"]
                        or r["flickr_id"]
                        != ids[i]["flickr_url"].split("/")[-1].split("_")[0]
                    ):
                        raise ValueError(i)
    print(
        "PASS: 0/5000 project minival IDs retained. All holdout labels, filenames and Flickr IDs agree with the VWW source."
    )


if __name__ == "__main__":
    main()
