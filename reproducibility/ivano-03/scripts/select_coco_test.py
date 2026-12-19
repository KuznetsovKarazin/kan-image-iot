import argparse
import json
import logging
import random
from pathlib import Path
from compare_image_ids import coco_id, flickr_id


def main() -> None:
    parser = argparse.ArgumentParser(description="Select a held-out VWW test candidate from unused COCO IDs.")
    parser.add_argument("data_root", type=Path, help="Directory containing vww and vww_subset.")
    parser.add_argument("output", type=Path, help="New JSON manifest path.")
    parser.add_argument("--per-class", type=int, default=2000)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    if args.per_class < 1:
        parser.error("--per-class must be positive")

    annotations = args.data_root / "vww" / "annotations"
    train, val = [
        json.loads((annotations / f"instances_{split}.json").read_text(encoding="utf-8"))
        for split in ("train", "val")
    ]
    images = {image["id"]: image for data in (train, val) for image in data["images"]}
    historical_ids = set()
    split_counts = {}
    for split in ("train", "val", "test"):
        paths = list((args.data_root / "vww_subset" / split).glob("*/*.jpg"))
        if not paths:
            parser.error(f"No historical JPEGs found in {split}")
        split_counts[split] = len(paths)
        for path in paths:
            image_id = coco_id(path)
            if image_id not in images:
                parser.error(f"Unknown historical image: {path}")
            historical_ids.add(image_id)

    used_photos = {flickr_id(images[image_id]["flickr_url"]) for image_id in historical_ids}
    candidates = {"no_person": [], "person": []}
    seen_photos = set()
    for annotation in sorted(train["annotations"], key=lambda row: row["image_id"]):
        image_id = annotation["image_id"]
        image = images[image_id]
        photo = flickr_id(image["flickr_url"])
        if image_id in historical_ids or photo in used_photos or photo in seen_photos:
            continue
        label = {0: "no_person", 1: "person"}[annotation["category_id"]]
        candidates[label].append({
            "coco_id": image_id,
            "flickr_id": photo,
            "label": label,
            "filename": image["file_name"],
            "coco_url": image["coco_url"],
            "flickr_url": image["flickr_url"],
        })
        seen_photos.add(photo)

    counts = {label: len(rows) for label, rows in candidates.items()}
    if min(counts.values()) < args.per_class:
        parser.error(f"Insufficient candidates for {args.per_class} per class: {counts}")
    rng = random.Random(args.seed)
    manifest = {
        "source": "vww/annotations/instances_train.json",
        "seed": args.seed,
        "per_class": args.per_class,
        "historical_split_counts": split_counts,
        "historical_unique_coco_ids": len(historical_ids),
        "candidate_counts": counts,
        "images": [image for rows in candidates.values() for image in rng.sample(rows, args.per_class)],
    }
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(manifest, output, indent=2)
        output.write("\n")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    logging.info("Candidates: %s. Selected %d per class: %s", counts, args.per_class, args.output)


if __name__ == "__main__":
    main()
