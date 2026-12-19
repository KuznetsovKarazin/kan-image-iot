import argparse
import json
import logging
from pathlib import Path

from PIL import Image


from download_coco_pilot import download_images
from prepare_dataset import copy_resize_images


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and resize the COCO images selected in a test manifest.")
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    rows = json.loads(args.manifest.read_text(encoding="utf-8"))["images"]
    if not rows:
        parser.error("The manifest contains no images")

    raw_root = args.output / "raw"
    image_root = args.output / "images"

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    if download_images(rows, args.output, args.workers):
        raise SystemExit("Download incomplete. Rerun with the same manifest and output directory.")

    logging.info("Resizing images to 128 × 128")
    for label in ("person", "no_person"):
        selected = [row for row in rows if row["label"] == label]
        if not selected:
            continue
        target = image_root / label
        records = [{"id": row["coco_id"], "file_name": row["filename"]} for row in selected]
        copy_resize_images({"images": records}, [row["id"] for row in records], raw_root, target, size=(128, 128))
        expected = {row["filename"] for row in selected}
        actual = {path.name for path in target.glob("*.jpg")}
        if actual != expected:
            raise ValueError(f"{label}: {len(expected - actual)} missing and {len(actual - expected)} extra images")
        for name in expected:
            with Image.open(target / name) as image:
                if image.size != (128, 128):
                    raise ValueError(f"Unexpected image size: {target / name}")
                image.verify()
        logging.info("%s: %d prepared images", label, len(actual))


if __name__ == "__main__":
    main()
