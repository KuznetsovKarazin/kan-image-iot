import argparse
import hashlib
import json
import logging
from pathlib import Path
from tempfile import TemporaryDirectory

from download_coco_pilot import download_images
from prepare_dataset import copy_resize_images


REPO_ROOT = Path(__file__).resolve().parents[3]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description="Reproduce one historical COCO validation JPEG with the v2b preprocessor.")
    parser.add_argument("--id", type=int, default=831, help="COCO image ID in the historical validation set.")
    parser.add_argument("--https", action="store_true", help="Use HTTPS for the same COCO image URL.")
    args = parser.parse_args()

    data_root = REPO_ROOT / "data" / "processed"
    annotations = data_root / "vww" / "annotations" / "instances_val.json"
    data = json.loads(annotations.read_text(encoding="utf-8"))
    image = next((row for row in data["images"] if row["id"] == args.id), None)
    if image is None:
        parser.error(f"COCO ID {args.id} is missing from {annotations}")
    filename = image["file_name"]
    validation = data_root / "vww_subset" / "val"
    historical = list(validation.glob(f"*/{filename}"))
    if len(historical) != 1:
        parser.error(f"Expected one historical validation copy of {filename}, found {len(historical)}")

    url = image["coco_url"]
    if args.https:
        url = url.replace("http://", "https://", 1)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    logging.info("Positive control for COCO ID %d. Expected: identical JPEG after download and resize.", args.id)
    with TemporaryDirectory() as temp:
        work = Path(temp)
        row = {"coco_id": args.id, "filename": filename, "coco_url": url}
        if download_images([row], work, workers=1):
            return 1

        output = work / "processed"
        copy_resize_images({"images": [image]}, [args.id], work / "raw", output, size=(128, 128))
        historical_hash = sha256(historical[0])
        processed_hash = sha256(output / filename)
        logging.info("Historical SHA-256: %s", historical_hash)
        logging.info("Processed SHA-256: %s", processed_hash)
        if historical_hash != processed_hash:
            logging.error("FAIL: expected identical JPEGs, but the SHA-256 hashes differ")
            return 1
        logging.info("PASS: JPEGs are identical byte for byte")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
