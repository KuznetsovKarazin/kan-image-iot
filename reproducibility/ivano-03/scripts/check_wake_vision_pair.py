import argparse
import csv
import io
import logging
from pathlib import Path
from tempfile import TemporaryDirectory

import imagehash
import numpy as np
import pdqhash
import requests
from PIL import Image

from check_coco_preprocessing import sha256
from compare_image_ids import coco_id, flickr_id, load_annotations
from compare_images import project_path, write_report
from prepare_dataset import copy_resize_images


DATASET = "Harvard-Edge/Wake-Vision"
ROWS_URL = "https://datasets-server.huggingface.co/rows"
OVERLAP_CSV = "https://storage.googleapis.com/openimages/v6/OID_COCO_overlaps.csv"
OPEN_IMAGES_METADATA = "https://storage.googleapis.com/openimages/2018_04/test/test-images-with-rotation.csv"
# Verified against OriginalURL in the official Open Images test metadata.
OPEN_IMAGES_ID = "391aabcdfa296b0f"
OPEN_IMAGES_ORIGINAL_URL = "https://c8.staticflickr.com/4/3768/9375591809_442dd52925_o.jpg"
ROW_INDEX = 248
WAKE_FILENAME = "9375591809_442dd52925_o.jpg"
COCO_FILENAME = "COCO_train2014_000000177470.jpg"


def fetch(url: str, **kwargs) -> requests.Response:
    response = requests.get(url, timeout=30, **kwargs)
    response.raise_for_status()
    return response


def compare_pair(resized: Path, historical: Path, expected: str, annotations: dict, csv_rows: list) -> dict:
    historical_id = coco_id(historical)
    historical_flickr = flickr_id(annotations[historical_id]["flickr_url"])
    wake_flickr = WAKE_FILENAME.split("_", 1)[0]
    csv_matches = [row for row in csv_rows if row["coco_id"] == str(historical_id)]
    csv_match = any(row["open_images_id"] == OPEN_IMAGES_ID for row in csv_matches)
    left_hash, right_hash = map(sha256, (resized, historical))
    with Image.open(resized) as left, Image.open(historical) as right:
        left_phash, right_phash = imagehash.phash(left), imagehash.phash(right)
        left_pdq, left_quality = pdqhash.compute(np.asarray(left.convert("RGB")))
        right_pdq, right_quality = pdqhash.compute(np.asarray(right.convert("RGB")))

    checks = {
        "coco_id": {"status": "unavailable", "left": None, "right": historical_id},
        "flickr_id": {"status": "match" if wake_flickr == historical_flickr else "different",
                      "left": wake_flickr, "right": historical_flickr},
        "sha256": {"status": "match" if left_hash == right_hash else "different",
                   "left": left_hash, "right": right_hash},
        "open_images_coco_csv": {"status": "match" if csv_match else "no_csv_match",
                                 "url": OVERLAP_CSV, "rows": csv_matches},
        "phash": {"status": "distance_only", "distance": int(left_phash - right_phash), "bits": 64},
        "pdq": {"status": "distance_only", "distance": int(np.count_nonzero(left_pdq != right_pdq)),
                "bits": 256, "left_quality": int(left_quality), "right_quality": int(right_quality)},
    }
    matched_by = [method for method, check in checks.items() if check["status"] == "match"]
    return {"expected": expected, "left": WAKE_FILENAME, "right": project_path(historical),
            "matched_by": matched_by, "checks": checks}



def prepare_wake_image(work: Path) -> tuple[Path, str]:
    logging.info("Downloading Wake Vision test row %d", ROW_INDEX)
    rows = fetch(ROWS_URL, params={
        "dataset": DATASET, "config": "default", "split": "test", "offset": ROW_INDEX, "length": 1,
    }).json()["rows"]
    if len(rows) != 1 or rows[0]["row"]["filename"] != WAKE_FILENAME:
        raise ValueError(f"Expected Wake Vision test row {ROW_INDEX} to contain {WAKE_FILENAME}")
    row = rows[0]["row"]
    if row["filename"] != OPEN_IMAGES_ORIGINAL_URL.rsplit("/", 1)[-1]:
        raise ValueError("The Wake Vision filename differs from the Open Images metadata")
    # Use the filename shape required by the shared COCO preprocessor.
    source = work / "raw/train2014" / COCO_FILENAME
    source.parent.mkdir(parents=True)
    source.write_bytes(fetch(row["image"]["src"]).content)
    resized_dir = work / "resized"
    image = {"id": coco_id(source), "file_name": source.name}
    copy_resize_images({"images": [image]}, [image["id"]], work / "raw", resized_dir, size=(128, 128))
    return resized_dir / source.name, sha256(source)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare one Wake Vision photo with two historical COCO controls.")
    parser.add_argument("output", type=Path, help="Path of the JSON report.")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

    data = Path("data/processed")
    historical = data / "vww_subset/train"
    controls = {
        "same_photo": historical / "person" / COCO_FILENAME,
        "different_photo": historical / "no_person/COCO_train2014_000000000009.jpg",
    }
    annotations = load_annotations(data / "vww/annotations")
    logging.info("Reading the official Open Images overlap CSV")
    reader = csv.DictReader(io.StringIO(fetch(OVERLAP_CSV).text))
    csv_rows = [{"line": reader.line_num, **entry} for entry in reader]

    with TemporaryDirectory() as temp:
        resized, original_hash = prepare_wake_image(Path(temp))
        comparisons = []
        for expected, reference in controls.items():
            logging.info("Comparing %s with %s (%s)", WAKE_FILENAME, reference.name, expected)
            comparisons.append(compare_pair(resized, reference, expected, annotations, csv_rows))

    matches = [
        {key: pair[key] for key in ("left", "right", "matched_by")}
        for pair in comparisons if pair["matched_by"]
    ]
    report = {
        "left_set": "wake-vision-test", "right_set": "historical-train",
        "left_root": DATASET, "right_root": project_path(historical),
        "left_count": 1, "right_count": len(controls), "methods": list(comparisons[0]["checks"]),
        "match_count": len(matches), "matches": matches,
        "wake_vision": {"dataset": DATASET, "split": "test", "row_index": ROW_INDEX,
                        "filename": WAKE_FILENAME, "source_sha256": original_hash, "resize": [128, 128],
                        "open_images_id": OPEN_IMAGES_ID, "open_images_metadata": OPEN_IMAGES_METADATA,
                        "open_images_original_url": OPEN_IMAGES_ORIGINAL_URL},
        "comparisons": comparisons,
    }
    write_report(report, args.output)
    logging.info("Wrote %s", args.output)


if __name__ == "__main__":
    main()
