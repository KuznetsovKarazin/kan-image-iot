import argparse
import json
import re
from collections import defaultdict
from pathlib import Path
from urllib.parse import urlsplit

from compare_images import comparison_report, image_files, project_path, write_report


ID_METHODS = ("coco_id", "flickr_id")


def coco_id(path: Path) -> int | None:
    match = re.fullmatch(r"COCO_(?:train|val)2014_(\d+)\.jpg", path.name)
    return int(match[1]) if match else None


def flickr_id(url: str) -> str:
    parsed = urlsplit(url)
    match = re.match(r"(\d+)_", Path(parsed.path).name)
    if not (parsed.hostname or "").endswith(".staticflickr.com") or match is None:
        raise ValueError(f"Cannot identify Flickr photo: {url}")
    return match[1]


def load_annotations(directory: Path) -> dict:
    images = {}
    for split in ("train", "val"):
        data = json.loads((directory / f"instances_{split}.json").read_text(encoding="utf-8"))
        images.update({image["id"]: image for image in data["images"]})
    return images


def compare_image_ids(left: Path, right: Path, annotations: dict,
                      method: str, limit: int | None = None) -> dict:
    if method not in ID_METHODS:
        raise ValueError(f"Unknown ID method: {method}")
    left_files, right_files = image_files(left, limit), image_files(right, limit)

    def source_id(path: Path) -> int | str | None:
        image_id = coco_id(path)
        if method == "coco_id":
            return image_id
        image = annotations.get(image_id, {})
        try:
            return flickr_id(image.get("flickr_url") or "")
        except ValueError:
            return None

    right_index = defaultdict(list)
    right_checked = 0
    for path in right_files:
        key = source_id(path)
        if key is not None:
            right_index[key].append(path)
            right_checked += 1

    matches = []
    left_checked = 0
    for path in left_files:
        key = source_id(path)
        if key is not None:
            left_checked += 1
            for right_path in right_index.get(key, ()):
                matches.append({"left": project_path(path), "right": project_path(right_path)})

    report = comparison_report(left, right, len(left_files), len(right_files), method, matches)
    report["left_checked"] = left_checked
    report["right_checked"] = right_checked
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare COCO or Flickr photo IDs across two image folders.")
    parser.add_argument("left", type=Path)
    parser.add_argument("right", type=Path)
    parser.add_argument("--method", required=True, choices=ID_METHODS)
    parser.add_argument("--annotations", type=Path)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.method == "flickr_id" and args.annotations is None:
        parser.error("--annotations is required for flickr_id")
    try:
        annotations = load_annotations(args.annotations) if args.annotations else {}
        report = compare_image_ids(args.left, args.right, annotations, args.method, args.limit)
        write_report(report, args.output)
    except (ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
