import argparse
import hashlib
import json
import os
from collections import defaultdict
from pathlib import Path


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".ppm", ".bmp", ".pgm",
                    ".tif", ".tiff", ".webp"}


REPO_ROOT = Path(__file__).resolve().parents[3]


def project_path(path: Path) -> str:
    return Path(os.path.relpath(path.resolve(), REPO_ROOT)).as_posix()


def image_files(directory: Path, limit: int | None) -> list[Path]:
    if limit is not None and limit < 1:
        raise ValueError("limit must be a positive integer")
    if not directory.is_dir():
        raise ValueError(f"Directory not found: {directory}")
    return sorted(
        path for path in directory.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )[:limit]


def comparison_report(left: Path, right: Path, left_count: int, right_count: int,
                      method: str, matches: list[dict]) -> dict:
    return {
        "left_set": left.name,
        "right_set": right.name,
        "left_root": project_path(left),
        "right_root": project_path(right),
        "left_count": left_count,
        "right_count": right_count,
        "method": method,
        "match_count": len(matches),
        "matches": matches,
    }


def compare_images(left: Path, right: Path, limit: int | None = None) -> dict:
    left_files, right_files = image_files(left, limit), image_files(right, limit)
    right_by_hash = defaultdict(list)
    for path in right_files:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        right_by_hash[digest].append(path)

    matches = []
    for path in left_files:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        for right_path in right_by_hash.get(digest, ()):
            matches.append({
                "left": project_path(path),
                "right": project_path(right_path),
                "sha256": digest,
            })

    return comparison_report(left, right, len(left_files), len(right_files), "sha256", matches)


def write_report(report: dict, output: Path | None) -> None:
    content = json.dumps(report, indent=2) + "\n"
    if output is None:
        print(content, end="")
    else:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(content, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Find byte-identical images in two directories.")
    parser.add_argument("left", type=Path)
    parser.add_argument("right", type=Path)
    parser.add_argument("--limit", type=int, help="Compare the first N sorted images in each directory.")
    parser.add_argument("--output", type=Path, help="Write JSON to this file instead of stdout.")
    args = parser.parse_args()
    try:
        write_report(compare_images(args.left, args.right, args.limit), args.output)
    except (ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
