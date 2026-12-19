import argparse
import json
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from time import perf_counter, sleep

import requests
from PIL import Image


def download(row: dict, output: Path) -> tuple[str, int]:
    name = row["filename"]
    target = output / "raw" / name.split("_")[1] / name
    if target.is_file():
        return "reused", 0
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(".part")

    for attempt in range(3):
        delay = 2 ** attempt
        try:
            with requests.get(row["coco_url"], stream=True, timeout=(10, 30)) as response:
                retry_after = response.headers.get("Retry-After", "")
                if retry_after.isdecimal():
                    delay = max(delay, int(retry_after))
                response.raise_for_status()
                with partial.open("wb") as file:
                    for chunk in response.iter_content(chunk_size=65536):
                        file.write(chunk)
            with Image.open(partial) as image:
                image.verify()
            size = partial.stat().st_size
            partial.replace(target)
            return "downloaded", size
        except (requests.RequestException, OSError) as error:
            partial.unlink(missing_ok=True)
            response = getattr(error, "response", None)
            if response is not None and response.status_code not in (408, 429, 500, 502, 503, 504):
                raise
            if attempt == 2:
                raise
            logging.warning("COCO %s failed (%s). Retrying in %s s", row["coco_id"], error, delay)
            sleep(delay)
    raise RuntimeError("Download attempts exhausted")


def download_images(rows: list[dict], output: Path, workers: int) -> int:
    workers = min(workers, len(rows))
    logging.info("Processing %d images with %d workers", len(rows), workers)
    started = perf_counter()
    downloaded = reused = failed = total_bytes = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(download, row, output): row["coco_id"] for row in rows}
        for future in as_completed(futures):
            try:
                status, size = future.result()
            except (requests.RequestException, OSError) as error:
                failed += 1
                logging.error("COCO %s: %s", futures[future], error)
                continue
            downloaded += status == "downloaded"
            reused += status == "reused"
            total_bytes += size
    elapsed = perf_counter() - started
    logging.info(
        "Downloaded: %d | Reused: %d | Failed: %d | %.2f MiB | %.2f s | %.2f downloads/s",
        downloaded, reused, failed, total_bytes / 2**20, elapsed, downloaded / elapsed,
    )
    return failed


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark parallel COCO downloads from an IVANO-03 manifest.")
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path, help="Directory for original JPEGs.")
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    if min(args.limit, args.workers) < 1:
        parser.error("--limit and --workers must be positive")
    rows = json.loads(args.manifest.read_text(encoding="utf-8"))["images"][:args.limit]
    if not rows:
        parser.error("The manifest contains no images")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    return int(download_images(rows, args.output, args.workers) > 0)


if __name__ == "__main__":
    raise SystemExit(main())
