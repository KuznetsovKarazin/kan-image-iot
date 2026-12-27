"""Recreate the frozen holdout only. Supply the newly generated directory to evaluation."""

import argparse
import csv
import hashlib
import io
import os
import ssl
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
from PIL import Image


def sha(buf):
    return hashlib.sha256(buf).hexdigest()


def encode(data, dimensions):
    with Image.open(io.BytesIO(data)) as im:
        if im.size != dimensions or im.format != "JPEG":
            raise ValueError("input dimensions or format")
        buf = io.BytesIO()
        im.convert("RGB").resize((128, 128), Image.Resampling.LANCZOS).save(buf, "JPEG")
        return buf.getvalue()


def decode(row, raw, source):
    image = encode(raw, (int(row["width"]), int(row["height"])))
    if row.get("sha256") and sha(image) != row["sha256"]:
        raise ValueError("prepared SHA-256 mismatch")
    return image, source, sha(raw)


def fetch(row, target, client, local=None):
    name = Path(row["filename"]).name
    if name != f"COCO_train2014_{int(row['coco_id']):012d}.jpg":
        raise ValueError(name)
    label = ["no_person", "person"][int(row["label"])]
    if row["filename"] != label + "/" + name:
        raise ValueError(row["filename"])
    path = target / row["filename"]
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        ready = path.read_bytes()
        if row.get("sha256") and sha(ready) != row["sha256"]:
            raise ValueError(str(path))
        return ready, "cache", row.get("source_sha256", "")
    if local is not None and (local / name).is_file():
        result = decode(row, (local / name).read_bytes(), "local")
        path.write_bytes(result[0])
        return result
    urls = (
        (
            "s3_2014",
            f"https://s3.amazonaws.com/images.cocodataset.org/train2014/{name}",
        ),
        (
            "s3_2017",
            f"https://s3.amazonaws.com/images.cocodataset.org/train2017/{name[-16:]}",
        ),
    )
    errors = []
    for attempt in range(4):
        if attempt:
            time.sleep(2 ** (attempt - 1))
        for src, url in urls:
            try:
                r = client.get(url)
                if r.status_code != 200:
                    errors.append(str(r.status_code))
                    continue
                result = decode(row, r.content, src)
                path.write_bytes(result[0])
                return result
            except (ValueError, httpx.HTTPError, OSError) as exc:
                errors.append(type(exc).__name__)
    return None, "+".join(errors), ""


def http():
    return httpx.Client(
        proxy=os.environ.get("HTTPS_PROXY"),
        verify=ssl.create_default_context(cafile=os.environ.get("SSL_CERT_FILE")),
        timeout=25,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("images", type=Path)
    ap.add_argument(
        "--manifest", type=Path, default=Path(__file__).with_name("holdout.csv")
    )
    ap.add_argument("--train2014", type=Path)
    ap.add_argument("--jobs", type=int, default=6)
    args = ap.parse_args()
    with args.manifest.open() as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 2000 or len({int(r["coco_id"]) for r in rows}) != 2000:
        raise ValueError("manifest")
    with http() as c, ThreadPoolExecutor(args.jobs) as pool:
        failures = []
        for i, (r, (buf, src, digest)) in enumerate(
            zip(
                rows,
                pool.map(lambda x: fetch(x, args.images, c, args.train2014), rows),
                strict=True,
            ),
            1,
        ):
            if buf is None:
                failures.append(r["coco_id"])
            if i % 250 == 0:
                print(i, "checked", len(failures), "missing", flush=True)
    if failures:
        raise ValueError("Missing IDs, retry or supply originals: " + str(failures))
    print("PASS: 2000 frozen JPEG hashes")


if __name__ == "__main__":
    main()
