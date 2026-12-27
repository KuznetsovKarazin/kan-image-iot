"""Reconstruct IVANO-03 test files locally. Read and verify existing 128px JPEGs first."""

import argparse
import csv
import hashlib
import io
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image


def sha(buf):
    return hashlib.sha256(buf).hexdigest()


def prepare(row, target, coco, client):
    rel = row["filename"]
    if not re.fullmatch(
        r"(?:no_person|person)/COCO_(train|val)2014_[0-9]{12}\.jpg", rel
    ):
        raise ValueError(rel)
    path = target / rel
    if path.exists():
        if sha(path.read_bytes()) == row["sha256"]:
            return "cache"
        raise ValueError("Refusing to overwrite " + rel)
    name = path.name
    folder = name.split("_")[1]
    src = coco / folder / name if coco else None
    if src and src.is_file():
        blob = src.read_bytes()
    elif client:
        blob = None
        urls = [
            f"https://s3.amazonaws.com/images.cocodataset.org/{folder}/{name}",
            f"https://s3.amazonaws.com/images.cocodataset.org/train2017/{name[-16:]}",
            f"https://images.cocodataset.org/{folder}/{name}",
        ]
        for url in urls:
            try:
                reply = client.get(url)
                if reply.status_code == 200 and reply.content[:2] == b"\xff\xd8":
                    blob = reply.content
                    break
            except Exception:
                continue
        if not blob:
            return "missing " + rel
    else:
        return "missing " + rel
    data = io.BytesIO()
    with Image.open(io.BytesIO(blob)) as img:
        img.convert("RGB").resize((128, 128), Image.Resampling.LANCZOS).save(
            data, format="JPEG"
        )
    if sha(data.getvalue()) != row["sha256"]:
        return "mismatch " + rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data.getvalue())
    return "ok"


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("manifest", type=Path)
    ap.add_argument("target", type=Path)
    ap.add_argument(
        "--coco", type=Path, help="local original train2014 and val2014 parent"
    )
    ap.add_argument(
        "--download", action="store_true", help="fetch missing inputs from COCO"
    )
    ap.add_argument("--jobs", type=int, default=6)
    args = ap.parse_args()
    client = None
    if args.download:
        import ssl

        import httpx

        client = httpx.Client(
            proxy=os.environ.get("HTTPS_PROXY"),
            verify=ssl.create_default_context(cafile=os.environ.get("SSL_CERT_FILE")),
            timeout=25,
        )
    with args.manifest.open() as f:
        rows = list(csv.DictReader(f))
    if len(set(r["filename"] for r in rows)) != len(rows):
        raise ValueError("Duplicate filenames")
    fail = 0
    start = time.monotonic()
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        for i, result in enumerate(
            pool.map(lambda row: prepare(row, args.target, args.coco, client), rows), 1
        ):
            if result not in ("cache", "ok"):
                fail += 1
                print(result, flush=True)
            if i % 200 == 0 or i == len(rows):
                print(
                    i,
                    "checked,",
                    fail,
                    "unavailable,",
                    round(time.monotonic() - start, 1),
                    "seconds",
                    flush=True,
                )
    if client:
        client.close()
    if fail:
        raise SystemExit("Incomplete dataset. Supply the missing originals locally.")
