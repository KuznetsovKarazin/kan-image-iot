"""Rebuild the balanced training-only calibration subset. Verify pinned Git blobs."""

import argparse
import csv
import hashlib
import io
import os
import ssl
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
from PIL import Image

BASE = "https://raw.githubusercontent.com/KuznetsovKarazin/kan-image-iot/6cefe6211157227da189a5d3582bf93e7aa7d8cb/data/processed/vww_subset/"


def check(r, b):
    if "sha256" in r:
        return hashlib.sha256(b).hexdigest() == r["sha256"]
    return hashlib.sha1(f"blob {len(b)}\0".encode() + b).hexdigest() == r["git_blob"]


def fetch(row, folder, client, split):
    rel = row["filename"]
    path = folder / rel
    if path.resolve().parent not in (
        (folder / "person").resolve(),
        (folder / "no_person").resolve(),
    ):
        raise ValueError(rel)
    if path.exists():
        if check(row, path.read_bytes()):
            return True
        raise ValueError("Refusing to overwrite " + rel)
    name = path.name
    for url in (
        f"https://s3.amazonaws.com/images.cocodataset.org/{name.split('_')[1]}/{name}",
        BASE + split + "/" + rel,
    ):
        try:
            resp = client.get(url)
            if resp.status_code != 200:
                continue
            b = resp.content
            if "s3.amazonaws.com/" in url:
                fp = io.BytesIO()
                with Image.open(io.BytesIO(b)) as img:
                    img.convert("RGB").resize(
                        (128, 128), Image.Resampling.LANCZOS
                    ).save(fp, "JPEG")
                b = fp.getvalue()
            if check(row, b):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b)
                return True
        except (OSError, httpx.HTTPError):
            continue
    print("missing", rel, flush=True)
    return False


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("manifest", type=Path)
    ap.add_argument("target", type=Path)
    ap.add_argument("--split", choices=["train", "val"], default="train")
    ap.add_argument("--jobs", type=int, default=6)
    a = ap.parse_args()
    with a.manifest.open() as f:
        rows = list(csv.DictReader(f))
    with httpx.Client(
        proxy=os.environ.get("HTTPS_PROXY"),
        verify=ssl.create_default_context(cafile=os.environ.get("SSL_CERT_FILE")),
        timeout=25,
    ) as client:
        with ThreadPoolExecutor(max_workers=a.jobs) as pool:
            n = sum(pool.map(lambda row: fetch(row, a.target, client, a.split), rows))
    print(n, "of", len(rows), "verified")
    if n != len(rows):
        raise SystemExit(1)
