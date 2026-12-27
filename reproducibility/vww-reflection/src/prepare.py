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

    def resized(blob):
        data = io.BytesIO()
        with Image.open(io.BytesIO(blob), formats=("JPEG", "PNG")) as img:
            img.convert("RGB").resize((128, 128), Image.Resampling.LANCZOS).save(
                data, "JPEG"
            )
        return data.getvalue()

    digest = row["sha256"]
    output = None
    mismatch = False
    if src and src.is_file():
        local = resized(src.read_bytes())
        if sha(local) == digest:
            output = local
        else:
            mismatch = True
    if output is None and client is not None:
        import httpx

        # IVANO-03 is disjoint from the repository's historical test folder.
        # A reissued 2017 image can occur in either 2017 split. Only an exact
        # digest match after the original transformation is accepted.
        mirrors = [
            f"https://s3.amazonaws.com/images.cocodataset.org/{folder}/{name}",
            f"https://s3.us-east-1.amazonaws.com/images.cocodataset.org/{folder}/{name}",
            f"https://s3.amazonaws.com/images.cocodataset.org/train2017/{name[-16:]}",
            f"https://s3.amazonaws.com/images.cocodataset.org/val2017/{name[-16:]}",
            f"https://images.cocodataset.org/{folder}/{name}",
        ]
        for attempt in range(3):
            if attempt:
                time.sleep(2 ** (attempt - 1))
            for url in mirrors:
                try:
                    reply = client.get(url)
                    # An official .jpg URL may return PNG bytes (COCO ID 320612).
                    # Decode by content, then authenticate the prepared JPEG.
                    if reply.status_code != 200:
                        continue
                    candidate = resized(reply.content)
                except (OSError, ValueError, httpx.HTTPError):
                    continue
                if sha(candidate) == digest:
                    output = candidate
                    break
                mismatch = True
            if output is not None:
                break
    if output is None:
        return ("mismatch " if mismatch else "missing ") + rel
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f:
        f.write(output)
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
            timeout=35,
            follow_redirects=True,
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
