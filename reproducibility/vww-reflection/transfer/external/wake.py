"""Reconstruct the Wake Vision systematic test subset. No model is read."""

import argparse
import csv
import gzip
import hashlib
import io
import json
import os
import re
import shutil
import time
from collections import Counter
from pathlib import Path
from urllib.request import urlopen

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
REV = "bfa4325b0f695248c5c360ed6f83b0c9a133f093"
ROOT = f"https://huggingface.co/datasets/Harvard-Edge/Wake-Vision/resolve/{REV}/"
SHARDS = {int(k): v for k, v in json.loads((HERE / "shards.json").read_text()).items()}
N = 6971


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write(path, rows):
    s = io.StringIO(newline="")
    out = csv.DictWriter(s, fieldnames=rows[0], lineterminator="\n")
    out.writeheader()
    out.writerows(rows)
    path.write_bytes(s.getvalue().encode("ascii"))


def fetch(work, i):
    row = SHARDS[i]
    path = work / f"{i}.parquet"
    if not path.is_file():
        temp = path.with_suffix(".partial")
        for attempt in range(4):
            try:
                with (
                    urlopen(ROOT + row["path"], timeout=180) as src,
                    temp.open("wb") as dst,
                ):
                    shutil.copyfileobj(src, dst, length=1 << 20)
                check(
                    temp.stat().st_size == row["bytes"] and sha(temp) == row["sha256"],
                    row["path"],
                )
                os.replace(temp, path)
                break
            except (OSError, ValueError):
                if attempt == 3:
                    raise
                time.sleep(2**attempt)
    check(path.stat().st_size == row["bytes"] and sha(path) == row["sha256"], path)
    return path


def prepare(work):
    import pyarrow.parquet as pq

    work.mkdir(parents=True, exist_ok=True)
    records = []
    per_shard = {}
    for i in SHARDS:
        shard = pq.ParquetFile(fetch(work, i))
        cols = shard.read(columns=["filename", "person"]).to_pydict()
        size = len(cols["filename"])
        per_shard[i] = {"rows": size, "positive": sum(cols["person"])}
        print(i, per_shard[i], flush=True)
        for row, (name, y) in enumerate(
            zip(cols["filename"], cols["person"], strict=True)
        ):
            check(
                re.fullmatch(r"[0-9]+_[A-Za-z0-9_]+[.]jpg", name) and y in (0, 1), name
            )
            records.append(
                dict(id=name.split("_")[0], label=y, filename=name, shard=i, row=row)
            )
    records.sort(key=lambda r: r["id"])
    index = {(r["shard"], r["row"]): j for j, r in enumerate(records)}
    check(len(index) == len(records) == len({r["id"] for r in records}) == N, "IDs")
    check(sum(r["label"] for r in records) == 3460, "labels")
    temp = work / "temporary.npy"
    pixels = np.lib.format.open_memmap(
        temp, mode="w+", dtype="u1", shape=(N, 128, 128, 3)
    )
    formats = Counter()
    for i in SHARDS:
        shard = pq.ParquetFile(work / f"{i}.parquet")
        row = 0
        for batch in shard.iter_batches(
            batch_size=32, columns=["image", "filename", "person"]
        ):
            for item in batch.to_pylist():
                j = index[i, row]
                r = records[j]
                check(
                    item["filename"] == r["filename"] and item["person"] == r["label"],
                    (i, row),
                )
                with Image.open(io.BytesIO(item["image"]["bytes"])) as im:
                    formats[f"{im.format}/{im.mode}"] += 1
                    pixels[j] = np.asarray(
                        im.convert("RGB").resize((128, 128), Image.Resampling.LANCZOS)
                    )
                r["rgb_sha256"] = hashlib.sha256(pixels[j].tobytes()).hexdigest()
                row += 1
        check(row == per_shard[i]["rows"], i)
        print("Prepared", i, row, flush=True)
    pixels.flush()
    del pixels
    write(work / "manifest.csv", records)
    summary = dict(
        n=N,
        positive=3460,
        distribution=per_shard,
        formats=dict(formats),
        manifest_sha256=sha(work / "manifest.csv"),
        npy_sha256=sha(temp),
    )
    check(
        gzip.decompress((HERE / "manifest.csv.gz").read_bytes())
        == (work / "manifest.csv").read_bytes(),
        "Source identifiers, labels or decoded pixels differ from the frozen sample",
    )
    text = json.dumps(summary, indent=2) + "\n"
    check(
        json.loads(text) == json.loads((HERE / "sample.json").read_text()),
        "sample checksum",
    )
    print(summary, flush=True)
    (work / "sample.json").write_text(text)
    os.replace(temp, work / "images.npy")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    prepare(p.parse_args().work)
