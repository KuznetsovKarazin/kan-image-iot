"""Audit the external sample against train, validation and both COCO evaluations."""

import argparse
import csv
import gzip
import hashlib
import io
import json
import sys
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image
from wake import HERE, N, check, sha, write

BASE = HERE.parents[1]
sys.path.insert(0, str(BASE / "followup/holdout"))
from select_holdout import HASHES, LABELS, TREES, coco, git

PREFIX = "kan-image-iot-6cefe6211157227da189a5d3582bf93e7aa7d8cb/data/processed/vww_subset/train/"


def dhash(im):
    check(im.size == (128, 128), "unexpected dimensions")
    gray = np.asarray(im.convert("L").resize((9, 8), Image.Resampling.LANCZOS))
    return [
        int.from_bytes(np.packbits(v[:, 1:] > v[:, :-1]).tobytes(), "big")
        for v in (gray, gray[:, ::-1])
    ]


def file_rows(args, images):
    with zipfile.ZipFile(args.training_archive) as z:
        for y, key in enumerate(TREES):
            tree = json.loads((args.work / (key + ".json")).read_bytes())
            entries = tree["tree"]
            payload = b"".join(
                b"100644 " + r["path"].encode() + b"\0" + bytes.fromhex(r["sha"])
                for r in entries
            )
            check(
                not tree["truncated"]
                and len(entries) == 50000
                and git(payload, "tree") == key,
                key,
            )
            for e in entries:
                i = int(e["path"][-16:-4])
                raw = z.read(PREFIX + LABELS[y] + "/" + e["path"])
                check(git(raw) == e["sha"] and images[i]["label"] == y, i)
                yield "train", i, raw
    for part, fn, root, digest in [
        ("val", args.manifests / "val_manifest.csv", args.work / "val", HASHES["val"]),
        (
            "ivano03",
            args.manifests / "independent_test_manifest.csv",
            args.work / "test",
            HASHES["test"],
        ),
        (
            "confirm",
            BASE / "followup/holdout/holdout.csv",
            args.holdout,
            "a5787c9dd9c3faacae19adddcb76265874f77204b5199e0a141c799eddaafe53",
        ),
    ]:
        check(sha(fn) == digest, fn)
        with fn.open() as f:
            for e in csv.DictReader(f):
                raw = (root / e["filename"]).read_bytes()
                i = int(e["coco_id"])
                check(
                    hashlib.sha256(raw).hexdigest() == e["sha256"]
                    and images[i]["label"] == int(e["label"]),
                    i,
                )
                yield part, i, raw


def references(args):
    images = coco(args.annotations)
    lookup = {r["flickr_id"]: i for i, r in images.items()}
    parts = {}
    hashes = []
    rgbs = set()
    print("COCO annotations checked", flush=True)
    for part, i, raw in file_rows(args, images):
        check(i not in parts, i)
        parts[i] = part
        with Image.open(io.BytesIO(raw)) as im:
            hashes.extend(dhash(im))
            rgbs.add(hashlib.sha256(im.convert("RGB").tobytes()).hexdigest())
        if len(parts) % 25000 == 0:
            print("Checked", len(parts), flush=True)
    check(
        Counter(parts.values())
        == dict(train=100000, val=4830, ivano03=4000, confirm=2000),
        "coverage",
    )
    return images, lookup, parts, np.array(hashes, dtype=np.uint64), rgbs


def nearest(pool, new):
    a = 65
    best = 0
    for v in new:
        dist = np.bitwise_count(pool ^ np.uint64(v))
        i = int(np.argmin(dist))
        if dist[i] < a:
            a = int(dist[i])
            best = i // 2
    return a, best


def run(args):
    with (args.external / "manifest.csv").open() as f:
        rows = list(csv.DictReader(f))
    check(
        (args.external / "manifest.csv").read_bytes()
        == gzip.decompress((HERE / "manifest.csv.gz").read_bytes()),
        "manifest",
    )
    pixels = np.load(args.external / "images.npy", allow_pickle=False, mmap_mode="r")
    check(pixels.shape == (N, 128, 128, 3) and pixels.dtype == np.uint8, "pixels")
    if args.open_images is not None:
        check(
            sha(args.open_images)
            == "de55c6b8cbda32a79f4a20f28572d54e9c49d527a4006725675764074a51a36d",
            "Open Images test",
        )
        with args.open_images.open(encoding="utf-8") as f:
            names = {e["OriginalURL"].split("/")[-1] for e in csv.DictReader(f)}
        check(all(r["filename"] in names for r in rows), "Open Images filenames")
        print("Open Images test names verified", len(rows), flush=True)
    metadata, lookup, parts, hashes, rgbs = references(args)
    previous = np.empty((2 * N,), dtype=np.uint64)
    prior = list(parts)
    kept = []
    flags = []
    details = []
    for j, r in enumerate(rows):
        check(
            hashlib.sha256(pixels[j].tobytes()).hexdigest() == r["rgb_sha256"], r["id"]
        )
        key = r["id"]
        cid = lookup.get(key)
        code = dhash(Image.fromarray(pixels[j]))
        dist, idx = nearest(hashes, code)
        within, pos = nearest(previous[: 2 * len(kept)], code) if kept else (65, 0)
        overlap = cid in parts
        drop = overlap or dist <= 4 or within <= 4
        exact = r["rgb_sha256"] in rgbs
        check(not exact or dist == 0, key)
        flags.append(
            dict(
                id=key,
                prior_flickr=int(overlap),
                near_hash=int(dist <= 4),
                within_hash=int(within <= 4),
                exclude=int(drop),
                any_coco_flickr=int(cid is not None),
                exact_rgb=int(exact),
                min_prior=dist,
                min_retained=within if kept else "",
            )
        )
        if drop or cid is not None:
            details.append(
                dict(
                    id=key,
                    label=r["label"],
                    coco_id=cid or "",
                    split=parts.get(cid, "unused" if cid is not None else ""),
                    coco_label=metadata[cid]["label"] if cid is not None else "",
                    nearest_coco_id=prior[idx] if dist <= 4 else "",
                    min_prior=dist,
                    earlier_wake_id=kept[pos] if within <= 4 else "",
                    exclude=int(drop),
                )
            )
        if not drop:
            previous[2 * len(kept) : 2 * len(kept) + 2] = code
            kept.append(key)
    counts = {
        k: sum(r[k] for r in flags)
        for k in (
            "prior_flickr",
            "near_hash",
            "within_hash",
            "exclude",
            "any_coco_flickr",
            "exact_rgb",
        )
    }
    counts["positive_kept"] = sum(
        int(r["label"]) for r, q in zip(rows, flags, strict=True) if not q["exclude"]
    )
    counts["kept"] = len(kept)
    print(json.dumps(counts), flush=True)
    write(args.external / "exclusions.csv", flags)
    write(args.external / "matches.csv", details)
    check(len(flags) == N, "missing rows")
    for name in ["exclusions.csv", "matches.csv"]:
        ref = HERE / (name + ".gz" if name == "exclusions.csv" else name)
        if ref.exists():
            expected = (
                gzip.decompress(ref.read_bytes())
                if ref.suffix == ".gz"
                else ref.read_bytes()
            )
            check((args.external / name).read_bytes() == expected, name)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in (
        "annotations",
        "training_archive",
        "manifests",
        "work",
        "holdout",
        "external",
    ):
        p.add_argument(name, type=Path)
    p.add_argument("--open-images", type=Path)
    run(p.parse_args())
