"""Re-run the COCO train2014 selection, without using a model or its outputs."""

import argparse
import csv
import hashlib
import io
import json
import shutil
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import ijson
import numpy as np
from PIL import Image
from pixels import fetch, http, sha

TREES = (
    "2052e7b286622388c6256573d9660e7df350fb82",
    "77ba95ac86a8bf6e1caffed5c7046732a09f3c9e",
)
ANNHASH = "031296bbc80c45a1d1f76bf9a90ead27e94e99ec629208449507a4917a3bf009"
HASHES = {
    "val": "445d7275b328a19327368f934816e5008d43b14b30ceb48af8b876b23de64abc",
    "test": "26edcbcd3ccb9a9eb0999f9d190f12b4b85fc6bcbeced2f8f80e4152df53365c",
    "A": "8048a4463cfbe3cf52aa0a159f74be6ae85c5c0894dcc8ae21bc9e177ba23f80",
    "B": "a6b1e010ab4b7c34bb1605c6a71233561542d68f991efb770c37af28ed0ce05b",
}
LABELS = ("no_person", "person")


def require(ok, what):
    if not ok:
        raise ValueError(what)


def write(path, rows, keys=None):
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f,
            fieldnames=keys or list(rows[0]),
            extrasaction="ignore",
            lineterminator="\n",
        )
        w.writeheader()
        w.writerows(rows)


def coco(archive):
    with archive.open("rb") as f:
        require(
            hashlib.file_digest(f, "sha256").hexdigest() == ANNHASH,
            "annotation archive",
        )
    result = {}
    with zipfile.ZipFile(archive) as z:
        for split in ("train", "val"):
            fn = f"annotations/instances_{split}2014.json"
            with z.open(fn) as raw:
                for m in ijson.items(raw, "images.item", use_float=True):
                    i = m["id"]
                    flickr = m["flickr_url"].split("/")[-1].split("_")[0]
                    require(
                        i not in result
                        and m["file_name"] == f"COCO_{split}2014_{i:012d}.jpg"
                        and flickr.isnumeric(),
                        i,
                    )
                    result[i] = dict(
                        coco_id=i,
                        source_file=m["file_name"],
                        width=m["width"],
                        height=m["height"],
                        flickr_id=flickr,
                        area=0.0,
                        individual=0.0,
                        box=0.0,
                    )
            with z.open(fn) as raw:
                for m in ijson.items(raw, "annotations.item", use_float=True):
                    if m["category_id"] != 1:
                        continue
                    r = result[m["image_id"]]
                    r["area"] = max(r["area"], m["area"])
                    if not m["iscrowd"]:
                        r["individual"] = max(r["individual"], m["area"])
                    r["box"] = max(r["box"], m["bbox"][2] * m["bbox"][3])
    require(
        len(result) == len({r["flickr_id"] for r in result.values()}) == 123287,
        "COCO / Flickr uniqueness",
    )
    for r in result.values():
        cutoff = 0.005 * r["width"] * r["height"]
        r.update(
            label=int(r["area"] > cutoff),
            bbox_label=int(r["box"] > cutoff),
            individual_label=int(r["individual"] > cutoff),
        )
    return result


def git(data, kind="blob"):
    return hashlib.sha1(f"{kind} {len(data)}\0".encode() + data).hexdigest()


def fingerprints(data):
    with Image.open(io.BytesIO(data)) as im:
        require(im.size == (128, 128), "reference dimensions")
        gray = im.convert("L").resize((9, 8), Image.Resampling.LANCZOS)
        arr = np.asarray(gray)
        return [
            int.from_bytes(np.packbits(v[:, 1:] > v[:, :-1]).tobytes(), "big")
            for v in (arr, arr[:, ::-1])
        ]


class Index:
    def __init__(self):
        self.raw = {}
        self.fingers = np.zeros((225000,), dtype=np.uint64)
        self.refs = []

    def add(self, data, tag, key=None):
        i = len(self.refs)
        self.fingers[2 * i : 2 * i + 2] = fingerprints(data)
        self.refs.append(tag)
        self.raw[key or git(data)] = tag

    def match(self, data):
        if tag := self.raw.get(git(data)):
            return "same_blob", tag, 0
        pool = self.fingers[: 2 * len(self.refs)]
        best = 65
        for x in fingerprints(data):
            distances = np.bitwise_count(pool ^ np.uint64(x))
            k = int(np.argmin(distances))
            if int(distances[k]) < best:
                best = int(distances[k])
                tag = self.refs[k // 2]
        return ("dhash" if best <= 4 else ""), tag, best


def annotation_stats(rows):
    return dict(
        n=len(rows),
        box_rule_differences=sum(r["label"] != r["bbox_label"] for r in rows),
        exclude_crowd_differences=sum(
            r["label"] != r["individual_label"] for r in rows
        ),
    )


def references(args, images):
    claimed = set()
    index = Index()
    log = {}
    for y, digest in enumerate(TREES):
        tree = json.loads((args.work / (digest + ".json")).read_bytes())
        entries = tree["tree"]
        payload = b"".join(
            b"100644 " + r["path"].encode() + b"\0" + bytes.fromhex(r["sha"])
            for r in entries
        )
        require(
            not tree["truncated"]
            and len(entries) == 50000
            and git(payload, "tree") == digest,
            digest,
        )
        for e in entries:
            i = int(e["path"][-16:-4])
            r = images[i]
            require(
                i not in claimed and r["source_file"] == e["path"] and r["label"] == y,
                i,
            )
            index.raw[e["sha"]] = f"train/{i}"
            claimed.add(i)
    log["train"] = annotation_stats([images[i] for i in claimed])
    cal_ids = set()
    for name, csvpath, path in (
        ("val", args.manifests / "val_manifest.csv", args.work / "val"),
        ("test", args.manifests / "independent_test_manifest.csv", args.work / "test"),
        ("A", args.work / "calibration.csv", args.work / "cal"),
        ("B", args.cal_b / "calibration.csv", args.cal_b / "cal"),
    ):
        require(sha(csvpath.read_bytes()) == HASHES[name], csvpath)
        with csvpath.open() as f:
            known = list(csv.DictReader(f))
        current = set()
        for e in known:
            i = int(e["coco_id"])
            r = images[i]
            require(
                i not in current
                and r["label"] == int(e["label"])
                and e["filename"] == LABELS[r["label"]] + "/" + r["source_file"],
                i,
            )
            current.add(i)
            data = (path / e["filename"]).read_bytes()
            if name in ("A", "B"):
                require(
                    i in claimed and i not in cal_ids and git(data) == e["git_blob"], i
                )
                cal_ids.add(i)
            else:
                require(i not in claimed and sha(data) == e["sha256"], i)
                claimed.add(i)
            if name == "test":
                require(e["ivano03_flickr_id"] == r["flickr_id"], i)
            if name == "val":
                require("val2014" in r["source_file"], i)
            index.add(data, name + "/" + str(i))
        log[name] = annotation_stats([images[i] for i in current])
    require(
        len(claimed) == 108830 and len(cal_ids) == 2048 and len(index.refs) == 10878,
        "history",
    )
    # Complete the reference index with all 97,952 other training pixels.
    # Work directly from the pinned ZIP and verify each individual Git blob.
    prefix = "kan-image-iot-6cefe6211157227da189a5d3582bf93e7aa7d8cb/data/processed/vww_subset/train/"
    with zipfile.ZipFile(args.training_archive) as z:
        for y, digest in enumerate(TREES):
            entries = json.loads((args.work / (digest + ".json")).read_bytes())["tree"]
            for row in entries:
                i = int(row["path"][-16:-4])
                if i in cal_ids:
                    continue
                raw = z.read(prefix + LABELS[y] + "/" + row["path"])
                require(git(raw) == row["sha"], i)
                index.add(raw, f"train/{i}", row["sha"])
                if len(index.refs) % 25000 == 0:
                    print("Checked", len(index.refs), "references", flush=True)
    require(len(index.refs) == 108830, "reference pixel coverage")
    log["reference_images_dhash"] = len(index.refs)
    historical_flickr = {images[i]["flickr_id"] for i in claimed}
    pools = [[], []]
    for i, r in images.items():
        if (
            i in claimed
            or r["flickr_id"] in historical_flickr
            or "train2014" not in r["source_file"]
        ):
            continue
        order = sha(f"VWW-R2-20261227:{i}".encode("ascii"))
        pools[r["label"]].append((order, i))
    require(list(map(len, pools)) == [6729, 3254], "pool")
    selected = []
    for y, pool in enumerate(pools):
        seq = []
        for rank, (key, i) in enumerate(sorted(pool), 1):
            r = images[i]
            seq.append(
                dict(
                    coco_id=i,
                    label=y,
                    filename=LABELS[y] + "/" + r["source_file"],
                    width=r["width"],
                    height=r["height"],
                    flickr_id=r["flickr_id"],
                    rank=rank,
                )
            )
        selected.append(seq)
    return index, selected, log


def accept(args, index, pools, images, log):
    results = []
    exclusions = []
    args.out.mkdir(parents=True, exist_ok=True)
    with http() as c, ThreadPoolExecutor(args.jobs) as executor:

        def one(r):
            return fetch(r, args.cache, c, args.train2014)

        for y, pool in enumerate(pools):
            n = cursor = 0
            while n < 1000:
                todo = pool[cursor : cursor + 1000 - n]
                cursor += len(todo)
                require(todo, "exhausted candidates")
                for r, (data, src, digest) in zip(
                    todo, executor.map(one, todo), strict=True
                ):
                    i = r["coco_id"]
                    if data is None:
                        exclusions.append(
                            dict(
                                label=y,
                                rank=r["rank"],
                                coco_id=i,
                                reason="missing",
                                reference=src,
                                distance="",
                            )
                        )
                        continue
                    reason, tag, distance = index.match(data)
                    if reason:
                        exclusions.append(
                            dict(
                                label=y,
                                rank=r["rank"],
                                coco_id=i,
                                reason=reason,
                                reference=tag,
                                distance=distance,
                            )
                        )
                        continue
                    n += 1
                    index.add(data, f"new/{i}")
                    results.append(dict(**r, sha256=sha(data), min_distance=distance))
                    out = args.images / r["filename"]
                    out.parent.mkdir(exist_ok=True, parents=True)
                    if out.exists():
                        require(sha(out.read_bytes()) == sha(data), str(out))
                    else:
                        shutil.copyfile(args.cache / r["filename"], out)
                print("label", y, "screened", cursor, "retained", n, flush=True)
    require(
        len({r["coco_id"] for r in results})
        == len({r["flickr_id"] for r in results})
        == 2000,
        "IDs",
    )
    hold = [images[r["coco_id"]] for r in results]
    log["holdout"] = annotation_stats(hold)
    log.update(
        pool_by_label=list(map(len, pools)),
        min_retained_hamming=min(r["min_distance"] for r in results),
        excluded=dict(Counter(r["reason"] for r in exclusions)),
    )
    write(args.out / "holdout.csv", results)
    write(
        args.out / "sensitivity.csv",
        hold,
        [
            "coco_id",
            "label",
            "bbox_label",
            "individual_label",
            "area",
            "individual",
            "box",
            "width",
            "height",
            "source_file",
            "flickr_id",
        ],
    )
    write(
        args.out / "excluded.csv",
        exclusions,
        ["label", "rank", "coco_id", "reason", "reference", "distance"],
    )
    log["holdout_sha256"] = sha((args.out / "holdout.csv").read_bytes())
    (args.out / "audit.json").write_text(
        json.dumps(log, indent=2, sort_keys=True) + "\n"
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ["annotations", "manifests", "work", "cal_b", "cache", "images", "out"]:
        ap.add_argument(name, type=Path)
    ap.add_argument("--train2014", type=Path)
    ap.add_argument("--training-archive", required=True, type=Path)
    ap.add_argument("--jobs", type=int, default=6)
    args = ap.parse_args()
    images = coco(args.annotations)
    index, pools, log = references(args, images)
    print("Reference checks passed", log, flush=True)
    accept(args, index, pools, images, log)
    print(log, flush=True)


if __name__ == "__main__":
    main()
