"""Generate new paired scores directly from verified pixels and published weights."""

import argparse
import csv
import hashlib
import os
import time
from pathlib import Path

import numpy as np
import torch
from network import WEIGHTS, load
from PIL import Image
from torch.ao.quantization import get_default_qconfig_mapping
from torch.ao.quantization.quantize_fx import convert_fx, prepare_fx


def read(split, work, man):
    src = (
        work / "calibration.csv"
        if split == "cal"
        else man / ({"test": "independent_test", "val": "val"}[split] + "_manifest.csv")
    )
    with src.open() as f:
        rows = list(csv.DictReader(f))
    size = {"test": 4000, "val": 4830, "cal": 1024}[split]
    if (
        len(rows) != size
        or len(set(r["coco_id"] for r in rows)) != size
        or sum(int(r["label"]) for r in rows) != size // 2
    ):
        raise ValueError(f"Bad manifest {split}")
    images = np.empty((size, 3, 128, 128), dtype=np.uint8)
    canonical = np.empty(size, dtype=int)
    for i, r in enumerate(rows):
        path = work / split / r["filename"]
        b = path.read_bytes()
        if split == "cal":
            ok = (
                hashlib.sha1(f"blob {len(b)}\0".encode() + b).hexdigest()
                == r["git_blob"]
            )
        else:
            ok = hashlib.sha256(b).hexdigest() == r["sha256"]
        if not ok:
            raise ValueError(f"Bad image {path}")
        with Image.open(path) as img:
            px = np.asarray(img.convert("RGB"))
            images[i] = px.transpose(2, 0, 1)
            canonical[i] = int(px.tobytes() <= px[:, ::-1, :].tobytes())
    print(split, "verified", size, flush=True)
    return rows, images, canonical


def norm(px):
    mu = torch.tensor([0.485, 0.456, 0.406]).reshape(1, 3, 1, 1)
    sigma = torch.tensor([0.229, 0.224, 0.225]).reshape(1, 3, 1, 1)
    return (torch.from_numpy(px) / 255.0 - mu) / sigma


def quantize(body, cal):
    torch.backends.quantized.engine = "x86"
    obs = prepare_fx(
        body.eval(), get_default_qconfig_mapping("x86"), (torch.zeros(1, 3, 128, 128),)
    )
    with torch.inference_mode():
        for i in range(0, len(cal), 64):
            obs(norm(cal[i : i + 64]))
    converted = convert_fx(obs).eval()
    counts = [
        sum(isinstance(m, kind) for m in converted.modules())
        for kind in (torch.ao.nn.quantized.Conv2d, torch.ao.nn.quantized.Linear)
    ]
    if not all(counts):
        raise ValueError("Quantized conv and linear layers required")
    print("quantized conv/linear counts", counts, flush=True)
    return converted


@torch.inference_mode()
def evaluate(body, head, pixels):
    results = []
    for i in range(0, len(pixels), 64):
        x = norm(pixels[i : i + 64])
        s = [
            torch.softmax(head(body(u)).double(), dim=1)[:, 1].numpy()
            for u in (x, x.flip(3))
        ]
        results.append(np.column_stack(s))
    out = np.vstack(results)
    if not np.all(np.isfinite(out)):
        raise ValueError("Non-finite score")
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("manifests", type=Path)
    parser.add_argument(
        "--splits", nargs="+", choices=["test", "val"], default=["test", "val"]
    )
    parser.add_argument(
        "--formats", nargs="+", choices=["fp32", "int8"], default=["fp32", "int8"]
    )
    parser.add_argument(
        "--models", nargs="+", choices=list(WEIGHTS), default=list(WEIGHTS)
    )
    parser.add_argument("--threads", type=int, default=3)
    args = parser.parse_args()
    torch.manual_seed(42)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    work = args.work
    dest = work / "generated"
    dest.mkdir(exist_ok=True)
    print(torch.__version__, "CPU threads", args.threads, flush=True)
    cohorts = {s: read(s, work, args.manifests) for s in args.splits}
    if "int8" in args.formats:
        cohorts["cal"] = read("cal", work, args.manifests)
    ids = [{int(r["coco_id"]) for r in rows} for rows, _, _ in cohorts.values()]
    if sum(map(len, ids)) != len(set.union(*ids)):
        raise ValueError("Cohorts overlap")
    for fmt in args.formats:
        for name in args.models:
            body, head = load(name, work / "weights")
            if fmt == "int8":
                body = quantize(body, cohorts["cal"][1])
            for split in args.splits:
                start = time.monotonic()
                rows, px, canonical = cohorts[split]
                scores = evaluate(body, head, px)
                filename = dest / f"{name}_{fmt}_{split}.csv"
                with filename.with_suffix(".tmp").open("w", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow(
                        ["image_id", "label", "p", "p_reflected", "x_is_lex_min"]
                    )
                    for r, (a, b), c in zip(rows, scores, canonical):
                        writer.writerow([r["coco_id"], r["label"], a, b, c])
                os.replace(filename.with_suffix(".tmp"), filename)
                print(
                    filename.name, round(time.monotonic() - start, 1), "s", flush=True
                )


if __name__ == "__main__":
    main()
