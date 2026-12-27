"""Score a fixed external sample. Use RGB bytes keyed by the frozen manifest."""

import argparse
import csv
import gzip
import hashlib
import io
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
from diagnose import variant
from infer import evaluate, quantize, read
from network import load

MODELS = ["H3_MLP", "H3_KAN", "H3_KAN_s43", "H3_KAN_s44", "H1_KAN", "H1_MLP"]


def jpeg(u):
    buf = io.BytesIO()
    Image.fromarray(u).save(buf, format="JPEG")
    buf.seek(0)
    with Image.open(buf) as im:
        return np.asarray(im.convert("RGB"))


def main(a):
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    raw = gzip.decompress((HERE / "external/manifest.csv.gz").read_bytes())
    if (a.pixels / "manifest.csv").read_bytes() != raw:
        raise ValueError("Frozen order mismatch")
    rows = list(csv.DictReader(io.StringIO(raw.decode())))
    pixels = np.load(a.pixels / "images.npy", mmap_mode="r", allow_pickle=False)
    if (
        pixels.shape != (6971, 128, 128, 3)
        or pixels.dtype != np.uint8
        or len(rows) != len(pixels)
    ):
        raise ValueError("Wrong pixels")
    for r, u in zip(rows, pixels, strict=True):
        if hashlib.sha256(u.tobytes()).hexdigest() != r["rgb_sha256"]:
            raise ValueError(r["id"])
    x = pixels.transpose(0, 3, 1, 2).copy()
    a.dest.mkdir(exist_ok=True, parents=True)
    cal = None
    for mode in a.modes:
        for name in MODELS:
            if (mode == "jpeg" and name != "H3_MLP") or (
                mode in ("int8", "mixed") and not name.startswith("H3")
            ):
                continue
            t0 = time.monotonic()
            dest = a.dest / f"{name}_{mode}.npz"
            if dest.exists():
                raise FileExistsError(dest)
            body, head = load(name, a.work / "weights")
            if mode in ("int8", "mixed") and cal is None:
                cal = read("cal", a.work, a.work)[1]
            if mode == "int8":
                body = quantize(body, cal)
            if mode == "mixed":
                body, n = variant(body, cal, "stages.2")
                if n != 32:
                    raise ValueError("quantized layer count")
            if mode == "jpeg":
                jpegs = np.empty_like(x)
                for k, u in enumerate(pixels):
                    jpegs[k] = jpeg(u).transpose(2, 0, 1)
            scores = evaluate(body, head, jpegs if mode == "jpeg" else x)
            if scores.shape != (len(rows), 2) or not np.all(
                (scores >= 0) & (scores <= 1)
            ):
                raise ValueError(name)
            np.savez_compressed(
                dest, scores=scores, manifest=np.array(hashlib.sha256(raw).hexdigest())
            )
            print(
                name,
                mode,
                len(scores),
                round(time.monotonic() - t0, 1),
                "s",
                flush=True,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("work", "pixels", "dest"):
        p.add_argument(n, type=Path)
    p.add_argument(
        "--modes",
        nargs="+",
        choices=["fp32", "jpeg", "int8", "mixed"],
        default=["fp32", "jpeg", "int8", "mixed"],
    )
    main(p.parse_args())
