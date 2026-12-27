"""Full 1-thread A inference with calibration held at 3 threads."""

import argparse
import gc
import time
from pathlib import Path

import numpy as np
import torch
from execute import MODELS, calibrate, fingerprint, measure
from infer import read


def run(work, manifests, dest):
    torch.manual_seed(42)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    rows, pt, _ = read("test", work, manifests)
    y = np.array([int(r["label"]) for r in rows], dtype="u1")
    ids = np.array([int(r["coco_id"]) for r in rows], dtype="<i4")
    cal = read("cal", work, manifests)[1]
    for name in MODELS:
        for mode in ("int8", "mixed"):
            start = time.monotonic()
            body, head = calibrate(name, work, cal, 3, mode)
            dig = fingerprint(body)
            p = measure(body, head, pt, 64, 1)
            if fingerprint(body) != dig:
                raise ValueError("quantized state changed")
            np.savez_compressed(
                dest / (name + "_" + mode + "_A.npz"),
                ids=ids,
                y=y,
                scores=p,
                body_A=dig,
            )
            del body, head
            gc.collect()
            print(
                name,
                mode,
                "A full",
                round(time.monotonic() - start, 1),
                "s",
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["work", "manifests", "dest"]:
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    args.dest.mkdir(exist_ok=True, parents=True)
    run(args.work, args.manifests, args.dest)
