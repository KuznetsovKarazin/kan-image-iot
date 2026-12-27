"""Exploratory sensitivity of H3 to excluding one backbone stage from x86 PTQ."""

import argparse
import copy
from pathlib import Path

import numpy as np
import torch
from analyze import dump
from infer import norm, read
from network import load
from torch.ao.quantization import get_default_qconfig_mapping
from torch.ao.quantization.quantize_fx import convert_fx, prepare_fx


def variant(body, cal, stage):
    torch.backends.quantized.engine = "x86"
    mapping = get_default_qconfig_mapping("x86")
    if stage != "all":
        mapping.set_module_name(stage, None)
    mod = prepare_fx(copy.deepcopy(body), mapping, (torch.zeros(1, 3, 128, 128),))
    with torch.inference_mode():
        for i in range(0, len(cal), 64):
            mod(norm(cal[i : i + 64]))
    mod = convert_fx(mod).eval()
    quant = [
        n
        for n, m in mod.named_modules()
        if isinstance(m, (torch.ao.nn.quantized.Conv2d, torch.ao.nn.quantized.Linear))
    ]
    if stage != "all" and any(n.startswith(stage + ".") for n in quant):
        raise ValueError(f"Failed to exclude {stage}")
    return mod, len(quant)


@torch.inference_mode()
def get(body, head, pix):
    return torch.cat(
        [
            head(body(norm(pix[i : i + 64]))).double().softmax(1)[:, 1]
            for i in range(0, len(pix), 64)
        ]
    ).numpy()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("work", type=Path)
    ap.add_argument("manifests", type=Path)
    args = ap.parse_args()
    w = args.work
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    torch.manual_seed(42)
    cal = read("cal", w, args.manifests)[1]
    rows, x, _ = read("val", w, args.manifests)
    y = np.array([int(r["label"]) for r in rows])
    # Sorted, balanced subsample from validation. No test cases enter the screen.
    ix = np.concatenate([np.flatnonzero(y == k)[::6] for k in (0, 1)])
    pixels = x[ix]
    lab = y[ix]
    body, head = load("H3_KAN", w / "weights")
    ref = get(body, head, pixels)
    rows = []
    for stage in ["all", "stem", *[f"stages.{i}" for i in range(7)], "projection"]:
        cnn, n = variant(body, cal, stage)
        p = get(cnn, head, pixels)
        row = dict(
            excluded=stage if stage != "all" else "none",
            quantized_conv_linear=n,
            n=len(p),
            fp32_correct=int(np.sum((ref >= 0.5) == lab)),
            correct=int(np.sum((p >= 0.5) == lab)),
            changed=int(np.sum((p >= 0.5) != (ref >= 0.5))),
            mae=float(np.mean(abs(p - ref))),
        )
        print(row, flush=True)
        rows.append(row)
    dump(w / "ptq_screen.csv", rows)
