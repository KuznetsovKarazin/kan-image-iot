"""Exploratory paired BatchNorm refresh on training data, keeping all weights fixed."""

import argparse
import copy
import csv
from pathlib import Path

import torch
from infer import evaluate, norm, quantize, read
from network import load


def recalibrate(body, cal):
    body.eval()
    layers = [
        m
        for m in body.modules()
        if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)
    ]
    if not layers:
        raise ValueError("BN required")
    for layer in layers:
        layer.reset_running_stats()
        layer.momentum = None
        layer.train()
    order = torch.randperm(
        len(cal), generator=torch.Generator().manual_seed(42)
    ).numpy()
    with torch.inference_mode():
        for i in range(0, len(order), 64):
            body(norm(cal[order[i : i + 64]]))
    return body.eval()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("work", type=Path)
    ap.add_argument("manifests", type=Path)
    ap.add_argument(
        "--models", nargs="+", default=["H3_KAN", "H3_KAN_s43", "H3_KAN_s44", "H3_MLP"]
    )
    args = ap.parse_args()
    torch.manual_seed(42)
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    w = args.work
    cal = read("cal", w, args.manifests)[1]
    test = read("test", w, args.manifests)
    val = read("val", w, args.manifests)
    out = w / "generated"
    out.mkdir(exist_ok=True)
    for model in args.models:
        body, head = load(model, w / "weights")
        body = recalibrate(body, cal)
        for fmt, network in [
            ("fp32", body),
            ("int8", quantize(copy.deepcopy(body), cal)),
        ]:
            for split, (rows, px, flags) in [("test", test), ("val", val)]:
                scores = evaluate(network, head, px)
                target = out / f"{model}_BN_{fmt}_{split}.csv"
                with target.with_suffix(".tmp").open("w", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow(
                        ["image_id", "label", "p", "p_reflected", "x_is_lex_min"]
                    )
                    for row, (a, b), c in zip(rows, scores, flags):
                        writer.writerow([row["coco_id"], row["label"], a, b, c])
                target.with_suffix(".tmp").replace(target)
                print(
                    target.name,
                    sum((scores[:, 0] >= 0.5) == [int(r["label"]) for r in rows]),
                    flush=True,
                )
