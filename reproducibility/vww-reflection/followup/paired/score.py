"""Recompute paired CPU probabilities for archived and newly trained H3 weights."""

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from diagnose import variant
from fit import ROOT, model, sha
from infer import evaluate, norm, quantize, read
from network import load
from PIL import Image

ROOT2 = ROOT / "followup"
ARCHIVED = ("H3_MLP", "H3_KAN", "H3_KAN_s43", "H3_KAN_s44", "H1_KAN", "H1_MLP")
NEW = tuple(f"{head}_{seed}" for head in ("MLP", "KAN") for seed in range(42, 45))


def fresh(path, name):
    family, seed = name.split("_")
    net = model(int(seed), family)
    record = json.loads((path / (name + ".json")).read_text())
    net.load_state_dict(
        torch.load(path / (name + ".pt"), map_location="cpu", weights_only=True)
    )
    if sha(net.state_dict()) != record["final"]:
        raise ValueError("weight digest")
    return net[0].eval(), net[1].eval()


@torch.inference_mode()
def score_pair(body, head, pixels):
    # Use the same channels-last layout as in paired training. FP32 CPU only.
    batches = []
    for i in range(0, len(pixels), 64):
        x = norm(pixels[i : i + 64]).contiguous(memory_format=torch.channels_last)
        out = [head(body(u)).double().softmax(1)[:, 1].numpy() for u in (x, x.flip(-1))]
        batches.append(np.column_stack(out))
    return np.vstack(batches)


def holdout(path):
    rows = list(csv.DictReader((ROOT2 / "holdout/holdout.csv").open()))
    if len(rows) != 2000 or len({int(r["coco_id"]) for r in rows}) != 2000:
        raise ValueError("sample")
    x = np.empty((2000, 3, 128, 128), np.uint8)
    flags = np.empty(2000, np.uint8)
    for i, r in enumerate(rows):
        f = path / r["filename"]
        if hashlib.sha256(f.read_bytes()).hexdigest() != r["sha256"]:
            raise ValueError(f)
        with Image.open(f) as im:
            a = np.asarray(im.convert("RGB"))
        flags[i] = a.tobytes() <= a[:, ::-1].tobytes()
        x[i] = a.transpose(2, 0, 1)
    return rows, x, flags


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("manifests", type=Path)
    parser.add_argument("images", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument(
        "--mode", choices=["archived", "training", "quantized"], required=True
    )
    parser.add_argument("--models", nargs="+")
    parser.add_argument("--threads", type=int, default=3)
    args = parser.parse_args()
    args.dest.mkdir(exist_ok=True, parents=True)
    torch.manual_seed(42)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    new = args.mode == "training"
    quant = args.mode == "quantized"
    names = args.models or (NEW if new else ARCHIVED[:4] if quant else ARCHIVED)
    cohorts = {"confirm": holdout(args.images)}
    if new:
        cohorts.update({s: read(s, args.work, args.manifests) for s in ("val", "test")})
    if quant:
        cal = read("cal", args.work, args.manifests)[1]
    ids = {}
    for s, (rows, x, flags) in cohorts.items():
        ids[s] = np.array([int(r["coco_id"]) for r in rows], dtype="<i4")
        labels = np.array([int(r["label"]) for r in rows], dtype="u1")
        p = args.dest / f"ids_{s}.npz"
        if not p.exists():
            np.savez_compressed(p, id=ids[s], y=labels, first=flags.astype("u1"))
        with np.load(p, allow_pickle=False) as rec:
            if not (
                np.array_equal(ids[s], rec["id"])
                and np.array_equal(labels, rec["y"])
                and np.array_equal(flags, rec["first"])
            ):
                raise ValueError("record mismatch")
    for name in names:
        for precision in ("int8", "mixed") if quant else ("fp32",):
            p = args.dest / f"{name}_{precision}.npz"
            if p.exists():
                raise FileExistsError(p)
            body, head = (
                fresh(args.weights, name) if new else load(name, args.work / "weights")
            )
            if precision == "int8":
                body = quantize(body, cal)
            if precision == "mixed":
                body, n = variant(body, cal, "stages.2")
            results = {}
            for s, (rows, x, flags) in cohorts.items():
                results[s] = (score_pair if new else evaluate)(body, head, x)
                results[s + "_id"] = ids[s]
            np.savez_compressed(p, **results)
            print(p, [a.shape for a in results.values()], flush=True)


if __name__ == "__main__":
    main()
