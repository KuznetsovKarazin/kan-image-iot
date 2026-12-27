"""Secondary generalization check and strict replay on 256 validation examples."""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from fit import images, model, sha
from infer import read
from score import ROOT2, fresh, score_pair


def run(a, b, manifest, dest):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    x, y, ids = images(a, b)
    y = y.numpy()
    val, px, _ = read("val", a, manifest)
    rows = []
    for seed in range(42, 45):
        logs = []
        for head in ("MLP", "KAN"):
            m = f"{head}_{seed}"
            path = ROOT2 / "checkpoints"
            r = json.loads((path / (m + ".json")).read_text())
            logs.append(r)
            init = model(seed, head)
            if (
                sha(init[0].state_dict()) != r["initial_body"]
                or sum(p.numel() for p in init.parameters()) != r["parameters"]
            ):
                raise ValueError("initialization")
            body, h = fresh(path, m)
            if sha(body.state_dict()) == r["initial_body"]:
                raise ValueError("body was frozen")
            s = score_pair(body, h, x)
            with np.load(
                ROOT2 / "scores" / (m + "_fp32.npz"), allow_pickle=False
            ) as scores:
                idx = np.r_[0:128, 2624:2752]
                if not np.array_equal(
                    scores["val_id"][idx], [int(val[i]["coco_id"]) for i in idx]
                ):
                    raise ValueError("IDs")
                d = score_pair(body, h, px[idx])
                ref = scores["val"][idx]
                err = float(abs(d - ref).max())
                flips = int(np.sum((d >= 0.5) != (ref >= 0.5)))
                if err > 1e-6 or flips:
                    raise ValueError("Replay failed")
            row = dict(
                model=m,
                train_n=len(y),
                correct=int(np.sum((s[:, 0] >= 0.5) == y)),
                reflected_correct=int(np.sum((s[:, 1] >= 0.5) == y)),
                D=int(np.sum((s[:, 0] >= 0.5) != (s[:, 1] >= 0.5))),
                val_N=len(idx),
                val_max_delta=err,
                val_flips=flips,
            )
            print(row, flush=True)
            rows.append(row)
        if logs[0]["initial_body"] != logs[1]["initial_body"] or [
            r["schedule"] for r in logs[0]["trace"]
        ] != [r["schedule"] for r in logs[1]["trace"]]:
            raise ValueError("pairing")
    with dest.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ["a", "b", "manifests", "dest"]:
        p.add_argument(name, type=Path)
    args = p.parse_args()
    run(args.a, args.b, args.manifests, args.dest)
