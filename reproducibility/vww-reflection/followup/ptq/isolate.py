"""Exploratory attribution after the execution controls. Repeat observation independently."""

import argparse
import copy
import csv
from pathlib import Path

import numpy as np
import torch
from execute import MODELS, fingerprint, indices, measure
from infer import norm, read
from network import load
from torch.ao.quantization import get_default_qconfig_mapping
from torch.ao.quantization.quantize_fx import convert_fx, prepare_fx


def run(work, manifests, dest):
    torch.manual_seed(42)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.quantized.engine = "x86"
    rows, pt, _ = read("test", work, manifests)
    y = np.array([int(r["label"]) for r in rows], dtype="u1")
    ids = np.array([int(r["coco_id"]) for r in rows], dtype="<i4")
    ix = indices(y)
    sample = pt[ix]
    del pt
    cal = read("cal", work, manifests)[1]
    observation = []
    for name in MODELS[:2]:
        score = dict(ids=ids[ix], y=y[ix])
        torch.set_num_threads(3)
        body, head = load(name, work / "weights")
        template = prepare_fx(
            body.eval(),
            get_default_qconfig_mapping("x86"),
            (torch.zeros(1, 3, 128, 128),),
        )
        for nt in (1, 3):
            torch.set_num_threads(nt)
            obs = copy.deepcopy(template)
            with torch.inference_mode():
                for j in range(0, len(cal), 64):
                    obs(norm(cal[j : j + 64]))
            obs_hash = fingerprint(obs)
            print(name, nt, "observer", obs_hash[:12], flush=True)
            for k, m in obs.named_modules():
                if isinstance(m, torch.ao.quantization.HistogramObserver):
                    observation.append(
                        dict(
                            model=name,
                            observation_threads=nt,
                            module=k,
                            min_value=float(m.min_val),
                            max_value=float(m.max_val),
                            state=fingerprint(m),
                        )
                    )
            for nt2 in (3, 1):
                torch.set_num_threads(nt2)
                q = convert_fx(copy.deepcopy(obs)).eval()
                dig = fingerprint(q)
                key = f"o{nt}_v{nt2}"
                score[key] = measure(q, head, sample, 64, 1)
                score[key + "_fingerprint"] = dig
                score[key + "_observer"] = obs_hash
                if fingerprint(q) != dig or fingerprint(obs) != obs_hash:
                    raise ValueError("PTQ state changed")
                print(name, key, "converted", dig[:12], flush=True)
        np.savez_compressed(dest / (name + "_isolation.npz"), **score)
    with (dest / "histograms.csv").open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=observation[0].keys(), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(observation)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["work", "manifests", "dest"]:
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    args.dest.mkdir(exist_ok=True, parents=True)
    run(args.work, args.manifests, args.dest)
