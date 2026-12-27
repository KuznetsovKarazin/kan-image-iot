"""Re-estimate x86 execution and calibration sensitivity using only historical test IDs."""

import argparse
import gc
import hashlib
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
from diagnose import variant
from infer import norm, read
from network import load
from select_calibration import draw

MODELS = ["H3_KAN", "H3_MLP", "H3_KAN_s43", "H3_KAN_s44"]


def indices(labels):
    rng = np.random.default_rng(20261227)
    return np.concatenate(
        [rng.choice(np.flatnonzero(labels == k), 128, replace=False) for k in (0, 1)]
    )


def fingerprint(module):
    """Cover quantized tensors, packed linear weights, operator scales and zero points."""
    h = hashlib.sha256()

    def update(x):
        if isinstance(x, torch.Tensor):
            h.update(str((x.dtype, tuple(x.shape))).encode())
            if x.is_quantized:
                update(x.int_repr())
                if x.qscheme() == torch.per_channel_affine:
                    update(x.q_per_channel_scales())
                    update(x.q_per_channel_zero_points())
                    update(x.q_per_channel_axis())
                else:
                    update(x.q_scale())
                    update(x.q_zero_point())
            else:
                h.update(x.detach().cpu().contiguous().numpy().tobytes())
        elif isinstance(x, (tuple, list)):
            for item in x:
                update(item)
        else:
            h.update(repr(x).encode())

    for k, v in sorted(module.state_dict().items()):
        update(k)
        update(v)
    return h.hexdigest()


@torch.inference_mode()
def measure(body, head, pixels, batch, threads):
    torch.set_num_threads(threads)
    scores = []
    for i in range(0, len(pixels), batch):
        x = norm(pixels[i : i + batch])
        scores.append(
            np.column_stack(
                [
                    head(body(xi)).double().softmax(1)[:, 1].numpy()
                    for xi in (x, x.flip(3))
                ]
            )
        )
    return np.vstack(scores)


def calibrate(name, work, cal, threads, precision):
    torch.set_num_threads(threads)
    body, head = load(name, work / "weights")
    q, n = variant(body, cal, "all" if precision == "int8" else "stages.2")
    if n != (37 if precision == "int8" else 32):
        raise ValueError("quantized layer count")
    return q, head


def execution(work, cal, pixels, ids, y, dest):
    ix = indices(y)
    sample = pixels[ix]
    for name in MODELS[:2]:
        score = dict(ids=ids[ix], y=y[ix])
        for c in (1, 3):
            start = time.monotonic()
            body, head = calibrate(name, work, cal, c, "int8")
            dig = fingerprint(body)
            score[f"body{c}"] = dig
            for b in (1, 64):
                for i in (1, 3):
                    key = f"c{c}_b{b}_t{i}"
                    score[key] = measure(body, head, sample, b, i)
                    if fingerprint(body) != dig:
                        raise ValueError("quantized state changed")
                    print(
                        name,
                        key,
                        dig[:8],
                        round(time.monotonic() - start, 1),
                        flush=True,
                    )
            del body, head
            gc.collect()
        np.savez_compressed(dest / (name + "_execution.npz"), **score)
        torch.set_num_threads(1)


def calibration(work, a, b, pixels, ids, y, dest):
    replay = indices(y)
    for name in MODELS:
        for mode in ("int8", "mixed"):
            start = time.monotonic()
            # Match A's original calibration thread count. Use 1 inference
            # thread and replay A on the balanced 256-image timing subset.
            for code, cal in [("A", a), ("B", b)]:
                body, head = calibrate(name, work, cal, 3, mode)
                dig = fingerprint(body)
                pred = measure(
                    body, head, pixels[replay] if code == "A" else pixels, 64, 1
                )
                if fingerprint(body) != dig:
                    raise ValueError("quantized state changed")
                if code == "A":
                    with np.load(
                        ROOT / "data" / f"{name}_{mode}.npz", allow_pickle=False
                    ) as source:
                        if not np.array_equal(
                            source["test_id"], ids
                        ) or not np.array_equal(source["test_bits"] // 2, y):
                            raise ValueError("old test IDs differ")
                        old = source["test_scores"][replay]
                        print(
                            name,
                            mode,
                            "A replay max:",
                            np.max(abs(pred - old)),
                            "nonidentical:",
                            np.sum(pred != old),
                            flush=True,
                        )
                        if not (
                            np.allclose(pred, old, atol=1e-6, rtol=0)
                            and np.array_equal(pred >= 0.5, old >= 0.5)
                        ):
                            raise ValueError(
                                "A did not replay, check thread/backend configuration"
                            )
                    a_digest = dig
                    a_replay = pred
                else:
                    np.savez_compressed(
                        dest / (name + "_" + mode + "_B.npz"),
                        ids=ids,
                        y=y,
                        scores=pred,
                        A_replay=a_replay,
                        replay=ids[replay],
                        body_A=a_digest,
                        body_B=dig,
                    )
                print(
                    name,
                    mode,
                    code,
                    round(time.monotonic() - start, 1),
                    "s",
                    flush=True,
                )
                del body, head
                gc.collect()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["work", "manifests", "alternate", "dest"]:
        parser.add_argument(name, type=Path)
    parser.add_argument(
        "--tasks", choices=["execution", "calibration", "both"], default="both"
    )
    args = parser.parse_args()
    args.dest.mkdir(exist_ok=True, parents=True)
    torch.manual_seed(42)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    print(torch.__version__, torch.backends.cpu.get_cpu_capability(), flush=True)
    rows, pixels, _ = read("test", args.work, args.manifests)
    ids = np.array([int(r["coco_id"]) for r in rows], dtype="<i4")
    y = np.array([int(r["label"]) for r in rows], dtype="u1")
    a = read("cal", args.work, args.manifests)[1]
    if args.tasks != "calibration":
        execution(args.work, a, pixels, ids, y, args.dest)
    if args.tasks != "execution":
        draw(args.work, args.manifests, args.dest)
        if (args.dest / "calibration.csv").read_bytes() != (
            args.alternate / "calibration.csv"
        ).read_bytes():
            raise ValueError("unexpected calibration B manifest")
        b = read("cal", args.alternate, args.manifests)[1]
        calibration(args.work, a, b, pixels, ids, y, args.dest)
