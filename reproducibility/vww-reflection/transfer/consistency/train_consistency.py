"""Fixed protocol for one-pass consistency controls. The local fit directory is private."""

import argparse
import csv
import gzip
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import expit
from torch import nn
from torch.nn.functional import binary_cross_entropy_with_logits

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [
    str(ROOT / "src"),
    str(ROOT / "followup" / "paired"),
    str(ROOT / "followup" / "ptq"),
]
from fit import images, sha
from infer import norm, read
from network import load
from score import ARCHIVED, holdout
from select_calibration import A_SHA, B_SHA, canonical

LAMBDAS = (0.0, 0.01, 0.1, 1.0)
FINE = (0.0, 0.1)


def require(cond, msg):
    if not cond:
        raise ValueError(msg)


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def batch(pixels):
    return norm(pixels).contiguous(memory_format=torch.channels_last)


def initial(work):
    body, head = load("H3_MLP", work / "weights")
    return nn.Sequential(body, head).to(memory_format=torch.channels_last).eval()


def fine_tune(work, data, lam):
    x, y, ids = data
    model = initial(work)
    start = sha(model.state_dict())
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    require(params == 98563, "Unmatched H3–MLP architecture")
    # Keep BN buffers and dropout fixed but allow gradients for every parameter.
    require(not any(m.training for m in model.modules()), "training mode")
    before = sha(dict(model.named_buffers()))
    rng = torch.Generator().manual_seed(42)
    opt = torch.optim.AdamW(
        model.parameters(), lr=1e-4, weight_decay=1e-5, foreach=False
    )
    trace = []
    for epoch in range(3):
        order = torch.randperm(len(ids), generator=rng)
        schedule = sha_bytes(ids[order.numpy()].tobytes())
        totals = np.zeros(3)
        then = time.perf_counter()
        for i in range(0, len(y), 32):
            idx = order[i : i + 32]
            xb = batch(x[idx.numpy()])
            z = torch.cat((xb, xb.flip(3)), dim=0).contiguous(
                memory_format=torch.channels_last
            )
            target = y[idx].float().repeat(2)
            opt.zero_grad(set_to_none=True)
            out = model(z)
            logit = out[:, 1] - out[:, 0]
            a, b = logit.chunk(2)
            bce = binary_cross_entropy_with_logits(logit, target)
            mse = (a - b).square().mean()
            loss = bce + lam * mse
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            totals += len(idx) * np.array([bce.item(), mse.item(), loss.item()])
        bce, mse, loss = totals / len(y)
        trace.append(dict(epoch=epoch + 1, order=schedule, bce=bce, mse=mse, loss=loss))
        print("fine", lam, trace[-1], int(time.perf_counter() - then), flush=True)
    require(sha(dict(model.named_buffers())) == before, "BN state changed")
    state = model.state_dict()
    end = sha(state)
    require(start != end, "No updates")
    return state, dict(
        weight=lam, parameters=params, initial=start, final=end, bn=before, trace=trace
    )


@torch.inference_mode()
def extract(module, x):
    chunks = []
    for i in range(0, len(x), 64):
        xb = batch(x[i : i + 64])
        chunks.append(
            np.stack([module(v).double().numpy() for v in (xb, xb.flip(3))], axis=1)
        )
    out = np.concatenate(chunks, axis=0)
    require(np.isfinite(out).all(), "Nonfinite output")
    return out


def fit_probe(x, y, lam):
    n, _, d = x.shape
    # b is a separate intercept. Squared logit differences have no intercept term.
    features = x.reshape(2 * n, d)
    target = np.repeat(y, 2)
    diff = x[:, 0] - x[:, 1]
    matrix = 0.001 * np.eye(d) + 2 * lam * (diff.T @ diff) / n

    def objective(t):
        w, b = t[:-1], t[-1]
        z = features @ w + b
        e = expit(z) - target
        loss = (np.logaddexp(0.0, z) - target * z).mean() + 0.5 * w @ (matrix @ w)
        grad = np.r_[features.T @ e / (2 * n) + matrix @ w, e.mean()]
        return loss, grad

    # Logit regularization is convex for a frozen feature map.
    opt = minimize(
        objective,
        np.zeros(d + 1),
        method="BFGS",
        jac=True,
        options=dict(gtol=1.0e-9, maxiter=1500),
    )
    val, grad = objective(opt.x)
    norm_inf = float(np.max(np.abs(grad)))
    require(norm_inf < 1e-7 and np.isfinite(val), "Nonstationary probe")
    return opt.x, dict(weight=lam, objective=val, iterations=opt.nit, grad_inf=norm_inf)


def save_scores(out, name, sample, prob):
    require(np.all((prob >= 0) & (prob <= 1)), "Out of range")
    # The order in every file is image, orientation, penalty.
    for i in range(0, len(prob), 4500):
        with (out / f"{sample}_{name}_{i:05d}.npz").open("xb") as f:
            np.savez_compressed(f, prob=prob[i : i + 4500])


def write_keys(out, sample, ids, y):
    require(len(ids) == len(y) == len(set(ids)), "Missing or duplicate IDs")
    require(set(y) == {0, 1}, "Class labels")
    with (out / f"{sample}_ids.npz").open("xb") as f:
        np.savez_compressed(f, id=ids, y=y.astype(np.uint8))


def infer_control(args, name, sample, x, coeffs):
    body, _ = load(name, args.work / "weights")
    features = extract(body.to(memory_format=torch.channels_last), x)
    save_scores(
        args.out, name, sample, expit(features @ coeffs[:, :-1].T + coeffs[:, -1])
    )


def infer_fine(args, sample, x, logs):
    scores = []
    for i, lam in enumerate(FINE):
        model = initial(args.work)
        logs_i = logs["fine"][i]
        state = torch.load(
            args.local / f"model_{i}.pt", map_location="cpu", weights_only=True
        )
        require(
            lam == logs_i["weight"] and sha(state) == logs_i["final"],
            "Fine-tuned state",
        )
        model.load_state_dict(state, strict=True)
        logits = extract(model, x)
        scores.append(expit(logits[:, :, 1] - logits[:, :, 0]))
    save_scores(args.out, "finetune", sample, np.stack(scores, axis=-1))


def train(args):
    for path, digest in [(args.work, A_SHA), (args.cal_b, B_SHA)]:
        require(
            sha_bytes(canonical(path / "calibration.csv")) == digest,
            "Training manifest",
        )
    data = images(args.work, args.cal_b)
    x, y, ids = data
    write_keys(args.out, "train", ids, y.numpy())
    record = {"probe": {}, "fine": []}
    params = {}
    require(
        not (args.local / "model_0.pt").exists(), "Use a fresh private fit directory"
    )
    for i, lam in enumerate(FINE):
        state, info = fine_tune(args.work, data, lam)
        torch.save(state, args.local / f"model_{i}.pt")
        record["fine"].append(info)
    a, b = record["fine"]
    require(
        a["initial"] == b["initial"]
        and a["bn"] == b["bn"]
        and [r["order"] for r in a["trace"]] == [r["order"] for r in b["trace"]],
        "Unmatched controls",
    )
    infer_fine(args, "train", x, record)
    for name in ARCHIVED:
        body, _ = load(name, args.work / "weights")
        f = extract(body.to(memory_format=torch.channels_last), x)
        fits = [fit_probe(f, y.numpy(), lam) for lam in LAMBDAS]
        coeffs = np.stack([r[0] for r in fits])
        params[name] = coeffs
        record["probe"][name] = [r[1] for r in fits]
        save_scores(
            args.out, name, "train", expit(f @ coeffs[:, :-1].T + coeffs[:, -1])
        )
        print("TRAIN", name, flush=True)
    np.savez_compressed(args.local / "linear.npz", **params)
    record["linear_sha"] = {k: sha_bytes(v.tobytes()) for k, v in params.items()}
    (args.out / "fit.json").write_text(
        json.dumps(record, indent=2) + "\n", encoding="utf-8"
    )


def predict(args):
    logs = json.loads((args.out / "fit.json").read_text())
    with np.load(args.local / "linear.npz", allow_pickle=False) as rec:
        params = {k: rec[k] for k in ARCHIVED}
    require(
        logs["linear_sha"] == {k: sha_bytes(v.tobytes()) for k, v in params.items()},
        "Linear weights",
    )
    known = set()
    with np.load(args.out / "train_ids.npz", allow_pickle=False) as rec:
        known.update(rec["id"])
    if args.external:
        samples = ["external"]
    else:
        samples = ["val", "confirm", "test"]
    for s in samples:
        if s == "external":
            raw = gzip.decompress(
                (
                    Path(__file__).resolve().parents[1] / "external/manifest.csv.gz"
                ).read_bytes()
            )
            require(
                raw == args.manifest.read_bytes(), "External sample manifest mismatch"
            )
            with args.manifest.open(encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            ids = np.array([r["id"] for r in rows])
            xx = np.load(args.external, allow_pickle=False, mmap_mode="c")
            require(
                xx.dtype == np.uint8 and xx.shape == (len(ids), 128, 128, 3),
                "External image format",
            )
            for row, img in zip(rows, xx, strict=True):
                require(sha_bytes(img.tobytes()) == row["rgb_sha256"], row["id"])
            x = xx.transpose(0, 3, 1, 2)
        else:
            rows, x, _ = (
                holdout(args.images)
                if s == "confirm"
                else read(s, args.work, args.manifests)
            )
            ids = np.array([int(r["coco_id"]) for r in rows], dtype="<i4")
            require(not known.intersection(ids), "Overlap in COCO IDs")
            known.update(ids)
        y = np.array([int(r["label"]) for r in rows])
        write_keys(args.out, s, ids, y)
        if s == "external":
            infer_fine(args, s, x, logs)
            print(s, "finetune", flush=True)
        for name in ARCHIVED:
            infer_control(args, name, s, x, params[name])
            print(s, name, flush=True)
        if s != "external":
            infer_fine(args, s, x, logs)
            print(s, "finetune", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "cal_b", "manifests", "images", "local", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--external", type=Path)
    p.add_argument("--manifest", type=Path)
    args = p.parse_args()
    require(
        bool(args.external) == bool(args.manifest),
        "Provide both external pixels and manifest",
    )
    torch.set_num_threads(1 if args.external else 2)
    torch.set_num_interop_threads(1)
    args.local.mkdir(exist_ok=True, parents=True)
    args.out.mkdir(exist_ok=True, parents=True)
    if not args.external:
        train(args)
    predict(args)
