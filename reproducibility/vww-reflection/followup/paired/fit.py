"""From-scratch H3 pairs with matched inputs. No pretrained tensors are loaded."""

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from infer import norm, read
from network import Features


def sha(state):
    h = hashlib.sha256()
    for name, value in sorted(state.items()):
        h.update(name.encode())
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


class Edges(nn.Module):
    """Sum SiLU and uniform cubic B-spline edge functions. No symbolic paths."""

    def __init__(self, n, h):
        super().__init__()
        self.register_buffer("knots", torch.linspace(-2.2, 2.2, 12))
        self.base = nn.Parameter(
            torch.empty(h, n).uniform_(-1 / math.sqrt(n), 1 / math.sqrt(n))
        )
        self.mult = nn.Parameter(torch.full((h, n), 1 / math.sqrt(n)))
        self.coef = nn.Parameter(torch.empty(h, n, 8).normal_(std=0.08))

    def forward(self, x):
        z = x.unsqueeze(-1)
        knots = self.knots
        b = ((z >= knots[:-1]) & (z < knots[1:])).to(x.dtype)
        for k in (1, 2, 3):
            n = b.shape[2] - 1
            u = (z - knots[:n]) / (knots[k : k + n] - knots[:n])
            v = (knots[k + 1 :] - z) / (knots[k + 1 :] - knots[1 : n + 1])
            b = u * b[:, :, :n] + v * b[:, :, 1:]
        weights = (self.coef * self.mult.unsqueeze(-1)).flatten(1)
        return F.linear(F.silu(x), self.base) + F.linear(b.flatten(1), weights)


def model(seed, kind):
    torch.manual_seed(seed)
    body = Features(True).to(memory_format=torch.channels_last)
    if kind == "KAN":
        head = nn.Sequential(Edges(64, 16), Edges(16, 2))
    elif kind == "MLP":
        head = nn.Sequential(nn.Linear(64, 267), nn.SiLU(), nn.Linear(267, 2))
    else:
        raise ValueError(kind)
    return nn.Sequential(body, head)


def images(a, b):
    ra, xa, _ = read("cal", a, a)
    rb, xb, _ = read("cal", b, b)
    ids = np.array([int(r["coco_id"]) for r in ra + rb], dtype="<i4")
    if len(set(ids)) != 2048:
        raise ValueError("Training ID collision")
    y = torch.tensor([int(r["label"]) for r in ra + rb])
    # Normalize after batch selection, retaining byte data until then.
    return np.concatenate([xa, xb]), y, ids


def train(seed, kind, data, out):
    dst = out / f"{kind}_{seed}.pt"
    if dst.exists():
        raise FileExistsError(dst)
    x, y, ids = data
    net = model(seed, kind)
    net.train()
    params = sum(p.numel() for p in net.parameters())
    initial = sha(net[0].state_dict())
    schedule = torch.Generator().manual_seed(seed + 5000)
    opt = torch.optim.AdamW(
        net.parameters(), lr=0.002, weight_decay=0.00001, foreach=False
    )
    torch.manual_seed(seed + 9000)
    dig = hashlib.sha256()
    trace = []
    for epoch in range(16):
        lr = 0.002 * (1 + math.cos(math.pi * epoch / 16)) * 0.5
        opt.param_groups[0]["lr"] = lr
        indices = torch.randperm(len(ids), generator=schedule)
        flips = torch.randint(2, (len(ids),), generator=schedule).bool()
        dig.update(ids[indices.numpy()].tobytes())
        dig.update(flips.numpy().tobytes())
        dig.update(torch.get_rng_state().numpy().tobytes())
        cost = 0.0
        correct = 0
        start = time.perf_counter()
        for i in range(0, len(ids), 32):
            idx = indices[i : i + 32]
            flag = flips[i : i + 32]
            batch = norm(x[idx.numpy()]).contiguous(memory_format=torch.channels_last)
            batch[flag] = batch[flag].flip(-1)
            label = y[idx]
            opt.zero_grad(set_to_none=True)
            logits = net(batch)
            loss = F.cross_entropy(logits, label, label_smoothing=0.1)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            correct += int((logits.argmax(dim=1) == label).sum())
            cost += loss.item() * len(idx)
        dig.update(torch.get_rng_state().numpy().tobytes())
        r = dict(
            epoch=epoch + 1,
            lr=lr,
            training_loss=cost / len(ids),
            training_correct=correct,
            schedule=dig.hexdigest(),
        )
        trace.append(r)
        print(
            seed,
            kind,
            epoch + 1,
            round(cost / len(ids), 5),
            correct,
            round(time.perf_counter() - start, 2),
            flush=True,
        )
    state = net.state_dict()
    record = dict(
        seed=seed,
        kind=kind,
        parameters=params,
        initial_body=initial,
        final_body=sha(net[0].state_dict()),
        final=sha(state),
        trace=trace,
    )
    if initial == record["final_body"]:
        raise ValueError("Unchanged backbone")
    torch.save(state, dst)
    dst.with_suffix(".json").write_text(json.dumps(record, indent=2) + "\n")
    return record


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("a", type=Path)
    ap.add_argument("b", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--seed", type=int, required=True, choices=(42, 43, 44))
    args = ap.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    data = images(args.a, args.b)
    runs = [train(args.seed, h, data, args.out) for h in ("MLP", "KAN")]
    for j in ("initial_body",):
        if runs[0][j] != runs[1][j]:
            raise ValueError(j)
    if [r["schedule"] for r in runs[0]["trace"]] != [
        r["schedule"] for r in runs[1]["trace"]
    ]:
        raise ValueError("Paired RNG check failed")
    print("MATCH", args.seed, flush=True)
