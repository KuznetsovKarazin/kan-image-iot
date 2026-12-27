"""Fresh matched feature probes. Trains only the two classifiers, never H1/H3."""

import argparse
import copy
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

SEEDS = (42, 43, 44)
EPOCHS = 30


class Spline(nn.Module):
    """Additive edge functions on 5 uniform intervals, cubic splines plus SiLU."""

    def __init__(self, n, h):
        super().__init__()
        self.register_buffer(
            "knots", torch.arange(-3, 9, dtype=torch.float32) * 0.4 - 1
        )
        self.linear = nn.Linear(9 * n, h)

    def forward(self, x):
        z = x.unsqueeze(-1)
        k = self.knots
        b = ((z >= k[:-1]) & (z < k[1:])).float()
        for d in (1, 2, 3):
            m = b.size(2) - 1
            b = ((z - k[:m]) * b[:, :, :m] + (k[d + 1 :] - z) * b[:, :, 1:]) / (0.4 * d)
        return self.linear(torch.cat([b, F.silu(z)], dim=2).flatten(1))


def classifier(family):
    if family == "KAN":
        return nn.Sequential(Spline(64, 16), nn.Tanh(), Spline(16, 1))
    return nn.Sequential(nn.Linear(64, 142), nn.SiLU(), nn.Linear(142, 1))


def projection(x):
    # Fixed training originals for both augmentation arms. Make signs reproducible.
    z = x[:, 0].double()
    mu = z.mean(dim=0)
    z = z - mu
    eig, U = torch.linalg.eigh(z.T @ z / (len(z) - 1))
    U = U[:, -64:].flip(1)
    U = U * U[U.abs().argmax(0), torch.arange(64)].sign()
    return mu, U / eig[-64:].flip(0).sqrt()


def read(w):
    sets = {}
    seen = set()
    for part in ("cal", "val", "test"):
        with np.load(w / f"features_{part}.npz", allow_pickle=False) as d:
            if len(set(d["ids"])) != len(d["ids"]) or seen.intersection(d["ids"]):
                raise ValueError("Duplicate IDs")
            seen.update(d["ids"])
            sets[part] = [
                torch.from_numpy(d["x"]),
                torch.from_numpy(d["y"]).float(),
                d["ids"],
                d["flag"],
            ]
    mu, proj = projection(sets["cal"][0])
    for part, row in sets.items():
        row[0] = torch.tanh((row[0].double() - mu) @ proj).float()
    return sets, mu, proj


def train(data, seed, aug, family, output):
    x, y, _, _ = data["cal"]
    v, vy, _, _ = data["val"]
    torch.manual_seed(seed)
    net = classifier(family)
    init = hashlib.sha256(
        b"".join(p.detach().numpy().tobytes() for p in net.parameters())
    ).hexdigest()
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.0001)
    loss_fn = nn.BCEWithLogitsLoss()
    schedule = torch.Generator().manual_seed(seed + 5000)
    trace = hashlib.sha256()
    history = []
    best_loss = float("inf")
    for ep in range(1, EPOCHS + 1):
        ids = torch.randperm(len(x), generator=schedule)
        directions = torch.randint(2, size=(len(x),), generator=schedule) * aug
        trace.update(ids.numpy().tobytes())
        trace.update(directions.numpy().tobytes())
        net.train()
        for j in range(0, len(ids), 64):
            batch = ids[j : j + 64]
            out = net(x[batch, directions[j : j + 64]]).flatten()
            loss = loss_fn(out, y[batch])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            validation = loss_fn(net(v[:, 0]).flatten(), vy).item()
        history.append(validation)
        if validation < best_loss:
            state = copy.deepcopy(net.state_dict())
            best_ep, best_loss = ep, validation
    net.load_state_dict(state)
    name = f"probe_{family}_s{seed}_aug{aug}"
    torch.save(state, output / (name + ".pt"))
    for split in ("test", "val"):
        a, _, ids, flags = data[split]
        with torch.no_grad():
            scores = torch.sigmoid(net(a.flatten(0, 1)).reshape(-1, 2).double()).numpy()
        with (output / (name + "." + split + ".csv")).open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["image_id", "label", "p", "p_reflected", "x_is_lex_min"])
            for ident, y0, (p, q), flag in zip(
                ids, data[split][1].int().tolist(), scores, flags
            ):
                writer.writerow([ident, y0, p, q, flag])
    return dict(
        name=name,
        parameters=sum(p.numel() for p in net.parameters()),
        seed=seed,
        augmentation=aug,
        head=family,
        selected_epoch=best_ep,
        init=init,
        schedule=trace.hexdigest(),
        validation_BCE=history,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    args = parser.parse_args()
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    output = args.work / "probes"
    output.mkdir(exist_ok=True)
    data, mu, proj = read(args.work)
    torch.save({"mean": mu, "projection": proj}, output / "projection.pt")
    logs = []
    for seed in SEEDS:
        for aug in [0, 1]:
            for family in ["MLP", "KAN"]:
                log = train(data, seed, aug, family, output)
                print(log["name"], log["parameters"], log["selected_epoch"], flush=True)
                logs.append(log)
            if logs[-1]["schedule"] != logs[-2]["schedule"]:
                raise ValueError("Unmatched schedule")
        for j in [-1, -2]:
            if logs[j]["init"] != logs[j - 2]["init"]:
                raise ValueError("Initialization mismatch")
    (output / "training.json").write_text(json.dumps(logs, indent=2) + "\n")


if __name__ == "__main__":
    main()
