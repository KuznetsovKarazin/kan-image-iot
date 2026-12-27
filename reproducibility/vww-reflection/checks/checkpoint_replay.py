"""Recompute all fresh probe decisions from published state dictionaries and cached features."""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from analyze import record
from train_heads import classifier

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("work", type=Path, help="features and expanded scores")
    ap.add_argument("checkpoints", type=Path)
    a = ap.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    proj = torch.load(
        a.checkpoints / "projection.pt", weights_only=True, map_location="cpu"
    )
    files = sorted(a.checkpoints.glob("probe*.pt"))
    if len(files) != 12:
        raise ValueError("12 classifiers required")
    count = 0
    delta = 0.0
    for split, n in [("val", 4830), ("test", 4000)]:
        with np.load(a.work / f"features_{split}.npz", allow_pickle=False) as data:
            z = torch.from_numpy(data["x"]).double()
            x = (
                torch.tanh((z - proj["mean"]) @ proj["projection"])
                .float()
                .flatten(0, 1)
            )
            for path in files:
                net = classifier(path.stem.split("_")[1])
                net.load_state_dict(
                    torch.load(path, weights_only=True, map_location="cpu")
                )
                net.eval()
                with torch.no_grad():
                    actual = torch.sigmoid(net(x).double().reshape(-1, 2)).numpy()
                ids, y, flag, p, q = record(
                    a.work / "probes" / f"{path.stem}.{split}.csv", n
                )
                if not np.array_equal(ids, data["ids"]) or not np.array_equal(
                    y, data["y"]
                ):
                    raise ValueError("ID mismatch")
                expected = np.column_stack([p, q])
                delta = max(delta, float(np.abs(expected - actual).max()))
                if not np.allclose(
                    expected, actual, atol=1e-6, rtol=0
                ) or not np.array_equal(expected >= 0.5, actual >= 0.5):
                    raise ValueError(
                        f"Check {path.name}, split {split}, max probability delta {delta}"
                    )
                count += expected.size
    print(count, "scores from saved heads checked, max absolute difference", delta)
