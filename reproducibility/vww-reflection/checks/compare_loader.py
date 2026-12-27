"""Optional upstream model-loader parity test. Run only with trusted source snapshot."""

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from analyze import record
from infer import evaluate, quantize, read

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("work", type=Path)
    ap.add_argument("snapshot", type=Path)
    a = ap.parse_args()
    for path, sha in [
        (
            "model_zoo.py",
            "b47234db4333aa4a68901e8530e667c70b68ef1c659c1b1454cef57bc93afc6b",
        ),
        (
            "snapshots/kan_model_pr4.py",
            "d04ed03bdee98ad3a50e98de335dbc9ba60890d5d6776e023826985fcdb09860",
        ),
    ]:
        if (
            hashlib.sha256((a.snapshot / "scripts" / path).read_bytes()).hexdigest()
            != sha
        ):
            raise ValueError("Loader does not match the reviewed release")
    sys.path.insert(0, str((a.snapshot / "scripts").resolve()))
    from model_zoo import load_run_model

    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    torch.manual_seed(42)
    w = a.work
    cal = read("cal", w, a.snapshot / "manifests")[1]
    rows, test, _ = read("test", w, a.snapshot / "manifests")
    for n in ["H3_KAN", "H3_MLP", "H1_KAN", "H1_MLP"]:
        model, _ = load_run_model(
            n.lower().replace("_kan", "") + "_seed42",
            weights_dir=w / "weights",
            role="best",
            map_location="cpu",
        )
        head = model.kan if n.endswith("KAN") else model.head
        conv = quantize(model.preprocessor, cal)
        actual = evaluate(conv, head, test)
        ids, _, _, p, q = record(w / "generated" / f"{n}_int8_test.csv", 4000)
        expected = np.column_stack([p, q])
        if not np.array_equal(ids, [int(r["coco_id"]) for r in rows]):
            raise ValueError("Unpaired inputs")
        print(
            n,
            "max delta",
            np.abs(actual - expected).max(),
            "label changes",
            int(np.sum((actual >= 0.5) != (expected >= 0.5))),
        )
        if not np.allclose(actual, expected, rtol=0, atol=1e-6) or not np.array_equal(
            actual >= 0.5, expected >= 0.5
        ):
            raise ValueError("Inspect differences")
