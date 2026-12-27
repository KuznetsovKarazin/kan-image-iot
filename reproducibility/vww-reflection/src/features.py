"""New low-data experiment. The only pretrained model here is torchvision MobileNetV3-Small."""

import argparse
import hashlib
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
import torch
from infer import norm, read
from torchvision.models import mobilenet_v3_small

SRC = "https://download.pytorch.org/models/mobilenet_v3_small-047dcff4.pth"
DIGEST = "047dcff4addef86ea5bc2eff13c9614dc11f47ab1160d0a71a25e7db994f4e1f"


@torch.inference_mode()
def extract(w, man):
    path = w / SRC.rsplit("/", 1)[1]
    if not path.exists():
        urlretrieve(SRC, path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Pretrained checkpoint hash mismatch")
    model = mobilenet_v3_small(weights=None)
    model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
    model.classifier = torch.nn.Identity()
    model.eval()
    seen = set()
    for split in ["cal", "val", "test"]:
        rows, px, flags = read(split, w, man)
        ids = np.array([int(r["coco_id"]) for r in rows])
        if seen.intersection(ids):
            raise ValueError("Split conflict")
        seen.update(ids)
        features = []
        for start in range(0, len(rows), 64):
            x = norm(px[start : start + 64])
            features.append(torch.stack([model(x), model(x.flip(3))], 1).numpy())
        z = np.concatenate(features)
        if z.shape != (len(rows), 2, 576) or not np.isfinite(z).all():
            raise ValueError("Feature contract")
        np.savez(
            w / f"features_{split}.npz",
            x=z,
            ids=ids,
            y=np.array([int(r["label"]) for r in rows]),
            flag=flags,
        )
        print(split, z.shape, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("work", type=Path)
    ap.add_argument("manifests", type=Path)
    args = ap.parse_args()
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    extract(args.work, args.manifests)
