"""Obtain the two upstream manifests and six verified external checkpoints."""

import argparse
import hashlib
import shutil
import tarfile
from pathlib import Path
from urllib.request import urlretrieve

COMMIT = "968c91ecb0dc17670c297cd0e2ffdc2302be140e"
RAW = (
    "https://raw.githubusercontent.com/LATVIK/kan-image-iot/"
    + COMMIT
    + "/reproducibility/vww-kos-01/"
)
ARCHIVE = "https://github.com/LATVIK/kan-image-iot/releases/download/vww-kos-01-weights/vww-kos-01-weights.tar.gz"


def materialize(target, src, url, sha):
    if not target.is_file():
        target.parent.mkdir(parents=True, exist_ok=True)
        if src:
            shutil.copyfile(src, target)
        else:
            urlretrieve(url, target)
    if hashlib.sha256(target.read_bytes()).hexdigest() != sha:
        raise ValueError(
            f"Bad digest: {target}. Check downloaded bytes before retrying."
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("work", type=Path)
    ap.add_argument(
        "--snapshot",
        type=Path,
        help="optional local vww-kos-01 directory with the tarball",
    )
    a = ap.parse_args()
    w = a.work
    for name, digest in [
        ("val", "445d7275b328a19327368f934816e5008d43b14b30ceb48af8b876b23de64abc"),
        (
            "independent_test",
            "26edcbcd3ccb9a9eb0999f9d190f12b4b85fc6bcbeced2f8f80e4152df53365c",
        ),
    ]:
        fn = "manifests/" + name + "_manifest.csv"
        materialize(w / fn, a.snapshot / fn if a.snapshot else None, RAW + fn, digest)
    fname = ARCHIVE.rsplit("/", 1)[1]
    materialize(
        w / fname,
        a.snapshot / fname if a.snapshot else None,
        ARCHIVE,
        "cb1bd8c77a9fa5d8974a6ad019e4ed305ecb5d422d7753f2fe3ba2637d73f065",
    )
    with tarfile.open(w / fname) as archive:
        for folder in [
            "h1_seed42",
            "h1_mlp_seed42",
            "h3_seed42",
            "h3_seed43",
            "h3_seed44",
            "h3_mlp_seed42",
        ]:
            item = archive.getmember(
                "weights/" + folder + "/kan_person_detector_best.pt"
            )
            if not item.isfile():
                raise ValueError("Expected regular checkpoint")
            if not (w / item.name).exists():
                archive.extract(item, w, filter="data")
    print(
        "Manifests and archive verified. Checkpoints are checked individually before inference."
    )
