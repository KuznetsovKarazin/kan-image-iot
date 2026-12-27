"""Small standard-library downloader for the reflection subdirectory at one commit.
Run on a trusted pinned SHA from the repository. No code is executed after download.
"""

import argparse
import concurrent.futures
import hashlib
import re
from pathlib import Path
from urllib.request import urlopen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sha")
    parser.add_argument("folder", type=Path)
    a = parser.parse_args()
    if not re.fullmatch("[a-f0-9]{40}", a.sha):
        raise ValueError("Use the full commit hash")
    url = (
        "https://raw.githubusercontent.com/KuznetsovKarazin/kan-image-iot/"
        + a.sha
        + "/reproducibility/vww-reflection/"
    )
    a.folder.mkdir(parents=True, exist_ok=False)
    with urlopen(url + "SHA256SUMS.txt", timeout=60) as f:
        manifest = f.read()
    (a.folder / "SHA256SUMS.txt").write_bytes(manifest)

    def fetch(row):
        sha, path = row.split("  ", 1)
        if not re.fullmatch(r"[A-Za-z0-9./_-]+", path) or not (
            a.folder / path
        ).resolve().is_relative_to(a.folder.resolve()):
            raise ValueError("Unexpected path")
        with urlopen(url + path, timeout=60) as src:
            data = src.read()
        if hashlib.sha256(data).hexdigest() != sha:
            raise ValueError(path)
        dest = a.folder / path
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)

    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        list(pool.map(fetch, manifest.decode().splitlines()))
    print("All listed files downloaded and verified.")


if __name__ == "__main__":
    main()
