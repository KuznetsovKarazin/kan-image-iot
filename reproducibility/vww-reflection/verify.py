"""One-command verification. No network, writes to an isolated temporary directory."""

import argparse
import csv
import hashlib
import math
import subprocess
import sys
import tempfile
from pathlib import Path

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE / "src"))
sys.path.insert(0, str(BASE / "checks"))


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def verify_checksums():
    files = (BASE / "SHA256SUMS.txt").read_text().splitlines()
    for rec in files:
        expected, path = rec.split("  ", 1)
        if digest(BASE / path) != expected:
            raise ValueError(f"Checksum failed for {path}")
    print(f"PASS: {len(files)} SHA-256 digests")


def same(expected, actual):
    with expected.open(newline="") as f, actual.open(newline="") as g:
        for i, (a, b) in enumerate(zip(csv.reader(f), csv.reader(g), strict=True), 1):
            for x, y in zip(a, b, strict=True):
                if x != y and not math.isclose(
                    float(x), float(y), abs_tol=1e-10, rel_tol=0
                ):
                    raise ValueError(f"{expected.name}, record {i}: {x} vs {y}")


def reproduce(work):
    import gzip

    from analyze import MODELS, analyze, dump
    from mixed_summary import summarize as mixed
    from probe_report import summarize as probes
    from scores import unpack
    from timing_summary import summarize as timing

    from independent_check import verify

    temp = work / "recalculated"
    temp.mkdir(exist_ok=True, parents=True)
    unpack(BASE / "data", work)
    analyze(work / "generated", temp, MODELS)
    probes(work / "probes", temp)
    mixed(work, temp)
    with gzip.open(BASE / "data" / "timing_raw.csv.gz", "rt") as f:
        raw = list(csv.DictReader(f))
    if len(raw) != 12288:
        raise ValueError("Timing trace size")
    dump(temp / "timing_summary.csv", timing(raw))
    n = verify(temp / "pilot.csv", temp / "metrics.csv")
    if n != 168:
        raise ValueError("Incorrect audit scope")
    print(f"PASS: {n} independently counted FP32 settings")
    expected = {f.name for f in (BASE / "outputs").glob("*.csv")} - {
        "ptq_screen.csv",
        "reference_check.csv",
    }
    found = {f.name for f in temp.glob("*.csv")} - {"pilot.csv"}
    if expected != found:
        raise ValueError(f"Unexpected file set {expected ^ found}")
    for name in sorted(expected):
        same(BASE / "outputs" / name, temp / name)
    print(
        f"PASS: {len(expected)} recalculated CSV tables. Screen and historical comparisons are integrity-only checks."
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--keep", type=Path, help="new directory for expanded scores and tables"
    )
    ap.add_argument("--hash-only", action="store_true")
    a = ap.parse_args()
    verify_checksums()
    if not a.hash_only:
        subprocess.run([sys.executable, str(BASE / "checks/test_rules.py")], check=True)
        if a.keep:
            a.keep.mkdir(parents=True, exist_ok=False)
            reproduce(a.keep)
        else:
            with tempfile.TemporaryDirectory() as tmp:
                reproduce(Path(tmp))
