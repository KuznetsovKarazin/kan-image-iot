"""Common definitions shared by input preparation, acquisition and log analysis."""

import csv
import hashlib
import io
import json
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WORK = ROOT / "work"
SKETCH = ROOT / "WakeS3"
RGB_BYTES = 128 * 128 * 3
T = 0.45884487499287313
W = 0.12818091694697703
MODES = ("single", "margin", "full")
CASE_SHA = "3c7069d2022135f81a39f59741f5e46a5e00ecfc8cb6057ce10dd6ed4ed3ece2"
HEADER_SHA = "5e69d2908f2fbb085d3a84d4b2be4290b9e24d3f96f98abc4d5bcee38776efa5"


def check(ok, why):
    if not ok:
        raise ValueError(why)


def sha(path):
    with path.open("rb") as src:
        h = hashlib.sha256()
        for block in iter(lambda: src.read(1024**2), b""):
            h.update(block)
        return h.hexdigest()


def cases():
    data = (ROOT / "cases.csv").read_bytes().replace(b"\r\n", b"\n")
    check(hashlib.sha256(data).hexdigest() == CASE_SHA, "cases.csv changed")
    rows = list(csv.DictReader(io.StringIO(data.decode("ascii"))))
    check(len(rows) == 132 and len({r["id"] for r in rows}) == 132, "case IDs")
    return rows


def frame(case):
    buf = (WORK / "frames" / (case["id"] + ".rgb")).read_bytes()
    check(
        len(buf) == RGB_BYTES and hashlib.sha256(buf).hexdigest() == case["rgb_sha256"],
        "RGB mismatch " + case["id"],
    )
    return buf


def crc(buf):
    return f"{zlib.crc32(buf):08x}"


def actions(mode, policy, case, count):
    """Fixed order. Return tuples of record type, image, repeat, method, batch length."""
    records = cases()
    samples = [
        r for r in records if r["set"] == ("study" if mode == "study" else "smoke")
    ]
    if mode == "burst":
        check(
            policy in MODES and case in ("one", "two") and 10 <= count <= 1000,
            "burst parameters",
        )
        r = samples[0 if case == "one" else 1]
        yield "warmup", r, 0, policy, 3
        yield "measure", r, 0, policy, count
        return
    for i, method in enumerate(MODES):
        yield "warmup", records[1], i, method, 1
    for idx, r in enumerate(samples):
        for repeat in range(3 if mode == "study" else 1):
            # Each method occupies every position once per study image.
            # Alternate direction between consecutive images.
            for j in range(3):
                method = MODES[(idx + repeat + (j if idx % 2 == 0 else -j)) % 3]
                yield "measure", r, repeat, method, 1


def build_id():
    return json.loads((WORK / "build.json").read_text(encoding="utf-8"))["build_id"]
