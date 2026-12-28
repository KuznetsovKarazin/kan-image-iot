"""Optional desktop replay of the archived ESP32-S3 inference source on local RGB frames."""

import argparse
import csv
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "acquire"))
import common
from common import T, W, check


def decisions(p, q):
    f = (p + q) / 2 >= T
    g, h = abs(p - T) <= W, abs(q - T) <= W
    return (p >= T, q >= T, g, h, f if g else p >= T, f if h else q >= T, f)


def main(frames, weights, cxx):
    check(common.sha(weights) == common.HEADER_SHA, "Unexpected weights header")
    sketch = ROOT / "WakeS3"
    cases = common.cases()
    inputs = []
    board = {}
    crc = {}
    with (ROOT / "measurements/requests.csv").open(newline="", encoding="ascii") as f:
        for r in csv.DictReader(f):
            v = r["reply"].split()
            check(crc.setdefault(r["id"], v[1]) == v[1], "Frame CRC")
            if r["policy"] == "full":
                board[r["id"]] = tuple(map(float, v[7:9]))
    for c in cases:
        key = c["id"]
        p = frames / (key + ".rgb")
        check(common.sha(p) == c["rgb_sha256"], "Frame hash " + key)
        rgb = p.read_bytes()
        check(
            len(rgb) == 49152 and common.crc(rgb) == crc[key], "Frame mismatch " + key
        )
        inputs.append(rgb)
    with tempfile.TemporaryDirectory() as d:
        path = Path(d)
        for name in ["vww_core.cpp", "vww_core.h"]:
            (path / name).write_bytes((sketch / name).read_bytes())
        (path / "vww_weights.h").write_bytes(weights.read_bytes())
        exe = path / "cpu.exe"
        subprocess.run(
            [
                cxx,
                "-std=c++11",
                "-O3",
                "-ffp-contract=off",
                "-Wall",
                "-Wextra",
                "-pedantic",
                "-I",
                str(path),
                str(path / "vww_core.cpp"),
                str(ROOT / "host_driver.cpp"),
                "-o",
                str(exe),
            ],
            check=True,
        )
        job = subprocess.run(
            [str(exe)], input=b"".join(inputs), capture_output=True, check=True
        )
    err = []
    for c, pair in zip(cases, struct.iter_unpack("=ff", job.stdout), strict=True):
        cpu = float(c["cpu_p"]), float(c["cpu_q"])
        mcu = board[c["id"]]
        check(
            decisions(*pair) == decisions(*cpu) == decisions(*mcu),
            "Change in decisions " + c["id"],
        )
        err.extend(abs(a - b) for a, b in zip(mcu, pair, strict=True))
    check(max(err) < 1e-4, "Numerical tolerance")
    print(
        "PASS. 132 inputs, 264 view scores. Largest MCU vs desktop C++ deviation",
        max(err),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--frames", type=Path, required=True)
    p.add_argument("--header", type=Path, required=True)
    p.add_argument("--cxx", default="g++")
    a = p.parse_args()
    main(a.frames.resolve(), a.header.resolve(), a.cxx)
