"""Pack a completed local session for offline analysis. No uploads or USB access."""

import argparse
import csv
import hashlib
import io
import json
import lzma
import struct
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "acquire"))
import fnmeter


def pack(archive, target):
    target.mkdir(exist_ok=False, parents=True)
    with zipfile.ZipFile(archive) as z:

        def lines(name):
            return io.StringIO(z.read(name).decode("utf-8-sig"))

        checks = json.loads(z.read("checksums.json"))
        for name in (
            "study.jsonl",
            "smoke.jsonl",
            "windows.jsonl",
            "fnb58.csv",
            "status.json",
        ):
            if hashlib.sha256(z.read(name)).hexdigest() != checks[name]:
                raise ValueError(name)
        s = json.loads(z.read("status.json"))
        if (s["stage"], s["build"], s["study_quality"], s["power"]) != (
            "done",
            "444497a18434566576c4",
            "matched",
            "complete_exploratory",
        ):
            raise ValueError("Expected a complete WakeS3 run")
        with (target / "requests.csv").open("w", newline="", encoding="ascii") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(("run", "phase", "seq", "id", "rep", "policy", "reply"))
            for name in ("smoke", "study"):
                log = list(map(json.loads, lines(name + ".jsonl")))
                if (
                    log[0]["build"]["build_id"] != s["build"]
                    or log[-1]["rows"] != len(log) - 2
                ):
                    raise ValueError("Log header or count")
                for r in log[1:-1]:
                    writer.writerow(
                        [
                            name,
                            r["type"],
                            r["seq"],
                            r["id"],
                            r["rep"],
                            r["policy"],
                            r["reply"],
                        ]
                    )
        meter = bytearray()
        rows = csv.DictReader(lines("fnb58.csv"))
        for i, r in enumerate(rows):
            t = int(r["recv_ns"])
            if not i:
                origin = t
            if (int(r["sample"]), int(r["packet"]), int(r["slot"])) != (
                i,
                i // 4,
                i % 4,
            ):
                raise ValueError("Report sequence")
            if i % 4 == 0:
                stamp = t
                raw, values = fnmeter.decode(bytes.fromhex(r["report_hex"]))
                ints = [
                    v
                    for j in range(4)
                    for v in struct.unpack_from("<II", raw, 2 + 15 * j)
                ]
                meter.extend(struct.pack("<Q8I", t - origin, *ints))
            if (
                t != stamp
                or (float(r["voltage_V"]), float(r["current_A"])) != values[i % 4]
            ):
                raise ValueError("Decoded measurement mismatch")
        if (i + 1) % 4 != 0:
            raise ValueError("Incomplete report")
        (target / "meter.bin.xz").write_bytes(lzma.compress(meter))
        with (target / "windows.csv").open("w", newline="", encoding="ascii") as f:
            writer = csv.writer(f, lineterminator="\n")
            fields = [
                "block",
                "group",
                "id",
                "shard",
                "policy",
                "n",
                "extra",
                "weight",
                "elapsed_us",
                "host_start_ns",
                "host_end_ns",
                "warmup",
                "reply",
            ]
            writer.writerow(fields)
            for w in map(json.loads, lines("windows.jsonl")):
                for k in ("host_start_ns", "host_end_ns"):
                    w[k] -= origin
                writer.writerow(w[k] for k in fields)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("target", type=Path)
    args = p.parse_args()
    pack(args.archive, args.target)
