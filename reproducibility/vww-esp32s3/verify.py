"""Recompute the ESP32-S3 table from recorded requests and FNB58 readings (stdlib only)."""

import argparse
import csv
import hashlib
import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / "measurements"
sys.path.insert(0, str(HERE / "acquire"))
import analyze
import common
import power_series
from common import MODES, T, W, check
from power_check import verify_power


def read(path):
    with path.open(newline="", encoding="ascii") as f:
        return list(csv.DictReader(f))


def verify_files():
    for line in (HERE / "SHA256SUMS.txt").read_text(encoding="ascii").splitlines():
        sha, name = line.split("  ", 1)
        check(common.sha(HERE / name) == sha, "File mismatch " + name)
    build = json.loads((HERE / "acquire/work/build.json").read_text(encoding="ascii"))
    for name, sha in build["sources"].items():
        if name != "vww_weights.h":
            check(common.sha(HERE / "WakeS3" / name) == sha, "Firmware source " + name)
        else:
            check(sha == common.HEADER_SHA, "Weights ID")
    check(common.build_id() == "444497a18434566576c4", "Wrong build")


def reference(path):
    cases = common.cases()
    for i, c in enumerate(cases[4:]):
        n = 1743 if i % 4 != 3 else 1742
        check(
            (int(c["shard"]), int(c["row"]))
            == (8 * (i % 4), n * (2 * (i // 4) + 1) // 64),
            "Sampling grid",
        )
    if not path.is_file():
        print("Standalone mode. Checking against the 132 stored CPU records only.")
        return
    check(
        hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        == "8316c8b8d353bb3e160b2d9d72018607f6c5c92d632029f47b72540c3250c07f",
        "Wrong CPU table",
    )
    a = read(path)
    check(len(a) == 6971, "CPU sample size")
    for c in cases:
        r = a[int(c["source_index"])]
        check(
            (c["id"], c["label"], c["cpu_p"], c["cpu_q"])
            == (r["id"], r["label"], r["p"], r["q"]),
            "Mismatched CPU record",
        )
    gate = sum(abs(float(r["p"]) - T) <= W for r in a)
    gap = sum(int(r["select_x"]) != int(r["full"]) for r in a)
    check((gate, gap) == (701, 27), "Reference counts")
    print(
        "Wake Vision on CPU, originals only. Repeats",
        gate,
        "/ 6971, selective vs full differences",
        gap,
    )


def parse_logs():
    rows = read(DATA / "requests.csv")
    crcs = {}
    scores = {}
    groups = defaultdict(list)

    def decode(text, c, m, n):
        key = c["id"]
        crc = text.split()[1]
        check(crcs.setdefault(key, crc) == crc, "Inconsistent CRC")
        r = analyze.decode(text, c, m, n, crc)
        check(
            r["mhz"] == 240 and r["different_gate"] == r["different_label"] == 0,
            "CPU or clock mismatch",
        )
        for col in ("p", "q"):
            x = r[col]
            if x != "":
                check(scores.setdefault((key, col), x) == x, "Unstable score")
        return r

    def schedule():
        for phase in ("smoke", "study"):
            for seq, event in enumerate(common.actions(phase, "margin", "one", 10)):
                yield phase, seq, *event

    for line, (run, seq, phase, c, rep, m, n) in zip(rows, schedule(), strict=True):
        check(
            (
                line["run"],
                line["phase"],
                int(line["seq"]),
                line["id"],
                int(line["rep"]),
                line["policy"],
            )
            == (run, phase, seq, c["id"], rep, m),
            "Timing order",
        )
        r = decode(line["reply"], c, m, n)
        if run == "study" and phase == "measure":
            groups[c["id"], m].append(r)
    check(len(crcs) == len(set(crcs.values())) == 132, "Image count / CRC collisions")
    windows = read(DATA / "windows.csv")
    for w, (b, g, c, m, n, weight) in zip(
        windows, power_series.schedule(3), strict=True
    ):
        check(
            tuple(int(w[k]) for k in ("block", "group", "n", "shard", "weight"))
            == (b, g, n, int(c["shard"]), weight)
            and (w["id"], w["policy"]) == (c["id"], m),
            "Power schedule",
        )
        decode(w["warmup"], c, m, 1)
        r = decode(w["reply"], c, m, n)
        check(
            int(w["elapsed_us"]) == r["elapsed_us"] and int(w["extra"]) == r["extra"],
            "Power reply",
        )
    check(
        len(groups) == 384 and all(len(rr) == 3 for rr in groups.values()),
        "Triplicates",
    )
    print(
        "PASS. 4 controls, 1152 timed requests and 72 warm-up/batch pairs. CPU decisions and gates agree."
    )
    print(
        "Largest absolute score deviation",
        max(r["max_abs_error"] for rr in groups.values() for r in rr),
    )
    return groups


def summarize(groups, energies):
    paired = {}
    for c in common.cases()[4:]:
        key = c["id"]
        paired[key] = {"shard": c["shard"]}
        for m in MODES:
            paired[key][m] = st.mean(r["us_per_request"] for r in groups[key, m])
    means = {}
    print("Mode    extra/384  mean_s   p50_s   p95_s  J/req correct/128 FP FN")
    expected = [
        (0, 107, 7, 14, 8045.25, 8065.97, 2743.395),
        (42, 108, 6, 14, 8925.81, 16099.09, 3042.487),
        (384, 108, 6, 14, 16091.33, 16132.16, 5486.795),
    ]
    for m, expected_row in zip(MODES, expected, strict=True):
        rr = [groups[k, m][0] for k in paired]
        fp = sum(r["prediction"] > r["label"] for r in rr)
        fn = sum(r["prediction"] < r["label"] for r in rr)
        extra = sum(r["extra"] for key in paired for r in groups[key, m])
        v = [r[m] / 1e6 for r in paired.values()]
        avg = means[m] = st.mean(v)
        tail = analyze.quantile(v, 0.95)
        correct = len(v) - fp - fn
        check(
            (
                extra,
                correct,
                fp,
                fn,
                round(avg * 1000, 2),
                round(tail * 1000, 2),
                round(energies[m] * 1000, 3),
            )
            == expected_row,
            "Unexpected summary " + m,
        )
        print(
            f"{m:8}{extra:6}  {avg:8.4f} {st.median(v):7.4f} {tail:7.4f} {energies[m]:6.3f} {correct:7} {fp:6} {fn:2}"
        )
    for baseline in ("single", "full"):
        delta = analyze.interval(list(paired.values()), "margin", baseline)
        print(
            "Margin vs",
            baseline,
            "time change in seconds (95% paired bootstrap)",
            *[round(delta[k] / 1e6, 5) for k in ("delta_us", "lo_us", "hi_us")],
        )
        print(
            "Relative time and energy changes (%)",
            *[
                round(100 * (d["margin"] / d[baseline] - 1), 4)
                for d in (means, energies)
            ],
        )
    d0 = d1 = gap = better = worse = 0
    for k in paired:
        s, m, f = [groups[k, a][0] for a in MODES]
        p, q = f["p"], f["q"]
        reflected = f["prediction"] if abs(q - T) <= W else int(q >= T)
        d0 += int(p >= T) != int(q >= T)
        d1 += m["prediction"] != reflected
        gap += m["prediction"] != f["prediction"]
        if s["prediction"] != m["prediction"]:
            better += m["prediction"] == m["label"]
            worse += s["prediction"] == s["label"]
    check((d0, d1, gap, better, worse) == (10, 2, 0, 2, 1), "Pair counts")
    print(
        "Original first, margin vs full differences",
        gap,
        "vs single corrected",
        better,
        "introduced",
        worse,
    )
    print(
        "Offline two-direction replay from full scores only. Disagreements before/after",
        d0,
        d1,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--primary",
        type=Path,
        help="Optional external primary_images.csv from the Wake Vision experiment",
    )
    a = p.parse_args()
    if a.primary is not None and not a.primary.is_file():
        p.error("Missing --primary file")
    verify_files()
    reference(
        a.primary or HERE.parent / "vww-reflection/transfer/results/primary_images.csv"
    )
    g = parse_logs()
    summarize(g, verify_power(DATA))
