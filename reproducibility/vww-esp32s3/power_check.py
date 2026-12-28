"""Reproduce the exploratory FNB58 board-input energy estimates from the public trace."""

import csv
import lzma
import struct
from bisect import bisect_left, bisect_right
from collections import defaultdict
from itertools import pairwise
from pathlib import Path
from statistics import fmean, median

PACKET = struct.Struct("<Q8I")
MODES = ("single", "margin", "full")


def _trace(path):
    # The export retains relative packet arrival times and four voltage/current
    # pairs per packet. Original report headers and CRC bytes are not included.
    size = 87_306 * PACKET.size
    with lzma.open(path, "rb") as stream:
        raw = stream.read(size + 1)
    if len(raw) != size:
        raise ValueError("Unexpected meter trace length")
    times, volts, watts = [], [], []
    for t, *data in PACKET.iter_unpack(raw):
        if (not times and t != 0) or (times and t <= times[-1]):
            raise ValueError("Invalid packet arrival time")
        times.append(t)
        volts.append(sum(data[::2]) / 400_000)
        # Each reading is in 10^-5 V or A. Average the four products.
        watts.append(sum(data[i] * data[i + 1] for i in range(0, 8, 2)) / 4e10)
    return times, volts, watts


def verify_power(base: Path) -> dict[str, float]:
    """Check all primary windows and return weighted joules per request."""
    times, volts, watts = _trace(base / "meter.bin.xz")
    with (base / "windows.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 72:
        raise ValueError("Expected 72 energy windows")

    weights, rates, gaps, overheads, powers, supplies = {}, [], [], [], [], []
    energies = {ms: defaultdict(list) for ms in (300, 0, 500, 1000, 2000)}
    used = previous_end = 0
    for index, row in enumerate(rows, 1):
        lo, hi = int(row["host_start_ns"]), int(row["host_end_ns"])
        sec, n = int(row["elapsed_us"]) / 1e6, int(row["n"])
        overhead = (hi - lo) / 1e9 - sec
        if not previous_end <= lo < hi <= times[-1] or n != 3 or sec < 5:
            raise ValueError(f"Window {index}: coverage, count or duration")
        previous_end = hi
        if not -0.002 <= overhead <= min(0.15, 0.02 * sec):
            raise ValueError(f"Window {index}: host/device synchronization")
        group, mode, weight = row["group"], row["policy"], int(row["weight"])
        if (
            mode not in MODES
            or weight <= 0
            or weights.setdefault(group, weight) != weight
        ):
            raise ValueError(f"Window {index}: invalid mode or weight")

        # Apply the acquisition criteria to the prespecified 300 ms trim only.
        # Other trims are a sensitivity analysis on the same accepted windows.
        for ms, by_case in energies.items():
            left = bisect_left(times, lo + ms * 1_000_000)
            right = bisect_right(times, hi - ms * 1_000_000)
            if right - left < 2:
                raise ValueError(f"Window {index}: insufficient reports at {ms} ms")
            power = watts[left:right]
            if ms == 300:
                span = (times[right - 1] - times[left]) / 1e9
                rate = (right - left - 1) / span
                gap = max(b - a for a, b in pairwise(times[left:right])) / 1e6
                if not 23 <= rate <= 27 or gap > 130 or span < sec - 0.80:
                    raise ValueError(f"Window {index}: packet rate, gap or span")
                supply = volts[left:right]
                if not (
                    4.4 <= min(supply) <= max(supply) <= 5.5
                    and 0 < min(power) <= max(power) <= 5.5
                ):
                    raise ValueError(f"Window {index}: supply out of range")
                used += right - left
                gaps.append(gap)
                rates.append(rate)
                overheads.append(overhead * 1000)
                powers.append(fmean(power))
                supplies.append(fmean(supply))
            # Scale input power to device busy time without idle subtraction.
            by_case[group, mode].append(fmean(power) * sec / n)

    if len(weights) != 8 or sum(weights.values()) != 128:
        raise ValueError("Invalid group count or total weight")
    if any(len(energies[300][g, p]) != 3 for g in weights for p in MODES):
        raise ValueError("Expected three bursts per representative and policy")

    print(
        f"FNB58 QC: 72/72 windows, {used}/{len(times)} packets, "
        f"{min(rates):.3f}-{max(rates):.3f} Hz, max gap {max(gaps):.3f} ms, "
        f"host overhead {min(overheads):.3f}-{max(overheads):.3f} ms, "
        f"mean {fmean(supplies):.4f} V, {fmean(powers) * 1000:.3f} mW"
    )
    results = {}
    for ms, by_case in energies.items():
        result = {
            p: sum(w * median(by_case[g, p]) for g, w in weights.items()) / 128
            for p in MODES
        }
        results[ms] = result
        saving = 100 * (1 - result["margin"] / result["full"])
        values = " ".join(f"{p}={result[p]:.6f}" for p in MODES)
        print(
            f"Trim {ms:4d} ms per edge: {values} J/request, margin vs full saves {saving:.4f}%"
        )
    return results[300]
