"""Exploratory USB input power. All intervals are measured, never filled from a model."""

import csv
import json
import math
import statistics
import time
from bisect import bisect_left, bisect_right
from collections import defaultdict

import common
import fnmeter
import run
from analyze import decode, gate
from common import check


# Pick the first one-pass and first two-pass case in the pre-fixed systematic sequence
# within each shard. Neither speed nor energy can influence membership.
def plan():
    first = {}
    counts = defaultdict(int)
    for row in common.cases():
        if row["set"] != "study":
            continue
        group = (int(row["shard"]), gate("margin", float(row["cpu_p"])))
        counts[group] += 1
        first.setdefault(group, row)
    check(len(first) == 8 and sum(counts.values()) == 128, "Incorrect strata")
    return [(g, first[g], counts[g]) for g in sorted(first)]


def schedule(n):
    rows = plan()
    for block in range(3):
        for j in range(len(rows)):
            i = (j + block * 3) % len(rows)
            key, case, weight = rows[i]
            for k in range(3):
                policy = common.MODES[(i + block + k * (1 if i % 2 == 0 else -1)) % 3]
                yield block, i, case, policy, n, weight


def packet_data(path):
    t = []
    p = []
    voltage = []
    with path.open(encoding="ascii", newline="") as f:
        rows = csv.DictReader(f)
        check(tuple(rows.fieldnames) == fnmeter.COLUMNS, "HID columns")
        index = 0
        for line in rows:
            slot = index % 4
            check(
                int(line["sample"]) == index
                and int(line["packet"]) == index // 4
                and int(line["slot"]) == slot,
                "Broken packet numbering",
            )
            if not slot:
                stamp = int(line["recv_ns"])
                report, values = fnmeter.decode(bytes.fromhex(line["report_hex"]))
                check(not t or stamp > t[-1], "Non-increasing packet timestamps")
                t.append(stamp)
                p.append(statistics.mean(v * a for v, a in values))
                voltage.append(statistics.mean(v for v, a in values))
            check(
                int(line["recv_ns"]) == stamp
                and abs(float(line["voltage_V"]) - values[slot][0]) < 1e-8
                and abs(float(line["current_A"]) - values[slot][1]) < 1e-8
                and abs(float(line["power_W"]) - math.prod(values[slot])) < 1e-8,
                "HID record mismatch",
            )
            index += 1
        check(index > 0 and index % 4 == 0, "Incomplete FNB58 report")
    return t, p, voltage


def window(w, data):
    t, p, volts = data
    lo = w["host_start_ns"]
    hi = w["host_end_ns"]
    secs = w["elapsed_us"] / 1e6
    overhead = (hi - lo) / 1e9 - secs
    # Discard both edges. We do not know the USB latency for individual samples.
    L = bisect_left(t, lo + 300_000_000)
    R = bisect_right(t, hi - 300_000_000)
    flags = []
    if secs < 5:
        flags.append("short_window")
    if not -0.002 <= overhead <= min(0.15, 0.02 * secs):
        flags.append("sync")
    if R - L < 2:
        return dict(quality="missing_samples", reports=max(0, R - L))
    delta = [(t[k] - t[k - 1]) / 1e9 for k in range(L + 1, R)]
    span = (t[R - 1] - t[L]) / 1e9
    rate = (R - L - 1) / span
    if not 23 <= rate <= 27 or max(delta) > 0.130 or span < secs - 0.80:
        flags.append("hid_gap")
    if (
        not all(4.4 <= v <= 5.5 for v in volts[L:R])
        or min(p[L:R]) <= 0
        or max(p[L:R]) > 5.5
    ):
        flags.append("supply")
    avg = statistics.mean(p[L:R])
    # Use the measured device duration for the full busy phase. No idle subtraction.
    return dict(
        quality=",".join(flags) if flags else "ok",
        reports=R - L,
        hz=rate,
        span_s=span,
        host_gap_ms=overhead * 1000,
        max_delta_ms=max(delta) * 1e3,
        mean_V=statistics.mean(volts[L:R]),
        mean_W=avg,
        mJ_per_request=(None if flags else 1000 * avg * secs / w["n"]),
    )


def write_csv(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        out = csv.DictWriter(f, fieldnames=fields)
        out.writeheader()
        out.writerows(rows)


def summarize(folder):
    for out in ("power.json", "power_cases.csv", "power_windows.csv"):
        (folder / out).unlink(missing_ok=True)
    data = packet_data(folder / "fnb58.csv")
    windows = [
        json.loads(line)
        for line in (folder / "windows.jsonl").read_text(encoding="ascii").splitlines()
    ]
    check(len(windows) == 72, "Incomplete energy run")
    n = windows[0]["n"]
    groups = defaultdict(list)
    analyzed = []
    for w, (block, i, case, policy, n, weight) in zip(
        windows, schedule(n), strict=True
    ):
        check(
            (w["block"], w["group"], w["id"], w["policy"], w["n"], w["weight"])
            == (block, i, case["id"], policy, n, weight),
            "Incorrect window order",
        )
        buf = common.frame(case)
        row = decode(w["reply"], case, policy, n, common.crc(buf))
        check(
            row["mhz"] == 240
            and row["elapsed_us"] == w["elapsed_us"]
            and not row["different_gate"]
            and not row["different_label"],
            "Model or clock mismatch",
        )
        measures = window(w, data)
        analyzed.append({**w, **measures})
        if measures["quality"] == "ok":
            groups[(i, policy)].append(measures["mJ_per_request"])
    write_csv(folder / "power_windows.csv", analyzed)
    result = dict(
        quality="incomplete",
        accepted=sum(len(seq) for seq in groups.values()),
        expected=72,
        method="Exploratory USB board power from the steady part of each burst, times device busy duration / requests. Three repetitions per case. No idle subtraction.",
    )
    if result["accepted"] == 72:
        percase = []
        for i, (key, case, weight) in enumerate(plan()):
            row = dict(
                id=case["id"], shard=key[0], margin_second_view=key[1], stratum_N=weight
            )
            for mode in common.MODES:
                vs = groups[(i, mode)]
                row[mode + "_median_mJ"] = statistics.median(vs)
                row[mode + "_min_mJ"] = min(vs)
                row[mode + "_max_mJ"] = max(vs)
            percase.append(row)
        write_csv(folder / "power_cases.csv", percase)
        result["quality"] = "complete_exploratory"
        result["weighted_mJ"] = {
            m: sum(r["stratum_N"] * r[m + "_median_mJ"] for r in percase) / 128
            for m in common.MODES
        }
        result["qualification"] = (
            "8 diagnostic representatives of the 128-image hardware sample, weighted by preselected stratum size. Not a measured mean on all 128 images."
        )
        result["mean_V"] = statistics.mean(w["mean_V"] for w in analyzed)
    (folder / "power.json").write_text(json.dumps(result, indent=2), encoding="ascii")
    return result


def estimate_count(smoke):
    ms = smoke["policies"]["single"]["mean_us"] / 1000
    return min(1000, max(3, math.ceil(9000 / ms)))


def capture(port, folder, meter, smoke):
    n = estimate_count(smoke)
    start = time.monotonic()
    last = None
    print(f"\nFNB58    8 кадров × 3 режима × 3 серии. В серии {n} запросов.")
    print(
        "Оставьте подключение и питание без изменений. Длительность зависит от скорости платы."
    )
    time.sleep(0.5)
    with (folder / "windows.jsonl").open("x", encoding="ascii") as f:
        for j, (block, i, case, policy, n, weight) in enumerate(schedule(n), 1):
            check(not meter.error, meter.error or "Meter error")
            if case["id"] != last:
                key = run.load(port, common.frame(case))
                last = case["id"]
            # One warm-up, then N same-policy requests without intermediate serial exchanges.
            run.send(port, f"RUN {policy[0].upper()} 1 {key}")
            warm = run.recv(port, 120)
            row = decode(warm, case, policy, 1, key)
            check(
                row["mhz"] == 240
                and not row["different_gate"]
                and not row["different_label"],
                "Warmup mismatch",
            )
            print(
                f"  {j:2}/72   {policy:6}  кадр {case['id']}  |  прошло {(time.monotonic() - start) / 60:.1f} мин",
                flush=True,
            )
            a = time.perf_counter_ns()
            run.send(port, f"RUN {policy[0].upper()} {n} {key}")
            reply = run.recv(port, max(120, 4 * n * row["us_per_request"] / 1e6 + 10))
            b = time.perf_counter_ns()
            row = decode(reply, case, policy, n, key)
            run.record(
                f,
                dict(
                    block=block,
                    group=i,
                    id=case["id"],
                    shard=int(case["shard"]),
                    policy=policy,
                    n=n,
                    weight=weight,
                    elapsed_us=row["elapsed_us"],
                    host_start_ns=a,
                    host_end_ns=b,
                    extra=row["extra"],
                    warmup=warm,
                    reply=reply,
                ),
            )
            check(
                row["mhz"] == 240
                and not row["different_gate"]
                and not row["different_label"],
                "Energy prediction mismatch",
            )
    time.sleep(0.4)
    check(not meter.error, meter.error or "Meter error")
