"""Validate all log records and generate descriptive, paired timing summaries."""

import argparse
import csv
import io
import json
import math
import random
import statistics
from collections import defaultdict
from pathlib import Path

from common import HEADER_SHA, RGB_BYTES, T, W, actions, check, frame, crc

MAX_DELTA = 1e-4


def gate(policy, p):
    return int(policy == "full" or (policy == "margin" and abs(p - T) <= W))


def decode(line, case, policy, n, crc):
    fields = line.split()
    check(
        len(fields) == 12 and fields[:4] == ["RESULT", crc, policy[0].upper(), str(n)],
        "Bad response: " + line,
    )
    us, extra, positives = map(int, fields[4:7])
    p, q = map(float, fields[7:9])
    stable, ticks, mhz = map(int, fields[9:])
    check(
        us > 0 and ticks >= 0 and stable == 1 and mhz > 0,
        "Invalid runtime or nondeterministic predictions",
    )
    check(
        0 <= p <= 1 and ((extra == 0 and q == -1) or (extra == n and 0 <= q <= 1)),
        "Score range",
    )
    cpu_p, cpu_q = float(case["cpu_p"]), float(case["cpu_q"])
    err = max(abs(p - cpu_p), abs(q - cpu_q) if extra else 0)
    check(
        err <= MAX_DELTA,
        f"Score mismatch for {case['id']}: {err}. Retain log, investigate before benchmarking.",
    )
    score = (p + q) / 2 if extra else p
    pred = int(score >= T)
    check(
        positives == pred * n and extra == gate(policy, p) * n,
        "Decision differs from the returned probabilities",
    )
    refextra = gate(policy, cpu_p)
    refpred = int(((cpu_p + cpu_q) / 2 if refextra else cpu_p) >= T)
    return dict(
        id=case["id"],
        shard=case["shard"],
        policy=policy,
        n=n,
        elapsed_us=us,
        us_per_request=us / n,
        extra=extra,
        calls=n + extra,
        ticks=ticks,
        mhz=mhz,
        p=p,
        q=q if extra else "",
        max_abs_error=err,
        prediction=pred,
        cpu_prediction=refpred,
        label=int(case["label"]),
        different_gate=int(extra != refextra * n),
        different_label=int(pred != refpred),
    )


def quantile(vals, f):
    data = sorted(vals)
    j = (len(data) - 1) * f
    k = int(j)
    return data[k] + (j - k) * (data[math.ceil(j)] - data[k])


def interval(rows, first, second):
    # Average repeats within image, resample paired vectors within each shard.
    rng = random.Random(20261227)
    grouped = defaultdict(list)
    for r in rows:
        grouped[r["shard"]].append(r[first] - r[second])
    total = len(rows)
    draws = [
        sum(sum(rng.choices(a, k=len(a))) for a in grouped.values()) / total
        for _ in range(10000)
    ]
    return dict(
        delta_us=statistics.mean(r[first] - r[second] for r in rows),
        lo_us=quantile(draws, 0.025),
        hi_us=quantile(draws, 0.975),
    )


def analyze(path):
    entries = [
        json.loads(line) for line in path.read_text(encoding="ascii").splitlines()
    ]
    check(
        len(entries) > 2
        and entries[0]["type"] == "start"
        and entries[-1]["type"] == "end",
        "Incomplete log, retain for diagnosis",
    )
    header = entries[0]
    job = header["job"]
    mode = job["mode"]
    device = header["info"].split()
    check(
        header["format"] == 1
        and mode in ("study", "smoke", "burst")
        and len(device) == 14
        and device[0] == "WAKE3",
        "Incompatible log",
    )
    check(
        device[1] == header["build"]["build_id"]
        and header["build"]["sources"]["vww_weights.h"] == HEADER_SHA,
        "Wrong build or weights",
    )
    check(
        int(device[8]) == RGB_BYTES and device[2].startswith("ESP32-S3"),
        "Hardware metadata",
    )
    expected = list(actions(**job))
    check(
        len(expected) == len(entries) - 2 == entries[-1]["rows"], "Wrong number of rows"
    )
    conditions = defaultdict(list)
    rows = []
    signals = {}
    for i, ((phase, r, rep, policy, n), entry) in enumerate(
        zip(expected, entries[1:-1], strict=True)
    ):
        check(
            (
                entry["type"],
                entry["seq"],
                entry["id"],
                entry["rep"],
                entry["policy"],
                entry["n"],
            )
            == (phase, i, r["id"], rep, policy, n),
            "Sequence mismatch",
        )
        if r["id"] not in signals:
            signals[r["id"]] = crc(frame(r))
        check(entry["crc"] == signals[r["id"]], "Frame CRC mismatch")
        row = decode(entry["reply"], r, policy, n, entry["crc"])
        check(row["mhz"] == int(device[3]), "CPU frequency changed")
        rows.append(dict(phase=phase, rep=rep, **row))
        if phase == "measure":
            conditions[policy].append(row)
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    by_image = defaultdict(dict)
    summary = {}
    for policy, data in conditions.items():
        by_id = defaultdict(list)
        for r in data:
            by_id[r["id"]].append(r)
        per_image = []
        for key, rr in by_id.items():
            check(
                len(
                    set(
                        (row["extra"], row["prediction"], row["p"], row["q"])
                        for row in rr
                    )
                )
                == 1,
                "Repeat mismatch",
            )
            avg = statistics.mean(row["us_per_request"] for row in rr)
            per_image.append(avg)
            by_image[key].update(shard=rr[0]["shard"], **{policy: avg})
        summary[policy] = dict(
            images=len(by_id),
            requests=sum(r["n"] for r in data),
            extra=sum(r["extra"] for r in data),
            mean_us=statistics.mean(per_image),
            max_abs_error=max(r["max_abs_error"] for r in data),
            images_with_gate_change=sum(
                rr[0]["different_gate"] for rr in by_id.values()
            ),
            images_with_label_change=sum(
                rr[0]["different_label"] for rr in by_id.values()
            ),
        )
        if mode != "burst":
            summary[policy].update(
                median_us=statistics.median(per_image), p95_us=quantile(per_image, 0.95)
            )
    if mode != "burst":
        for key in by_image:
            rr = [r for r in rows if r["phase"] == "measure" and r["id"] == key]
            check(
                len({r["p"] for r in rr})
                == len({r["q"] for r in rr if r["extra"]})
                == 1,
                "Cross-policy scores differ",
            )
    ok = not any(r["different_gate"] or r["different_label"] for r in rows)
    result = dict(
        mode=mode,
        quality="matched" if ok else "inspect_cpu_disagreements",
        device=header["info"],
        timing_unit="image mean over repetitions; burst returns batch mean only",
        policies=summary,
    )
    if mode == "study":
        result["paired_intervals"] = {
            a + "_minus_" + b: interval(list(by_image.values()), a, b)
            for a, b in (("margin", "single"), ("margin", "full"))
        }
    if mode == "burst":
        result["seconds"] = rows[-1]["elapsed_us"] / 1e6
        check(
            rows[-1]["extra"]
            == (
                job["count"]
                if job["policy"] == "full"
                or (job["policy"] == "margin" and job["case"] == "two")
                else 0
            ),
            "Unexpected burst path",
        )
    path.with_suffix(".csv").write_text(out.getvalue(), encoding="ascii", newline="")
    path.with_suffix(".summary.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="ascii"
    )
    print(json.dumps(result, indent=2))
    print("Saved", path.with_suffix(".summary.json"))
    if not ok:
        print(
            "ATTENTION: at least one decision differs from the CPU baseline. Retain all rows for review."
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    analyze(parser.parse_args().log)
