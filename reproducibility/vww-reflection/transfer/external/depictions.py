"""Reproduce the two non-demographic flags for an exploratory label-shift analysis."""

import argparse
import csv
import gzip
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq
from wake import HERE, SHARDS, N, check, fetch, write


def run(work):
    fields = [
        "filename",
        "person",
        "depiction",
        "person_depiction",
        "non-person_depiction",
    ]
    flags = {}
    for i in SHARDS:
        for r in pq.read_table(fetch(work, i), columns=fields).to_pylist():
            x, y = r["person_depiction"], r["non-person_depiction"]
            check(
                0 <= x <= 1 and 0 <= y <= 1 and x + y == r["depiction"] <= 1,
                "depiction flags",
            )
            key = r["filename"].split("_")[0]
            check(key not in flags, key)
            flags[key] = dict(
                id=key, label=r["person"], person_depiction=x, other_depiction=y
            )
    out = [flags[k] for k in sorted(flags)]
    with gzip.open(HERE / "manifest.csv.gz", "rt") as f:
        manifest = list(csv.DictReader(f))
    check(
        len(out) == N
        and all(
            r["id"] == m["id"] and r["label"] == int(m["label"])
            for r, m in zip(out, manifest, strict=True)
        ),
        "order or label",
    )
    print(Counter(tuple(r.values())[1:] for r in out))
    write(work / "depictions.csv", out)
    if (HERE / "depictions.csv.gz").exists():
        check(
            (work / "depictions.csv").read_bytes()
            == gzip.decompress((HERE / "depictions.csv.gz").read_bytes()),
            "depiction replay",
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    run(p.parse_args().work)
