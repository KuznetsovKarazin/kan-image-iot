"""Offline cross-checks of the Wake Vision sample, screening and source tags."""

import csv
import gzip
import hashlib
import io
import json
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(name):
    p = HERE / name
    b = p.read_bytes()
    if name.endswith(".gz"):
        b = gzip.decompress(b)
    return list(csv.DictReader(io.StringIO(b.decode("ascii")))), hashlib.sha256(
        b
    ).hexdigest()


def check(ok, why):
    if not ok:
        raise ValueError(why)


def main():
    sample = json.loads((HERE / "sample.json").read_text())
    manifest, digest = read("manifest.csv.gz")
    screen, _ = read("exclusions.csv.gz")
    depictions, _ = read("depictions.csv.gz")
    matches, _ = read("matches.csv")
    check(digest == sample["manifest_sha256"], "manifest digest")
    n = len(manifest)
    check(n == sample["n"] == 6971, "size")
    ids = [r["id"] for r in manifest]
    check(ids == sorted(set(ids)), "unique and ordered IDs")
    check(len({r["rgb_sha256"] for r in manifest}) == n, "unique prepared arrays")
    check(
        {(r["shard"], int(r["row"])) for r in manifest}
        == {
            (i, j)
            for i in ("0", "8", "16", "24")
            for j in range(sample["distribution"][i]["rows"])
        },
        "incomplete shards",
    )
    for s, values in sample["distribution"].items():
        check(
            sum(int(r["label"]) for r in manifest if r["shard"] == s)
            == values["positive"],
            s,
        )
    check(
        sum(int(r["label"]) for r in manifest) == sample["positive"] == 3460, "labels"
    )
    flagged = {r["id"]: r for r in matches}
    check(len(flagged) == len(matches) == 48, "number of flags")
    retained = set()
    counts = Counter()
    categories = Counter()
    for r, q, d in zip(manifest, screen, depictions, strict=True):
        k = r["id"]
        check(
            k == q["id"] == d["id"]
            and r["label"] == d["label"]
            and k == r["filename"].split("_")[0],
            k,
        )
        f = {
            field: int(q[field])
            for field in (
                "prior_flickr",
                "near_hash",
                "within_hash",
                "exclude",
                "any_coco_flickr",
                "exact_rgb",
            )
        }
        check(set(f.values()) <= {0, 1}, k)
        counts.update(f)
        categories[
            (int(r["label"]), int(d["person_depiction"]), int(d["other_depiction"]))
        ] += 1
        check(f["near_hash"] == (int(q["min_prior"]) <= 4), k)
        check(bool(q["min_retained"]) == bool(retained), k)
        check(f["within_hash"] == (int(q["min_retained"] or 65) <= 4), k)
        check(
            f["exclude"] == max(f["prior_flickr"], f["near_hash"], f["within_hash"]), k
        )
        check((k in flagged) == bool(f["exclude"] or f["any_coco_flickr"]), k)
        if k in flagged:
            m = flagged[k]
            check(
                m["exclude"] == q["exclude"]
                and m["label"] == r["label"]
                and m["min_prior"] == q["min_prior"],
                k,
            )
            check(f["any_coco_flickr"] == bool(m["coco_id"]), k)
            check(
                f["prior_flickr"]
                == (m["split"] in ("train", "val", "ivano03", "confirm")),
                k,
            )
            check(f["near_hash"] == bool(m["nearest_coco_id"]), k)
            check(f["within_hash"] == bool(m["earlier_wake_id"]), k)
            if f["within_hash"]:
                check(m["earlier_wake_id"] in retained, k)
        if not f["exclude"]:
            retained.add(k)
            counts["positive_kept"] += int(r["label"])
    check(
        counts
        == dict(
            prior_flickr=8,
            near_hash=44,
            within_hash=1,
            exclude=44,
            any_coco_flickr=12,
            exact_rgb=0,
            positive_kept=3438,
        ),
        counts,
    )
    check(
        categories
        == {(1, 0, 0): 3460, (0, 0, 0): 3238, (0, 1, 0): 140, (0, 0, 1): 133},
        categories,
    )
    check(len(retained) == 6927, "sensitivity size")
    print(
        f"PASS. {n} Wake Vision rows, {len(retained)} retained in sensitivity analysis, {len(matches)} audit records."
    )


if __name__ == "__main__":
    main()
