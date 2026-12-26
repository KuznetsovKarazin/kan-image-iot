"""Verify val and independent_test manifests against IVANO-03 coco-test-candidate.json."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from pathlib import Path
from typing import Any, Dict, List

REPRO_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = REPRO_ROOT.parent.parent
RE_COCO = re.compile(r"COCO_(?:train|val)2014_(\d+)\.jpg$")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_csv(path: Path) -> List[Dict[str, str]]:
    with open(path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def verify_manifest_tables(repro_root: Path = REPRO_ROOT, ivano_json: Path | None = None) -> Dict[str, Any]:
    """Check internal invariants of saved manifests and exact parity with IVANO-03."""
    ivano_path = ivano_json or (REPO_ROOT / "reproducibility" / "ivano-03" / "results" / "coco-test-candidate.json")
    ivano = json.loads(ivano_path.read_text(encoding="utf-8"))
    ivano_sha = sha256_file(ivano_path)
    expected_ivano_sha = "1ccb7b6d750ab2383a80e6c466bac50ed8084abb4fc7a5fe3f9a7ef95c0e4126"
    assert ivano_sha == expected_ivano_sha, f"IVANO-03 manifest SHA-256 mismatch: {ivano_sha}"

    val_rows = load_csv(repro_root / "manifests" / "val_manifest.csv")
    test_rows = load_csv(repro_root / "manifests" / "independent_test_manifest.csv")
    assert len(val_rows) == 4830, f"Expected 4830 val rows, got {len(val_rows)}"
    assert len(test_rows) == 4000, f"Expected 4000 test rows, got {len(test_rows)}"

    val_ids = {int(r["coco_id"]) for r in val_rows}
    test_ids = {int(r["coco_id"]) for r in test_rows}
    assert len(val_ids) == 4830, "Duplicate COCO IDs in val_manifest.csv"
    assert len(test_ids) == 4000, "Duplicate COCO IDs in independent_test_manifest.csv"
    assert len(val_ids & test_ids) == 0, "COCO ID overlap between val and independent_test!"

    ivano_by_name = {f"{img['label']}/{img['filename']}": img for img in ivano["images"]}
    assert len(ivano_by_name) == 4000

    disk_by_name = {r["filename"]: r for r in test_rows}
    assert set(ivano_by_name.keys()) == set(disk_by_name.keys()), "Test manifest != IVANO-03 candidate set"

    for rel, iv in ivano_by_name.items():
        tr = disk_by_name[rel]
        assert int(tr["coco_id"]) == int(iv["coco_id"])
        assert tr["label_name"] == iv["label"]
        assert tr["ivano03_flickr_id"] == str(iv["flickr_id"])

    summary = json.loads((repro_root / "manifests" / "ivano03_comparison.json").read_text(encoding="utf-8"))
    assert summary["ivano03_manifest_sha256"] == ivano_sha
    assert summary["exact_filename_and_label_match"] is True
    assert summary["exact_coco_id_match"] is True
    return {
        "val_count": len(val_rows),
        "test_count": len(test_rows),
        "val_test_coco_id_overlap": 0,
        "ivano03_match_count": len(test_rows),
        "ivano03_sha256": ivano_sha,
    }


def verify_disk_images(repro_root: Path, val_dir: Path, test_dir: Path) -> None:
    """Optionally verify actual JPEG files on disk match manifest filenames and SHA-256."""
    from torchvision import datasets

    for split_name, img_dir, csv_name in [
        ("val", val_dir, "val_manifest.csv"),
        ("independent_test", test_dir, "independent_test_manifest.csv"),
    ]:
        if not img_dir.exists():
            print(f"[SKIP disk check] Directory not present: {img_dir}")
            continue
        rows = load_csv(repro_root / "manifests" / csv_name)
        ds = datasets.ImageFolder(str(img_dir))
        assert len(ds.samples) == len(rows), f"{split_name} file count mismatch"
        for idx, ((path_str, label), row) in enumerate(zip(ds.samples, rows)):
            p = Path(path_str)
            rel = f"{ds.classes[label]}/{p.name}"
            assert rel == row["filename"], f"{split_name}[{idx}] filename mismatch: {rel} vs {row['filename']}"
            assert int(label) == int(row["label"])
            m = RE_COCO.search(p.name)
            assert m is not None and int(m.group(1)) == int(row["coco_id"])
            assert sha256_file(p) == row["sha256"], f"SHA-256 mismatch on disk for {rel}"
        print(f"[PASS disk check] {split_name}: {len(rows)} files match filename, label, COCO ID, and SHA-256.")


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify VWW-KOS-01 dataset manifests and IVANO-03 parity.")
    parser.add_argument("--val_dir", type=Path, default=REPO_ROOT / "data" / "processed" / "vww_subset" / "val")
    parser.add_argument("--test_dir", type=Path, default=REPO_ROOT / "data" / "raw" / "coco-pilot" / "images")
    parser.add_argument("--check_disk", action="store_true", help="Also verify JPEG SHA-256 hashes on disk.")
    args = parser.parse_args()

    res = verify_manifest_tables()
    print(
        f"[PASS] Manifest tables verified: val={res['val_count']}, test={res['test_count']}, "
        f"overlap={res['val_test_coco_id_overlap']}, IVANO-03 match={res['ivano03_match_count']}/4000."
    )
    if args.check_disk:
        verify_disk_images(REPRO_ROOT, args.val_dir, args.test_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
