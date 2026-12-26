"""End-to-end automated verification for reproducibility/vww-kos-01/."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from scipy.stats import binomtest
from sklearn.metrics import confusion_matrix
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

SCRIPT_DIR = Path(__file__).resolve().parent
REPRO_ROOT = SCRIPT_DIR.parent
REPO_ROOT = REPRO_ROOT.parent.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import model_zoo  # noqa: E402
import recompute_tables_and_stats as rts  # noqa: E402
import reproduce_edge_eval as ree  # noqa: E402
import verify_manifests as vm  # noqa: E402

KEY_REINFER_RUNS = [
    ("baseline_seed42", "p_Baseline_seed42"),
    ("h1_seed42", "p_H1_seed42"),
    ("h3_seed42", "p_H3_seed42"),
    ("h3_mlp_seed42", "p_H3_MLP_seed42"),
]
ALL_REINFER_RUNS = KEY_REINFER_RUNS + [
    ("h2_seed42", "p_H2_seed42"),
    ("h2_seed43", "p_H2_seed43"),
    ("h2_seed44", "p_H2_seed44"),
    ("h3_seed43", "p_H3_seed43"),
    ("h3_seed44", "p_H3_seed44"),
    ("h1_mlp_seed42", "p_H1_MLP_seed42"),
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_sha256sums(weights_dir: Path, check_weights: bool, archive_path: Path | None) -> int:
    """Verify SHA256SUMS.txt for tracked CSV/JSON artifacts and optionally weights/archive."""
    sums_path = REPRO_ROOT / "SHA256SUMS.txt"
    lines = [ln.strip() for ln in sums_path.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.strip().startswith("#")]
    checked = 0
    for ln in lines:
        expected_hash, rel_path = ln.split(None, 1)
        rel_path = rel_path.strip()
        if rel_path == "vww-kos-01-weights.tar.gz":
            if archive_path is not None and archive_path.exists():
                actual = sha256_file(archive_path)
                assert actual == expected_hash, f"Archive SHA-256 mismatch: {actual} != {expected_hash}"
                checked += 1
            continue
        if rel_path.startswith("weights/"):
            target = weights_dir / rel_path[len("weights/") :]
            if check_weights or target.exists():
                assert target.exists(), f"Missing weight file: {target}"
                actual = sha256_file(target)
                assert actual == expected_hash, f"Weight SHA-256 mismatch for {rel_path}: {actual} != {expected_hash}"
                checked += 1
            continue
        target = REPRO_ROOT / rel_path
        assert target.exists(), f"Missing tracked artifact: {target}"
        actual = sha256_file(target)
        assert actual == expected_hash, f"SHA-256 mismatch for {rel_path}: {actual} != {expected_hash}"
        checked += 1
    return checked


def verify_predictions_against_json(repro_root: Path) -> Dict[str, Any]:
    """Check 1-to-1 parity between prediction CSVs and all published result JSONs."""
    _, y_val, g_val, pv = rts.load_predictions_csv(repro_root / "predictions" / "val_predictions.csv")
    coco_test, y_test, g_test, pt = rts.load_predictions_csv(repro_root / "predictions" / "independent_test_predictions.csv")

    s3_val = json.loads((repro_root / "results" / "stage3_val_summary.json").read_text(encoding="utf-8"))
    s3_test = json.loads((repro_root / "results" / "independent_test_stage3_metrics.json").read_text(encoding="utf-8"))
    base_ref = json.loads((repro_root / "results" / "independent_test_baseline_metrics.json").read_text(encoding="utf-8"))

    # Stage 3 main models (val + independent_test)
    t_stars: Dict[str, float] = {}
    for name, col in rts.MAIN_RUNS:
        t_val = rts.select_val_f1_opt_threshold(y_val, pv[col])
        t_ref = float(s3_val["models"][name]["val_f1_opt_threshold"])
        assert abs(t_val - t_ref) < 1e-6, f"{name} val t* mismatch: {t_val} vs {t_ref}"
        t_stars[col] = t_ref

        v05 = rts.evaluate_split_at_threshold(y_val, pv[col], g_val, 0.5)
        vt = rts.evaluate_split_at_threshold(y_val, pv[col], g_val, t_ref)
        assert v05["confusion_matrix"] == s3_val["models"][name]["metrics_at_0_5"]["confusion_matrix"]
        assert vt["confusion_matrix"] == s3_val["models"][name]["metrics_at_val_f1_opt"]["confusion_matrix"]
        assert abs(v05["roc_auc"] - s3_val["models"][name]["roc_auc"]) < 1e-6

        t05 = rts.evaluate_split_at_threshold(y_test, pt[col], g_test, 0.5)
        tt = rts.evaluate_split_at_threshold(y_test, pt[col], g_test, t_ref)
        assert t05["confusion_matrix"] == s3_test["models"][name]["metrics_at_0_5"]["confusion_matrix"]
        assert tt["confusion_matrix"] == s3_test["models"][name]["metrics_at_frozen_val_f1_opt"]["confusion_matrix"]
        assert abs(t05["roc_auc"] - s3_test["models"][name]["roc_auc"]) < 1e-12

    # Baseline Stage 2 npz parity
    b_t05 = rts.evaluate_split_at_threshold(y_test, pt["p_Baseline_seed42_stage2_npz"], g_test, 0.5)
    assert b_t05["confusion_matrix"] == base_ref["independent_test"]["threshold_0_5"]["confusion_matrix"]

    # Follow-up runs (H1-MLP, H3-MLP, seeds 43/44)
    followup_map = [
        ("exp1_h1_mlp.json", "p_H1_MLP_seed42"),
        ("exp1_h3_mlp.json", "p_H3_MLP_seed42"),
        ("exp2_fastres_se_wide_seed43.json", "p_H2_seed43"),
        ("exp2_fastres_se_wide_seed44.json", "p_H2_seed44"),
        ("exp2_mbconv_se_isoparam_seed43.json", "p_H3_seed43"),
        ("exp2_mbconv_se_isoparam_seed44.json", "p_H3_seed44"),
    ]
    for jname, col in followup_map:
        obj = json.loads((repro_root / "results" / "followup" / jname).read_text(encoding="utf-8"))
        t_ref = float(obj["val_f1_opt_threshold"])
        t_calc = rts.select_val_f1_opt_threshold(y_val, pv[col])
        assert abs(t_calc - t_ref) < 1e-12, f"{col} t* mismatch: {t_calc} vs {t_ref}"
        t_stars[col] = t_ref

        assert rts.evaluate_split_at_threshold(y_val, pv[col], g_val, 0.5)["confusion_matrix"] == obj["val"]["at_0_5"]["confusion_matrix"]
        assert rts.evaluate_split_at_threshold(y_val, pv[col], g_val, t_ref)["confusion_matrix"] == obj["val"]["at_t_star"]["confusion_matrix"]
        assert rts.evaluate_split_at_threshold(y_test, pt[col], g_test, 0.5)["confusion_matrix"] == obj["independent_test"]["at_0_5"]["confusion_matrix"]
        assert rts.evaluate_split_at_threshold(y_test, pt[col], g_test, t_ref)["confusion_matrix"] == obj["independent_test"]["at_t_star"]["confusion_matrix"]

    # Check H3 vs H3-MLP discordant pairs at t* (Section 5.1)
    pred_h3 = pt["p_H3_seed42"] >= t_stars["p_H3_seed42"]
    pred_h3_mlp = pt["p_H3_MLP_seed42"] >= t_stars["p_H3_MLP_seed42"]
    mc_t = rts.mcnemar_exact(y_test, pred_h3.astype(np.int64), pred_h3_mlp.astype(np.int64))
    assert (mc_t["b_ref_correct_cand_wrong"], mc_t["c_ref_wrong_cand_correct"]) == (133, 166)
    assert abs(mc_t["exact_p_value"] - float(binomtest(133, 299, 0.5).pvalue)) < 1e-14

    print("[PASS] All 10 runs (val & independent_test), thresholds t*, confusion matrices, and H3 vs H3-MLP McNemar (133/166) verified 1-to-1.")
    return {"coco_test": coco_test, "y_test": y_test, "pt": pt, "t_stars": t_stars}


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def run_weight_reinference(
    test_dir: Path,
    weights_dir: Path,
    runs_to_check: List[Tuple[str, str]],
    saved: Dict[str, Any],
    device: torch.device,
    disable_tf32: bool,
    strict_cuda: bool = False,
) -> None:
    """Re-run inference from saved .pt weights on 4,000 test images and compare by COCO ID."""
    if disable_tf32 and device.type == "cuda":
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False

    manifest_rows = vm.load_csv(REPRO_ROOT / "manifests" / "independent_test_manifest.csv")
    eval_tf = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    test_ds = datasets.ImageFolder(str(test_dir), transform=eval_tf)
    assert len(test_ds) == 4000
    for idx, ((p_str, lbl), mrow) in enumerate(zip(test_ds.samples, manifest_rows)):
        rel = f"{test_ds.classes[lbl]}/{Path(p_str).name}"
        assert rel == mrow["filename"] and int(lbl) == int(mrow["label"]), f"Order mismatch at {idx}"

    loader = DataLoader(test_ds, batch_size=64, shuffle=False, num_workers=2, pin_memory=(device.type == "cuda"))
    live_probs: Dict[str, np.ndarray] = {}
    y_test = saved["y_test"]
    t_stars = saved["t_stars"]
    coco_ids = saved["coco_test"]

    print(f"\nRunning live weight re-inference on device={device} (cudnn.allow_tf32={torch.backends.cudnn.allow_tf32})...")
    for run_id, col in runs_to_check:
        model, _ = model_zoo.load_run_model(run_id, weights_dir=weights_dir, role="best", map_location="cpu")
        model = model.to(device).eval()
        ps, ys = [], []
        with torch.inference_mode():
            for x, y in loader:
                x = x.to(device, non_blocking=(device.type == "cuda"))
                ps.append(torch.softmax(model(x).double(), dim=1)[:, 1].cpu().numpy())
                ys.append(y.numpy())
        assert np.array_equal(np.concatenate(ys), y_test)
        p_live = np.concatenate(ps)
        live_probs[col] = p_live
        p_ref = saved["pt"][col]

        max_diff = float(np.max(np.abs(p_live - p_ref)))
        cm_ref_05 = confusion_matrix(y_test, (p_ref >= 0.5).astype(int), labels=[0, 1]).tolist()
        cm_live_05 = confusion_matrix(y_test, (p_live >= 0.5).astype(int), labels=[0, 1]).tolist()
        t_star = t_stars[col]
        cm_ref_t = confusion_matrix(y_test, (p_ref >= t_star).astype(int), labels=[0, 1]).tolist()
        cm_live_t = confusion_matrix(y_test, (p_live >= t_star).astype(int), labels=[0, 1]).tolist()

        flips_05 = np.where((p_live >= 0.5) != (p_ref >= 0.5))[0].tolist()
        flips_t = np.where((p_live >= t_star) != (p_ref >= t_star))[0].tolist()
        print(
            f"  [{run_id}] max|Δp|={max_diff:.2e} | CM@0.5={cm_live_05} (flips={len(flips_05)}) | "
            f"CM@t*={cm_live_t} (flips={len(flips_t)})"
        )
        for idx in flips_05 + flips_t:
            thr_tag = "0.5" if idx in flips_05 else f"t*={t_star:.6f}"
            print(
                f"    Boundary flip @{thr_tag}: coco_id={coco_ids[idx]} ({manifest_rows[idx]['filename']}), "
                f"y_true={y_test[idx]}, p_saved={p_ref[idx]:.10f}, p_live={p_live[idx]:.10f}"
            )
        assert len(flips_t) == 0, f"Unexpected flip at t* for {run_id}"
        if strict_cuda and device.type == "cuda" and torch.backends.cudnn.allow_tf32:
            assert max_diff == 0.0 and cm_live_05 == cm_ref_05
        else:
            # Strict IEEE-754 FP32 (CPU or CUDA allow_tf32=False) or a different CUDA GPU/cuDNN TF32 path
            # can differ slightly from RTX 3090 TF32 and flip at most 1 boundary image at 0.5 for H1/H3.
            assert max_diff < 2e-3 and len(flips_05) <= 1
            if device.type == "cuda" and torch.backends.cudnn.allow_tf32 and max_diff > 0.0:
                print(
                    f"    [NOTE] Cross-GPU/cuDNN TF32 drift observed on CUDA (max|Δp|={max_diff:.2e}, flips@0.5={len(flips_05)}); "
                    "within strict FP32 tolerance (<2e-3)."
                )

    # Compare H3 vs H3-MLP pairwise disagreements on live weights
    if "p_H3_seed42" in live_probs and "p_H3_MLP_seed42" in live_probs:
        for tag, thr_h3, thr_mlp in [
            ("@0.5", 0.5, 0.5),
            ("@t*", t_stars["p_H3_seed42"], t_stars["p_H3_MLP_seed42"]),
        ]:
            mc_live = rts.mcnemar_exact(
                y_test,
                (live_probs["p_H3_seed42"] >= thr_h3).astype(np.int64),
                (live_probs["p_H3_MLP_seed42"] >= thr_mlp).astype(np.int64),
            )
            mc_saved = rts.mcnemar_exact(
                y_test,
                (saved["pt"]["p_H3_seed42"] >= thr_h3).astype(np.int64),
                (saved["pt"]["p_H3_MLP_seed42"] >= thr_mlp).astype(np.int64),
            )
            print(
                f"  [H3 vs H3-MLP {tag}] live b/c=({mc_live['b_ref_correct_cand_wrong']}, {mc_live['c_ref_wrong_cand_correct']}), "
                f"p={mc_live['exact_p_value']:.4f} | saved b/c=({mc_saved['b_ref_correct_cand_wrong']}, {mc_saved['c_ref_wrong_cand_correct']}), "
                f"p={mc_saved['exact_p_value']:.4f}"
            )


def main() -> int:
    parser = argparse.ArgumentParser(description="Full automated verification of reproducibility/vww-kos-01.")
    parser.add_argument("--test_dir", type=Path, default=REPO_ROOT / "data" / "raw" / "coco-pilot" / "images")
    parser.add_argument("--weights_dir", type=Path, default=REPRO_ROOT / "weights")
    parser.add_argument("--archive", type=Path, default=None, help="Optional path to vww-kos-01-weights.tar.gz for SHA-256 check.")
    parser.add_argument("--check_weights", action="store_true", help="Require weights_dir/*.pt to exist and verify SHA-256.")
    parser.add_argument("--reinfer", action="store_true", help="Re-run live inference on 4,000 test images for Baseline, H1, H3, H3-MLP (seed=42).")
    parser.add_argument("--all_runs", action="store_true", help="With --reinfer, check all 10 trained runs instead of the 4 core runs.")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--disable_tf32", action="store_true", help="Disable cuDNN TF32 on CUDA for strict IEEE-754 FP32 parity with CPU.")
    parser.add_argument("--strict_cuda", action="store_true", help="Require exact 0.0 probability diff on CUDA TF32 (RTX 3090 / CUDA 13.0 reference).")
    args = parser.parse_args()

    n_sha = verify_sha256sums(args.weights_dir, args.check_weights, args.archive)
    print(f"[PASS] SHA256SUMS.txt verified ({n_sha} files matched).")

    mres = vm.verify_manifest_tables(REPRO_ROOT)
    print(f"[PASS] Manifests & IVANO-03 parity verified ({mres['ivano03_match_count']}/4000 test images).")

    saved = verify_predictions_against_json(REPRO_ROOT)
    ree.verify_saved_edge_predictions(REPRO_ROOT)

    if args.reinfer:
        assert args.test_dir.exists(), f"Missing test dataset dir: {args.test_dir}"
        runs = ALL_REINFER_RUNS if args.all_runs else KEY_REINFER_RUNS
        run_weight_reinference(
            args.test_dir,
            args.weights_dir,
            runs,
            saved,
            resolve_device(args.device),
            args.disable_tf32,
            strict_cuda=args.strict_cuda,
        )

    print("\nALL REPRODUCIBILITY CHECKS PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
