"""Export compact FP32 deployment checkpoints stripped of optimizer/EMA/history state."""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

SRC_DIR = Path(__file__).resolve().parent
REPO_ROOT = SRC_DIR.parent
for _path in (str(REPO_ROOT), str(SRC_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from utils.checkpoint import (
    build_model_from_checkpoint,
    load_checkpoint_file,
    validate_threshold,
)

DEPLOY_FILENAME = "kan_person_detector_deploy_fp32.pt"


def _resolve_entry_path(raw_path: str | Path, base_dir: Path) -> Path:
    """Resolve a checkpoint path relative to the thresholds JSON directory or repo root."""
    candidate = Path(raw_path)
    if candidate.is_absolute():
        return candidate
    rel_to_json = (base_dir / candidate).resolve()
    if rel_to_json.exists():
        return rel_to_json
    return (REPO_ROOT / candidate).resolve()


def _extract_entry_threshold(entry: Dict[str, Any]) -> Optional[float]:
    """Extract a threshold field from a JSON summary entry if present."""
    for key in ("frozen_threshold_f1_opt", "val_f1_opt_threshold", "threshold"):
        if key in entry and entry[key] is not None:
            return validate_threshold(entry[key], name=key)
    return None


def _parse_thresholds_json(thresholds_json_path: Path) -> List[Tuple[str, Path, Optional[float]]]:
    """Parse checkpoint/threshold entries from a JSON file.

    Supported schemas:
    1. ``{"models": {"name": {"checkpoint_path": "...", "val_f1_opt_threshold": 0.45}}}``
    2. ``{"name": {"checkpoint_path": "...", "threshold": 0.45}}``
    3. ``{"path/to/best.pt": 0.45}``
    4. ``[{"checkpoint_path": "...", "threshold": 0.45}]``
    """
    if not thresholds_json_path.exists():
        raise FileNotFoundError(f"Thresholds JSON not found: {thresholds_json_path}")
    if not thresholds_json_path.is_file():
        raise IsADirectoryError(f"Thresholds JSON path is not a file: {thresholds_json_path}")

    with open(thresholds_json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    base_dir = thresholds_json_path.resolve().parent
    entries: List[Tuple[str, Path, Optional[float]]] = []

    if isinstance(data, list):
        for idx, item in enumerate(data):
            if not isinstance(item, dict) or "checkpoint_path" not in item:
                raise ValueError(
                    f"Invalid list entry at index {idx} in {thresholds_json_path}: expected object with 'checkpoint_path'."
                )
            name = str(item.get("name", f"model_{idx}"))
            ckpt = _resolve_entry_path(item["checkpoint_path"], base_dir)
            thresh = _extract_entry_threshold(item)
            entries.append((name, ckpt, thresh))
        return entries

    if isinstance(data, dict):
        container = data.get("models") if isinstance(data.get("models"), dict) else data
        for key, val in container.items():
            if isinstance(val, dict):
                if "checkpoint_path" not in val:
                    raise ValueError(
                        f"Entry '{key}' in {thresholds_json_path} is missing 'checkpoint_path'."
                    )
                ckpt = _resolve_entry_path(val["checkpoint_path"], base_dir)
                thresh = _extract_entry_threshold(val)
                entries.append((str(key), ckpt, thresh))
            elif isinstance(val, (int, float)) and not isinstance(val, bool):
                ckpt = _resolve_entry_path(key, base_dir)
                thresh = validate_threshold(val, name=f"threshold[{key}]")
                entries.append((Path(key).stem, ckpt, thresh))
            else:
                raise ValueError(
                    f"Unsupported entry '{key}' in {thresholds_json_path}: expected dict or numeric threshold."
                )
        return entries

    raise ValueError(f"Unsupported JSON structure in {thresholds_json_path}: expected dict or list.")


def _lookup_val_threshold(
    checkpoint_path: Path,
    thresholds_json_path: Optional[Path],
) -> Optional[float]:
    """Find matching threshold for ``checkpoint_path`` from a thresholds JSON file if present."""
    if thresholds_json_path is None:
        return None
    resolved_ckpt = checkpoint_path.resolve()
    for _, entry_ckpt, thresh in _parse_thresholds_json(thresholds_json_path):
        if entry_ckpt.exists() and entry_ckpt.resolve() == resolved_ckpt:
            return thresh
    return None


def export_deploy_checkpoint(
    checkpoint_path: str | Path,
    output_path: Optional[str | Path] = None,
    frozen_threshold_f1_opt: Optional[float] = None,
    threshold_default: float = 0.5,
    thresholds_json: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Export a compact FP32 deploy checkpoint with weights, minimal config, and threshold."""
    validated_default = validate_threshold(threshold_default, name="threshold_default")
    if frozen_threshold_f1_opt is not None:
        frozen_threshold_f1_opt = validate_threshold(
            frozen_threshold_f1_opt, name="frozen_threshold"
        )

    ckpt_path = Path(checkpoint_path)
    raw_ckpt = load_checkpoint_file(ckpt_path, map_location="cpu")

    out_path = Path(output_path) if output_path is not None else ckpt_path.parent / DEPLOY_FILENAME
    if out_path.resolve() == ckpt_path.resolve():
        raise ValueError(
            f"Refusing to overwrite input checkpoint '{ckpt_path}'. Specify a different --output path."
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)

    model, loaded_info = build_model_from_checkpoint(raw_ckpt)
    param_counts = {k: int(v) for k, v in model.get_parameter_count().items()}

    raw_state_dict = raw_ckpt["model_state_dict"]
    clean_state_dict: Dict[str, torch.Tensor] = {}
    for key, tensor in raw_state_dict.items():
        t = tensor.detach().cpu()
        if t.is_floating_point():
            t = t.to(torch.float32)
        clean_state_dict[key] = t.clone()

    raw_info = raw_ckpt.get("model_info", {}) or {}
    raw_cfg = raw_info.get("config", {}) or {}
    compact_config = {
        "img_size": int(raw_cfg.get("img_size", loaded_info["img_size"])),
        "preprocessor": copy.deepcopy(raw_cfg.get("preprocessor", {})),
        "kan": copy.deepcopy(raw_cfg.get("kan", {})),
    }

    best_epoch = int(loaded_info.get("best_epoch", 0))

    resolved_threshold = frozen_threshold_f1_opt
    if resolved_threshold is None and raw_ckpt.get("frozen_threshold_f1_opt") is not None:
        resolved_threshold = validate_threshold(
            raw_ckpt["frozen_threshold_f1_opt"], name="checkpoint.frozen_threshold_f1_opt"
        )
    if resolved_threshold is None and thresholds_json is not None:
        resolved_threshold = _lookup_val_threshold(ckpt_path, Path(thresholds_json))
    if resolved_threshold is None:
        print(
            f"Warning: No frozen threshold provided or found for '{ckpt_path}'; "
            f"falling back to default {validated_default:.6f}.",
            file=sys.stderr,
        )
        resolved_threshold = validated_default

    deploy_payload = {
        "model_state_dict": clean_state_dict,
        "model_info": {
            "config": compact_config,
            "best_epoch": best_epoch,
            "parameters": param_counts,
        },
        "frozen_threshold_f1_opt": float(resolved_threshold),
        "threshold_default": float(validated_default),
    }

    torch.save(deploy_payload, out_path)

    src_bytes = os.path.getsize(ckpt_path)
    dst_bytes = os.path.getsize(out_path)
    return {
        "source_checkpoint": str(ckpt_path),
        "deploy_checkpoint": str(out_path),
        "best_epoch": best_epoch,
        "parameters": param_counts,
        "frozen_threshold_f1_opt": float(resolved_threshold),
        "threshold_default": float(validated_default),
        "source_bytes": src_bytes,
        "deploy_bytes": dst_bytes,
        "deploy_kB": dst_bytes / 1000.0,
        "deploy_KiB": dst_bytes / 1024.0,
        "size_reduction_factor": src_bytes / dst_bytes if dst_bytes > 0 else 0.0,
    }


def export_from_thresholds_json(thresholds_json_path: str | Path) -> Dict[str, Dict[str, Any]]:
    """Export clean FP32 deploy checkpoints for every model listed in ``thresholds_json_path``."""
    summary_path = Path(thresholds_json_path)
    entries = _parse_thresholds_json(summary_path)
    if not entries:
        raise ValueError(f"No model entries found in thresholds JSON: {summary_path}")

    results: Dict[str, Dict[str, Any]] = {}
    for model_name, ckpt_path, frozen_thresh in entries:
        results[model_name] = export_deploy_checkpoint(
            checkpoint_path=ckpt_path,
            output_path=ckpt_path.parent / DEPLOY_FILENAME,
            frozen_threshold_f1_opt=frozen_thresh,
            threshold_default=0.5,
            thresholds_json=summary_path,
        )
    return results


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Export clean FP32 deployment checkpoints.")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Path to source checkpoint (.pt) for single-checkpoint export.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Optional output path for deploy_fp32.pt (single-checkpoint mode).",
    )
    parser.add_argument(
        "--frozen_threshold",
        type=float,
        default=None,
        help="Frozen F1-optimal threshold in [0.0, 1.0] to store in deploy checkpoint.",
    )
    parser.add_argument(
        "--thresholds_json",
        type=str,
        default=None,
        help="Optional JSON path for threshold lookup (with --checkpoint) or batch export (without --checkpoint).",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)

    try:
        if args.frozen_threshold is not None:
            validate_threshold(args.frozen_threshold, name="--frozen_threshold")

        if args.checkpoint is not None:
            if not str(args.checkpoint).strip():
                raise ValueError("--checkpoint path must not be empty.")
            if args.thresholds_json is not None and not str(args.thresholds_json).strip():
                raise ValueError("--thresholds_json path must not be empty.")

            info = export_deploy_checkpoint(
                checkpoint_path=args.checkpoint,
                output_path=args.output,
                frozen_threshold_f1_opt=args.frozen_threshold,
                thresholds_json=args.thresholds_json,
            )
            print(
                f"Exported {info['deploy_checkpoint']} | "
                f"{info['source_bytes'] / 1000.0:.2f} kB -> {info['deploy_kB']:.2f} kB "
                f"({info['size_reduction_factor']:.2f}x smaller) | "
                f"t*={info['frozen_threshold_f1_opt']:.6f}"
            )
            return 0

        if args.thresholds_json is not None:
            if not str(args.thresholds_json).strip():
                raise ValueError("--thresholds_json path must not be empty.")
            if args.output is not None or args.frozen_threshold is not None:
                raise ValueError(
                    "--output and --frozen_threshold require --checkpoint and cannot be used in batch --thresholds_json mode."
                )
            results = export_from_thresholds_json(args.thresholds_json)
            for name, info in results.items():
                print(
                    f"[{name}] {info['deploy_checkpoint']} | "
                    f"{info['source_bytes'] / 1000.0:.2f} kB -> {info['deploy_kB']:.2f} kB "
                    f"({info['size_reduction_factor']:.2f}x smaller) | "
                    f"t*={info['frozen_threshold_f1_opt']:.6f}"
                )
            return 0

        raise ValueError("Provide --checkpoint <path> or --thresholds_json <path>.")
    except (FileNotFoundError, IsADirectoryError, ValueError, json.JSONDecodeError, KeyError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
