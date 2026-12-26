"""Command-line inference and lightweight benchmarking tool for KAN person detection."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image, ImageOps, UnidentifiedImageError
from torchvision import transforms

SRC_DIR = Path(__file__).resolve().parent
REPO_ROOT = SRC_DIR.parent
for _path in (str(REPO_ROOT), str(SRC_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from utils.checkpoint import load_model_and_config, validate_threshold

SUPPORTED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
NEUTRAL_BG_RGBA = (128, 128, 128, 255)


def collect_image_paths(input_path: str | Path) -> List[Path]:
    """Collect a single image or recursively find supported images in deterministic sorted order."""
    if input_path is None or not str(input_path).strip():
        raise ValueError("Input path must not be empty.")

    path = Path(input_path)
    if not path.exists():
        raise FileNotFoundError(f"Input path does not exist: {path}")

    if path.is_file():
        if path.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
            raise ValueError(
                f"Unsupported image extension '{path.suffix}' for {path}. "
                f"Supported: {sorted(SUPPORTED_IMAGE_EXTENSIONS)}"
            )
        return [path]

    if path.is_dir():
        images = sorted(
            (
                p
                for p in path.rglob("*")
                if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
            ),
            key=lambda p: p.relative_to(path).as_posix(),
        )
        if not images:
            raise ValueError(f"No supported image files found in directory: {path}")
        return images

    raise ValueError(f"Input path is neither a file nor a directory: {path}")


def resolve_infer_device(device_arg: Optional[str]) -> torch.device:
    """Resolve and validate ``--device`` for inference without silent fallback on invalid values."""
    if device_arg is None:
        raw = "auto"
    else:
        raw = str(device_arg).strip().lower()
        if not raw:
            raise ValueError("Invalid --device '': expected 'auto', 'cpu', 'cuda', or 'cuda:N'.")

    if raw == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    if raw == "cpu":
        return torch.device("cpu")

    if raw == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("Requested device 'cuda', but CUDA is not available on this system.")
        return torch.device("cuda:0")

    if raw.startswith("cuda:"):
        idx_str = raw.split(":", 1)[1]
        if not idx_str.isdigit():
            raise ValueError(f"Invalid CUDA device '{device_arg}': expected 'cuda:<index>'.")
        idx = int(idx_str)
        if not torch.cuda.is_available():
            raise ValueError(
                f"Requested CUDA device '{device_arg}', but CUDA is not available on this system."
            )
        count = torch.cuda.device_count()
        if idx >= count:
            raise ValueError(
                f"Invalid CUDA device '{device_arg}': only {count} CUDA GPU(s) available."
            )
        return torch.device(f"cuda:{idx}")

    if raw == "mps":
        mps_backend = getattr(torch.backends, "mps", None)
        if mps_backend is None or not mps_backend.is_available():
            raise ValueError("Requested device 'mps', but MPS is not available on this system.")
        return torch.device("mps")

    raise ValueError(
        f"Unsupported device '{device_arg}': expected 'auto', 'cpu', 'cuda', or 'cuda:N'."
    )


def resolve_threshold(threshold_arg: Optional[str], model_info: Dict[str, Any]) -> Tuple[float, str]:
    """Resolve and validate classification threshold from CLI override or checkpoint metadata."""
    if threshold_arg is None or str(threshold_arg).strip().lower() == "frozen":
        frozen = model_info.get("frozen_threshold_f1_opt")
        if frozen is not None:
            return validate_threshold(frozen, name="checkpoint.frozen_threshold_f1_opt"), "frozen_threshold_f1_opt"
        default_t = model_info.get("threshold_default", 0.5)
        if default_t is None:
            return 0.5, "threshold_default"
        return validate_threshold(default_t, name="checkpoint.threshold_default"), "threshold_default"

    return validate_threshold(threshold_arg, name="--threshold"), "cli_override"


def _scale_integer_image_to_u8(img: Image.Image) -> Image.Image:
    """Scale 16-bit (``I;16*``) or 32-bit (``I``) grayscale images cleanly into ``[0, 255]`` uint8."""
    arr = np.asarray(img, dtype=np.float64)
    if img.mode.startswith("I;16") and img.mode != "I;16S":
        scaled = np.clip(arr, 0.0, 65535.0) * (255.0 / 65535.0)
    else:
        vmin = float(arr.min()) if arr.size else 0.0
        vmax = float(arr.max()) if arr.size else 0.0
        if vmin >= 0.0 and vmax <= 255.0:
            scaled = arr
        elif vmin >= 0.0 and vmax <= 65535.0 and img.mode == "I":
            scaled = arr * (255.0 / 65535.0)
        elif vmax > vmin:
            scaled = (arr - vmin) * (255.0 / (vmax - vmin))
        else:
            scaled = np.zeros_like(arr)
    u8 = np.clip(np.round(scaled), 0.0, 255.0).astype(np.uint8)
    return Image.fromarray(u8, mode="L").convert("RGB")


def prepare_rgb_image(img: Image.Image) -> Image.Image:
    """Apply EXIF orientation, integer bit-depth scaling, and alpha compositing to produce RGB."""
    transposed = ImageOps.exif_transpose(img)
    try:
        mode = transposed.mode
        if mode == "I" or mode.startswith("I;16"):
            return _scale_integer_image_to_u8(transposed)

        if mode in ("P", "PA") and (mode == "PA" or "transparency" in transposed.info):
            rgba = transposed.convert("RGBA")
            try:
                bg = Image.new("RGBA", rgba.size, NEUTRAL_BG_RGBA)
                return Image.alpha_composite(bg, rgba).convert("RGB")
            finally:
                rgba.close()

        if mode in ("RGBA", "LA", "RGBa") or "A" in transposed.getbands():
            rgba = transposed.convert("RGBA")
            try:
                bg = Image.new("RGBA", rgba.size, NEUTRAL_BG_RGBA)
                return Image.alpha_composite(bg, rgba).convert("RGB")
            finally:
                rgba.close()

        return transposed.convert("RGB")
    finally:
        if transposed is not img:
            transposed.close()


def load_rgb_image(path: str | Path) -> Image.Image:
    """Open an image file and convert it safely to normalized 8-bit RGB."""
    with Image.open(path) as img:
        return prepare_rgb_image(img)


def build_eval_transform(img_size: int) -> transforms.Compose:
    """Build standard ImageNet-normalized evaluation transform."""
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


def run_benchmark(
    model: torch.nn.Module,
    img_size: int,
    device: torch.device,
    batch_size: int = 1,
    warmup: int = 20,
    iters: int = 100,
) -> Dict[str, Any]:
    """Benchmark model latency on the selected device."""
    model = model.to(device).eval()
    sync_cuda = device.type == "cuda"
    dummy = torch.randn(batch_size, 3, img_size, img_size, dtype=torch.float32, device=device)

    with torch.inference_mode():
        for _ in range(warmup):
            _ = model(dummy)
        if sync_cuda:
            torch.cuda.synchronize(device)

        batch_times_ms: List[float] = []
        for _ in range(iters):
            if sync_cuda:
                torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            _ = model(dummy)
            if sync_cuda:
                torch.cuda.synchronize(device)
            t1 = time.perf_counter()
            batch_times_ms.append((t1 - t0) * 1000.0)

    arr = np.asarray(batch_times_ms, dtype=np.float64)
    batch_mean_ms = float(arr.mean())
    batch_median_ms = float(np.median(arr))
    per_image_mean_ms = batch_mean_ms / float(batch_size)
    per_image_median_ms = batch_median_ms / float(batch_size)

    return {
        "device": str(device),
        "batch_size": int(batch_size),
        "warmup": int(warmup),
        "iters": int(iters),
        "batch_mean_ms": batch_mean_ms,
        "batch_median_ms": batch_median_ms,
        "per_image_mean_ms": per_image_mean_ms,
        "per_image_median_ms": per_image_median_ms,
        "p95_per_image_ms": float(np.percentile(arr, 95)) / float(batch_size),
        "fps": float(batch_size * 1000.0 / batch_mean_ms) if batch_mean_ms > 0 else 0.0,
    }


def _display_name(path: Path, input_root: Path) -> str:
    if input_root.is_file():
        return path.name
    return path.relative_to(input_root).as_posix()


def predict_images(
    model: torch.nn.Module,
    image_paths: Sequence[Path],
    input_root: Path,
    img_size: int,
    threshold: float,
    device: torch.device,
    batch_size: int = 1,
) -> List[Dict[str, Any]]:
    """Run deterministic inference over ``image_paths``, isolating per-image read errors."""
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")

    model = model.to(device).eval()
    sync_cuda = device.type == "cuda"
    transform = build_eval_transform(img_size)
    records: List[Dict[str, Any]] = []

    with torch.inference_mode():
        for start in range(0, len(image_paths), batch_size):
            batch_paths = image_paths[start : start + batch_size]
            valid_items: List[Tuple[int, Path, torch.Tensor]] = []
            batch_records: List[Optional[Dict[str, Any]]] = [None] * len(batch_paths)

            for idx, p in enumerate(batch_paths):
                try:
                    rgb_img = load_rgb_image(p)
                    try:
                        tensor = transform(rgb_img)
                    finally:
                        rgb_img.close()
                    valid_items.append((idx, p, tensor))
                except (UnidentifiedImageError, OSError) as exc:
                    print(f"Error reading image '{p}': {exc}", file=sys.stderr)
                    batch_records[idx] = {
                        "filename": _display_name(p, input_root),
                        "path": str(p),
                        "prediction": "ERROR",
                        "p_person": None,
                        "threshold": float(threshold),
                        "latency_ms": None,
                        "error": f"{type(exc).__name__}: {exc}",
                    }

            if valid_items:
                batch_tensor = torch.stack([t for _, _, t in valid_items], dim=0).to(device)
                if sync_cuda:
                    torch.cuda.synchronize(device)
                t0 = time.perf_counter()
                logits = model(batch_tensor)
                probs = torch.softmax(logits.double(), dim=1)[:, 1].cpu().numpy()
                if sync_cuda:
                    torch.cuda.synchronize(device)
                t1 = time.perf_counter()

                per_img_ms = ((t1 - t0) * 1000.0) / float(len(valid_items))
                for (idx, p, _), prob in zip(valid_items, probs):
                    p_val = float(prob)
                    pred_label = "PERSON" if p_val >= threshold else "NO_PERSON"
                    batch_records[idx] = {
                        "filename": _display_name(p, input_root),
                        "path": str(p),
                        "prediction": pred_label,
                        "p_person": p_val,
                        "threshold": float(threshold),
                        "latency_ms": float(per_img_ms),
                    }

            for rec in batch_records:
                if rec is not None:
                    records.append(rec)

    return records


def format_table(records: Sequence[Dict[str, Any]]) -> str:
    """Format per-image inference predictions as a readable fixed-width table."""
    name_width = max([len("filename")] + [len(r["filename"]) for r in records])
    header = (
        f"{'filename':<{name_width}} | {'prediction':<10} | "
        f"{'p_person':>8} | {'threshold':>9} | {'latency_ms':>10}"
    )
    sep = "-" * len(header)
    lines = [header, sep]
    for r in records:
        p_str = f"{r['p_person']:8.6f}" if r["p_person"] is not None else f"{'N/A':>8}"
        lat_str = f"{r['latency_ms']:10.3f}" if r["latency_ms"] is not None else f"{'N/A':>10}"
        lines.append(
            f"{r['filename']:<{name_width}} | {r['prediction']:<10} | "
            f"{p_str} | {r['threshold']:9.6f} | {lat_str}"
        )
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="KAN Person Detection CLI Inference Tool")
    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="Path to a single image or directory of images.",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to trained checkpoint (.pt), either best.pt or deploy_fp32.pt.",
    )
    parser.add_argument(
        "--threshold",
        type=str,
        default=None,
        help="Decision threshold in [0.0, 1.0], or 'frozen' (default: checkpoint frozen_threshold_f1_opt or 0.5).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Inference device: 'auto' (default), 'cpu', 'cuda', or 'cuda:N'.",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=1,
        help="Batch size for directory inference (default: 1).",
    )
    parser.add_argument(
        "--json_out",
        type=str,
        default=None,
        help="Optional path to write structured JSON results.",
    )
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="Run warmup + timed inference benchmark and report ms/image latency and model size in kB.",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)

    try:
        if not str(args.checkpoint).strip():
            raise ValueError("--checkpoint path must not be empty.")
        if args.batch_size < 1:
            raise ValueError(f"--batch_size must be >= 1, got {args.batch_size}.")

        ckpt_path = Path(args.checkpoint)
        image_paths = collect_image_paths(args.input)
        input_path = Path(args.input)
        device = resolve_infer_device(args.device)

        model, model_info = load_model_and_config(ckpt_path, map_location="cpu")
        threshold, threshold_source = resolve_threshold(args.threshold, model_info)

        param_counts = {k: int(v) for k, v in model.get_parameter_count().items()}
        fp32_param_bytes = int(sum(p.numel() * 4 for p in model.parameters()))
        ckpt_disk_bytes = int(os.path.getsize(ckpt_path))

        records = predict_images(
            model=model,
            image_paths=image_paths,
            input_root=input_path,
            img_size=int(model_info["img_size"]),
            threshold=threshold,
            device=device,
            batch_size=args.batch_size,
        )

        valid_records = [r for r in records if r["prediction"] != "ERROR"]
        error_count = len(records) - len(valid_records)
        person_count = sum(1 for r in valid_records if r["prediction"] == "PERSON")
        no_person_count = len(valid_records) - person_count
        mean_latency_ms = (
            float(np.mean([r["latency_ms"] for r in valid_records]))
            if valid_records
            else 0.0
        )

        print(format_table(records))
        print(
            f"\nSummary: total={len(records)} | PERSON={person_count} | NO_PERSON={no_person_count} | "
            f"errors={error_count} | threshold={threshold:.6f} ({threshold_source}) | device={device} | "
            f"mean_latency={mean_latency_ms:.3f} ms/img | "
            f"fp32_params={fp32_param_bytes / 1000.0:.2f} kB | ckpt_disk={ckpt_disk_bytes / 1000.0:.2f} kB"
        )

        bench_stats: Optional[Dict[str, Any]] = None
        if args.benchmark:
            bench_stats = run_benchmark(
                model=model,
                img_size=int(model_info["img_size"]),
                device=device,
                batch_size=args.batch_size,
                warmup=20,
                iters=100,
            )
            print(
                f"Benchmark (batch_size={bench_stats['batch_size']}, {bench_stats['warmup']} warmup + {bench_stats['iters']} iters on {device}): "
                f"mean={bench_stats['per_image_mean_ms']:.4f} ms/image | "
                f"median={bench_stats['per_image_median_ms']:.4f} ms/image | "
                f"fps={bench_stats['fps']:.1f} | "
                f"fp32_param_size={fp32_param_bytes / 1000.0:.2f} kB | "
                f"checkpoint_disk_size={ckpt_disk_bytes / 1000.0:.2f} kB"
            )

        if args.json_out:
            out_path = Path(args.json_out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "metadata": {
                    "input": str(input_path),
                    "checkpoint": str(ckpt_path),
                    "device": str(device),
                    "batch_size": int(args.batch_size),
                    "img_size": int(model_info["img_size"]),
                    "preprocessor_type": model_info.get("preprocessor_type", "legacy_cnn"),
                    "best_epoch": int(model_info.get("best_epoch", 0)),
                    "threshold": float(threshold),
                    "threshold_source": threshold_source,
                    "parameters": param_counts,
                    "fp32_param_bytes": fp32_param_bytes,
                    "fp32_param_kB": fp32_param_bytes / 1000.0,
                    "checkpoint_bytes": ckpt_disk_bytes,
                    "checkpoint_size_kB": ckpt_disk_bytes / 1000.0,
                },
                "summary": {
                    "total_images": len(records),
                    "person_count": person_count,
                    "no_person_count": no_person_count,
                    "error_count": error_count,
                    "mean_latency_ms": mean_latency_ms,
                },
                "predictions": records,
                "benchmark": bench_stats,
            }
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2)

        return 1 if error_count > 0 else 0
    except (FileNotFoundError, IsADirectoryError, ValueError, RuntimeError, OSError, KeyError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
