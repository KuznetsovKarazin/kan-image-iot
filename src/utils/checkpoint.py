"""Lightweight checkpoint loading and threshold validation helpers."""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any, Dict, Tuple

import torch

UTILS_DIR = Path(__file__).resolve().parent
SRC_DIR = UTILS_DIR.parent
REPO_ROOT = SRC_DIR.parent
for _path in (str(REPO_ROOT), str(SRC_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from config import DATASET_CONFIG, KAN_CONFIG, PREPROCESSOR_CONFIG
from models.kan_model import KANImageClassifier


def validate_threshold(value: Any, name: str = "threshold") -> float:
    """Validate that ``value`` is a finite probability threshold in ``[0.0, 1.0]``."""
    if isinstance(value, bool):
        raise ValueError(f"Invalid {name} '{value}': expected a float in [0.0, 1.0], got bool.")
    try:
        threshold = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid {name} '{value}': expected a float in [0.0, 1.0].") from exc

    if not math.isfinite(threshold) or not (0.0 <= threshold <= 1.0):
        raise ValueError(
            f"Invalid {name} '{value}': must be a finite number in [0.0, 1.0]."
        )
    return threshold


def load_checkpoint_file(
    model_path: str | Path,
    map_location: str | torch.device = "cpu",
) -> Dict[str, Any]:
    """Load and validate a checkpoint dictionary using ``weights_only=True``."""
    ckpt_path = Path(model_path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    if not ckpt_path.is_file():
        raise IsADirectoryError(f"Checkpoint path is not a file: {ckpt_path}")

    checkpoint = torch.load(ckpt_path, map_location=map_location, weights_only=True)
    if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
        raise ValueError(
            f"Invalid checkpoint '{ckpt_path}': expected a mapping containing 'model_state_dict'."
        )
    return checkpoint


def build_model_from_checkpoint(
    checkpoint: Dict[str, Any],
) -> Tuple[KANImageClassifier, Dict[str, Any]]:
    """Construct ``KANImageClassifier``, load its weights, and extract metadata."""
    model_info = checkpoint.get("model_info", {}) or {}
    config = model_info.get("config", {}) or {}

    img_size = config.get("img_size", DATASET_CONFIG["img_size"])
    preprocessor_config = config.get("preprocessor", {}) or {}
    kan_config = config.get("kan", {}) or {}

    feature_dim = kan_config.get("feature_dim", KAN_CONFIG["feature_dim"])
    hidden_dims = kan_config.get("hidden_dims", KAN_CONFIG["hidden_dims"])
    grid = kan_config.get("grid", KAN_CONFIG["grid"])
    degree = kan_config.get("degree", KAN_CONFIG["degree"])
    enable_kan_regularization = kan_config.get("enable_kan_regularization", False)

    preprocessor_type = preprocessor_config.get("preprocessor_type", "legacy_cnn")
    stage_channels = preprocessor_config.get("stage_channels", None)
    se_reduction = preprocessor_config.get("se_reduction", 4)
    mbconv_expand_ratio = preprocessor_config.get("mbconv_expand_ratio", 2)
    conv_channels = preprocessor_config.get("conv_channels", PREPROCESSOR_CONFIG["conv_channels"])
    kernel_size = preprocessor_config.get("kernel_size", PREPROCESSOR_CONFIG["kernel_size"])
    use_batch_norm = preprocessor_config.get("use_batch_norm", PREPROCESSOR_CONFIG["use_batch_norm"])

    model = KANImageClassifier(
        input_channels=preprocessor_config.get("input_channels", 3),
        img_size=img_size,
        num_classes=2,
        feature_dim=feature_dim,
        kan_hidden_dims=hidden_dims,
        kan_grid=grid,
        kan_degree=degree,
        conv_channels=conv_channels,
        kernel_size=kernel_size,
        use_batch_norm=use_batch_norm,
        dropout_rate=kan_config.get("dropout_rate", KAN_CONFIG["dropout_rate"]),
        activation_l1=kan_config.get("activation_l1", KAN_CONFIG["activation_l1"]),
        stochastic_depth_rate=preprocessor_config.get(
            "stochastic_depth_rate",
            PREPROCESSOR_CONFIG.get("stochastic_depth_rate", 0.0),
        ),
        seed=kan_config.get("seed", KAN_CONFIG["seed"]),
        enable_kan_regularization=enable_kan_regularization,
        preprocessor_type=preprocessor_type,
        stage_channels=stage_channels,
        se_reduction=se_reduction,
        mbconv_expand_ratio=mbconv_expand_ratio,
    )
    model.load_state_dict(checkpoint["model_state_dict"])

    raw_epoch = checkpoint.get("epoch")
    if raw_epoch is None:
        raw_epoch = model_info.get("best_epoch")
    best_epoch = int(raw_epoch) if raw_epoch is not None else 0

    raw_acc = checkpoint.get("val_acc")
    if raw_acc is None:
        raw_acc = checkpoint.get("accuracy")
    if raw_acc is None:
        raw_acc = (model_info.get("performance") or {}).get("val_acc")
    best_accuracy = float(raw_acc) if raw_acc is not None else 0.0

    history = checkpoint.get("history")
    if not isinstance(history, dict):
        history = {}

    return model, {
        "best_epoch": best_epoch,
        "best_accuracy": best_accuracy,
        "history": history,
        "img_size": img_size,
        "feature_dim": feature_dim,
        "hidden_dims": hidden_dims,
        "grid": grid,
        "degree": degree,
        "preprocessor_type": preprocessor_type,
        "stage_channels": stage_channels,
        "se_reduction": se_reduction,
        "mbconv_expand_ratio": mbconv_expand_ratio,
        "enable_kan_regularization": enable_kan_regularization,
        "frozen_threshold_f1_opt": checkpoint.get("frozen_threshold_f1_opt"),
        "threshold_default": checkpoint.get("threshold_default", 0.5),
    }


def load_model_and_config(
    model_path: str | Path,
    map_location: str | torch.device = "cpu",
) -> Tuple[KANImageClassifier, Dict[str, Any]]:
    """Load a trained or deployment checkpoint and reconstruct the model and metadata."""
    checkpoint = load_checkpoint_file(model_path, map_location=map_location)
    return build_model_from_checkpoint(checkpoint)
