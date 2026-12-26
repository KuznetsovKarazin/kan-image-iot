"""Self-contained model loader for all VWW-KOS-01 checkpoints on any git branch."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, Tuple

import torch
import torch.nn as nn

SCRIPT_DIR = Path(__file__).resolve().parent
REPRO_ROOT = SCRIPT_DIR.parent
SNAPSHOTS_DIR = SCRIPT_DIR / "snapshots"
if str(SNAPSHOTS_DIR) not in sys.path:
    sys.path.insert(0, str(SNAPSHOTS_DIR))

from kan_model_pr4 import (  # noqa: E402
    FastResSEPreprocessor,
    KANImageClassifier,
    MBConvSEPreprocessor,
)


class MLPHead(nn.Module):
    """Iso-parameter 2-layer MLP classification head: Linear -> SiLU -> Linear."""

    def __init__(self, in_dim: int, hidden_dim: int, num_classes: int = 2) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim, bias=True),
            nn.SiLU(inplace=True),
            nn.Linear(hidden_dim, num_classes, bias=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class CNNMLPClassifier(nn.Module):
    """CNN preprocessor + iso-parameter 2-layer MLP head (Exp 1 control)."""

    def __init__(
        self,
        preprocessor_type: str,
        feature_dim: int,
        mlp_hidden: int,
        stage_channels: Any = None,
        se_reduction: int = 4,
        mbconv_expand_ratio: int = 2,
        dropout_rate: float = 0.05,
        img_size: int = 128,
    ) -> None:
        super().__init__()
        self.preprocessor_type = preprocessor_type
        self.feature_dim = int(feature_dim)
        self.mlp_hidden = int(mlp_hidden)
        self.img_size = int(img_size)

        if preprocessor_type == "fastres_se":
            self.preprocessor = FastResSEPreprocessor(
                input_channels=3,
                output_features=feature_dim,
                stage_channels=stage_channels,
                se_reduction=se_reduction,
                dropout_rate=dropout_rate,
                img_size=img_size,
            )
        elif preprocessor_type == "mbconv_se":
            self.preprocessor = MBConvSEPreprocessor(
                input_channels=3,
                output_features=feature_dim,
                stage_channels=stage_channels,
                expand_ratio=mbconv_expand_ratio,
                se_reduction=se_reduction,
                dropout_rate=dropout_rate,
                img_size=img_size,
            )
        else:
            raise ValueError(f"Unsupported preprocessor_type: {preprocessor_type}")

        self.head = MLPHead(feature_dim, mlp_hidden, num_classes=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.preprocessor(x))


def load_kan_checkpoint(
    ckpt_path: Path,
    map_location: str | torch.device = "cpu",
) -> Tuple[KANImageClassifier, Dict[str, Any]]:
    """Load any Baseline / H1 / H2 / H3 checkpoint (.pt) using snapshots only."""
    ckpt = torch.load(ckpt_path, map_location=map_location, weights_only=True)
    model_info = ckpt.get("model_info", {}) or {}
    cfg = model_info.get("config", {}) or {}
    pre_cfg = cfg.get("preprocessor", {}) or {}
    kan_cfg = cfg.get("kan", {}) or {}

    model = KANImageClassifier(
        input_channels=pre_cfg.get("input_channels", 3),
        img_size=cfg.get("img_size", 128),
        num_classes=2,
        feature_dim=kan_cfg.get("feature_dim", 64),
        kan_hidden_dims=kan_cfg.get("hidden_dims", [32, 24, 16]),
        kan_grid=kan_cfg.get("grid", 5),
        kan_degree=kan_cfg.get("degree", 3),
        conv_channels=pre_cfg.get("conv_channels", [16, 24, 32]),
        kernel_size=pre_cfg.get("kernel_size", 3),
        use_batch_norm=pre_cfg.get("use_batch_norm", True),
        dropout_rate=kan_cfg.get("dropout_rate", 0.05),
        activation_l1=kan_cfg.get("activation_l1", 1e-5),
        stochastic_depth_rate=pre_cfg.get("stochastic_depth_rate", 0.0),
        seed=kan_cfg.get("seed", 42),
        enable_kan_regularization=kan_cfg.get("enable_kan_regularization", False),
        preprocessor_type=pre_cfg.get("preprocessor_type", "legacy_cnn"),
        stage_channels=pre_cfg.get("stage_channels"),
        se_reduction=pre_cfg.get("se_reduction", 4),
        mbconv_expand_ratio=pre_cfg.get("mbconv_expand_ratio", 2),
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, {
        "best_epoch": int(ckpt.get("epoch") or model_info.get("best_epoch") or 0),
        "img_size": int(cfg.get("img_size", 128)),
        "frozen_threshold_f1_opt": ckpt.get("frozen_threshold_f1_opt"),
    }


def load_mlp_checkpoint(
    ckpt_path: Path,
    config_path: Path,
    mlp_hidden: int,
    map_location: str | torch.device = "cpu",
) -> Tuple[CNNMLPClassifier, Dict[str, Any]]:
    """Load an H1-MLP or H3-MLP checkpoint (.pt) from config JSON."""
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    pre_cfg = cfg["preprocessor_config"]
    ds_cfg = cfg["dataset_config"]
    ckpt = torch.load(ckpt_path, map_location=map_location, weights_only=True)
    model = CNNMLPClassifier(
        preprocessor_type=pre_cfg["preprocessor_type"],
        feature_dim=pre_cfg["output_features"],
        mlp_hidden=mlp_hidden,
        stage_channels=pre_cfg.get("stage_channels"),
        se_reduction=pre_cfg.get("se_reduction", 4),
        mbconv_expand_ratio=pre_cfg.get("mbconv_expand_ratio", 2),
        dropout_rate=pre_cfg.get("dropout_rate", 0.05),
        img_size=ds_cfg["img_size"],
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    model_info = ckpt.get("model_info", {}) or {}
    return model, {
        "best_epoch": int(ckpt.get("epoch") or model_info.get("best_epoch") or 0),
        "img_size": int(ds_cfg["img_size"]),
        "frozen_threshold_f1_opt": ckpt.get("frozen_threshold_f1_opt"),
    }


def load_run_model(
    run_id: str,
    weights_dir: Path | None = None,
    role: str = "best",
    map_location: str | torch.device = "cpu",
) -> Tuple[nn.Module, Dict[str, Any]]:
    """Load any of the 10 tracked VWW-KOS-01 runs by run_id and weight role."""
    wroot = weights_dir or (REPRO_ROOT / "weights")
    if run_id in ("h1_mlp_seed42", "h3_mlp_seed42"):
        if run_id == "h1_mlp_seed42":
            cfg_path = REPRO_ROOT / "configs" / "fastres_se_compact.json"
            mlp_hidden = 203
        else:
            cfg_path = REPRO_ROOT / "configs" / "mbconv_se_isoparam.json"
            mlp_hidden = 267
        fname = "mlp_deploy_fp32.pt" if role == "deploy_fp32" else "kan_person_detector_best.pt"
        return load_mlp_checkpoint(wroot / run_id / fname, cfg_path, mlp_hidden, map_location=map_location)

    fname = "kan_person_detector_deploy_fp32.pt" if role == "deploy_fp32" else "kan_person_detector_best.pt"
    return load_kan_checkpoint(wroot / run_id / fname, map_location=map_location)
