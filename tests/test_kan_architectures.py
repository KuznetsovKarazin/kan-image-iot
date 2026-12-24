"""
Self-contained unit and regression tests for KAN preprocessor architectures,
training pipeline extensions, JSON configs, and checkpoint round-trips.
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn
from torch.optim.lr_scheduler import CosineAnnealingLR, SequentialLR
from torch.utils.data import DataLoader, TensorDataset
from torchvision import transforms

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
for p in (str(REPO_ROOT), str(SRC_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import analyze as analyze_mod
import config as cfg
import train as train_mod
from models.kan_model import (
    DualPool,
    FastResSEPreprocessor,
    ImagePreprocessor,
    KANImageClassifier,
    MBConvSEBlock,
    MBConvSEPreprocessor,
    SEBlock,
)
from utils.checkpoint import load_model_and_config

CONFIGS_DIR = REPO_ROOT / "configs"

ARCH_CONFIG_SPECS = [
    (
        "fastres_se_compact.json",
        {
            "exp_suffix": "_fastres_se",
            "preprocessor_type": "fastres_se",
            "stage_channels": [16, 24, 36, 56],
            "cnn": 69294,
            "kan": 7112,
            "total": 76406,
            "trainable": 75006,
            "non_trainable": 1400,
        },
    ),
    (
        "fastres_se_wide.json",
        {
            "exp_suffix": "_fastres_se_wcos5",
            "preprocessor_type": "fastres_se",
            "stage_channels": [16, 32, 48, 80],
            "cnn": 125076,
            "kan": 13640,
            "total": 138716,
            "trainable": 136276,
            "non_trainable": 2440,
        },
    ),
    (
        "mbconv_se_isoparam.json",
        {
            "exp_suffix": "_mbconv_se_wcos5",
            "preprocessor_type": "mbconv_se",
            "stage_channels": None,
            "cnn": 80672,
            "kan": 17928,
            "total": 98600,
            "trainable": 95456,
            "non_trainable": 3144,
        },
    ),
]


@pytest.fixture
def isolated_configs(tmp_path, monkeypatch):
    """Snapshot and restore all mutable config dicts around tests."""
    saved = {
        "DATASET_CONFIG": copy.deepcopy(cfg.DATASET_CONFIG),
        "AUGMENTATION_CONFIG": copy.deepcopy(cfg.AUGMENTATION_CONFIG),
        "PREPROCESSOR_CONFIG": copy.deepcopy(cfg.PREPROCESSOR_CONFIG),
        "KAN_CONFIG": copy.deepcopy(cfg.KAN_CONFIG),
        "TRAINING_CONFIG": copy.deepcopy(cfg.TRAINING_CONFIG),
    }
    monkeypatch.setattr(cfg, "OUTPUT_DIR", tmp_path)
    monkeypatch.chdir(tmp_path)
    try:
        yield tmp_path
    finally:
        for name, original in saved.items():
            target = getattr(cfg, name)
            target.clear()
            target.update(original)


def test_default_experiment_name_preserved(isolated_configs):
    assert cfg.PREPROCESSOR_CONFIG["preprocessor_type"] == "legacy_cnn"
    assert cfg.TRAINING_CONFIG["lr_scheduler"] == "cosine"
    assert cfg.TRAINING_CONFIG["warmup_epochs"] == 0
    assert (
        cfg.get_experiment_name()
        == "kan_64_32-24-16_grid5_deg3_img128_bs64_lr0.002_wd1e-05_do0.05"
    )


@pytest.mark.parametrize("cfg_file,expected", ARCH_CONFIG_SPECS)
def test_preset_configs_and_exact_param_counts(isolated_configs, cfg_file, expected):
    tmp_path = isolated_configs
    cfg_path = CONFIGS_DIR / cfg_file
    assert cfg_path.exists(), f"Missing config file: {cfg_path}"

    args = train_mod.build_arg_parser().parse_args(["--config", str(cfg_path)])
    paths, seed = train_mod.setup_experiment(args)
    assert seed == 42
    assert paths["experiment_dir"].name.endswith(expected["exp_suffix"])

    model = train_mod.build_model()
    counts = model.get_parameter_count()

    assert counts["cnn"] == expected["cnn"]
    assert counts["kan"] == expected["kan"]
    assert counts["total"] == expected["total"]
    assert counts["trainable"] == expected["trainable"]
    assert counts["non_trainable"] == expected["non_trainable"]

    se = SEBlock(16, r=4)
    assert sum(p.numel() for p in se.parameters()) == 2 * 16 * 4 + 4 + 16

    assert model.kan.kan.auto_save is False
    assert model.kan.kan.symbolic_enabled is False
    assert not (tmp_path / "model").exists()


def test_architecture_validation_guards(isolated_configs):
    cfg.PREPROCESSOR_CONFIG["output_features"] = 32
    cfg.KAN_CONFIG["feature_dim"] = 64
    with pytest.raises(ValueError, match="output_features"):
        train_mod.build_model()

    with pytest.raises(ValueError, match="Unknown preprocessor_type"):
        KANImageClassifier(preprocessor_type="invalid_arch")

    with pytest.raises(ValueError, match="4 positive stage_channels"):
        FastResSEPreprocessor(stage_channels=[16, 24, 32])

    with pytest.raises(ValueError, match="5 positive stage_channels"):
        MBConvSEPreprocessor(stage_channels=[16, 24, 32, 48])

    with pytest.raises(ValueError, match="SEBlock"):
        SEBlock(16, r=0)

    with pytest.raises(ValueError, match="MBConvSEBlock"):
        MBConvSEBlock(16, 16, expand=0)


@pytest.mark.parametrize(
    "preprocessor_type,stage_channels,feature_dim",
    [
        ("fastres_se", (16, 24, 36, 56), 32),
        ("fastres_se", (16, 32, 48, 80), 48),
        ("mbconv_se", None, 64),
    ],
)
def test_dual_pool_projection_and_forward_backward(
    preprocessor_type, stage_channels, feature_dim
):
    torch.manual_seed(42)
    model = KANImageClassifier(
        input_channels=3,
        img_size=128,
        num_classes=2,
        feature_dim=feature_dim,
        kan_hidden_dims=[12],
        kan_grid=5,
        kan_degree=3,
        dropout_rate=0.05,
        preprocessor_type=preprocessor_type,
        stage_channels=stage_channels,
        se_reduction=4,
        mbconv_expand_ratio=2,
    )

    expected_cls = (
        FastResSEPreprocessor if preprocessor_type == "fastres_se" else MBConvSEPreprocessor
    )
    assert isinstance(model.preprocessor, expected_cls)
    assert isinstance(model.preprocessor.dual_pool, DualPool)

    proj_layers = list(model.preprocessor.projection.children())
    assert isinstance(proj_layers[0], nn.Dropout)
    assert isinstance(proj_layers[1], nn.Linear)
    assert proj_layers[1].bias is None
    assert isinstance(proj_layers[2], nn.BatchNorm1d)
    assert isinstance(proj_layers[3], nn.Tanh)

    # Large inputs in train() ensure Dropout scaling 1/(1-p) stays bounded in (-1, 1)
    model.train()
    x = torch.randn(8, 3, 128, 128) * 100.0
    feats = model.preprocessor(x)
    assert feats.shape == (8, feature_dim)
    assert torch.isfinite(feats).all()
    assert (feats > -1.0).all() and (feats < 1.0).all()

    logits = model(x)
    assert logits.shape == (8, 2)
    logits.sum().backward()

    model.eval()
    with torch.no_grad():
        feats_eval = model.preprocessor(x[:2])
        assert (feats_eval > -1.0).all() and (feats_eval < 1.0).all()


def test_get_transforms_hflip_with_affine_and_grayscale_prob():
    aug_cfg = copy.deepcopy(cfg.AUGMENTATION_CONFIG)
    aug_cfg.update(
        {
            "horizontal_flip_prob": 0.5,
            "enable_random_affine": True,
            "rotation_degrees": 10,
            "translate": [0.06, 0.06],
            "scale": [0.92, 1.08],
            "enable_random_grayscale": True,
            "random_grayscale_prob": 0.25,
            "enable_color_jitter": False,
            "enable_random_perspective": False,
            "random_erase_prob": 0.0,
        }
    )
    tf = train_mod.get_transforms(aug_cfg, is_training=True)
    types = [type(t) for t in tf.transforms]
    assert transforms.RandomHorizontalFlip in types
    assert transforms.RandomAffine in types
    assert types.index(transforms.RandomHorizontalFlip) < types.index(transforms.RandomAffine)

    gray = next(t for t in tf.transforms if isinstance(t, transforms.RandomGrayscale))
    assert gray.p == pytest.approx(0.25)


def test_warmup_cosine_scheduler():
    param = nn.Parameter(torch.zeros(1))
    opt = torch.optim.AdamW([param], lr=0.002)

    sched = train_mod.get_scheduler("warmup_cosine", opt, epochs=10, warmup_epochs=4)
    assert isinstance(sched, SequentialLR)
    lrs = []
    for _ in range(10):
        lrs.append(opt.param_groups[0]["lr"])
        opt.step()
        sched.step()

    # Linear warmup: 0.1*lr -> 0.325*lr -> 0.55*lr -> 0.775*lr -> 1.0*lr
    assert lrs[0] == pytest.approx(0.0002, rel=1e-5)
    assert lrs[4] == pytest.approx(0.002, rel=1e-5)
    assert lrs[1] > lrs[0] and lrs[2] > lrs[1] and lrs[3] > lrs[2]
    assert lrs[-1] < lrs[4]

    opt2 = torch.optim.AdamW([nn.Parameter(torch.zeros(1))], lr=0.002)
    sched2 = train_mod.get_scheduler("warmup_cosine", opt2, epochs=10, warmup_epochs=0)
    assert isinstance(sched2, CosineAnnealingLR)


@pytest.mark.parametrize(
    "cfg_file",
    ["fastres_se_compact.json", "fastres_se_wide.json", "mbconv_se_isoparam.json"],
)
def test_checkpoint_save_and_roundtrip_load(isolated_configs, cfg_file):
    tmp_path = isolated_configs
    cfg_path = CONFIGS_DIR / cfg_file
    args = train_mod.build_arg_parser().parse_args(["--config", str(cfg_path), "--epochs", "1"])
    paths, _ = train_mod.setup_experiment(args)

    cfg.TRAINING_CONFIG["checkpoint_interval"] = 1
    model = train_mod.build_model()
    device = torch.device("cpu")
    optimizer = train_mod.get_optimizer(
        cfg.TRAINING_CONFIG["optimizer"],
        model.parameters(),
        cfg.TRAINING_CONFIG["learning_rate"],
        cfg.TRAINING_CONFIG["weight_decay"],
    )
    scheduler = train_mod.get_scheduler(
        cfg.TRAINING_CONFIG["lr_scheduler"],
        optimizer,
        epochs=1,
        warmup_epochs=1 if cfg.TRAINING_CONFIG["lr_scheduler"] == "warmup_cosine" else 0,
    )

    torch.manual_seed(7)
    x_data = torch.randn(8, 3, 128, 128)
    y_data = torch.tensor([0, 1, 0, 1, 0, 1, 0, 1], dtype=torch.long)
    loader = DataLoader(TensorDataset(x_data, y_data), batch_size=4)

    train_mod.train_single_run(
        model=model,
        train_loader=loader,
        val_loader=loader,
        criterion=nn.CrossEntropyLoss(),
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        model_dir=paths["model_dir"],
        figure_dir=paths["figure_dir"],
        epochs=1,
        patience=5,
        gradient_clip_val=1.0,
        ema=train_mod.EMA(model, decay=0.99, device=device),
    )

    expected_ckpts = [
        paths["model_dir"] / "kan_person_detector_best.pt",
        paths["model_dir"] / "kan_person_detector_epoch_1.pt",
        paths["model_dir"] / "kan_person_detector_final.pt",
    ]
    best_raw = torch.load(expected_ckpts[0], map_location="cpu", weights_only=True)
    test_x = torch.randn(3, 3, 128, 128)

    for ckpt_path in expected_ckpts:
        assert ckpt_path.exists()
        raw_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        pre_meta = raw_ckpt["model_info"]["config"]["preprocessor"]
        assert pre_meta["preprocessor_type"] == cfg.PREPROCESSOR_CONFIG["preprocessor_type"]
        assert pre_meta["stage_channels"] == cfg.PREPROCESSOR_CONFIG["stage_channels"]
        assert pre_meta["se_reduction"] == cfg.PREPROCESSOR_CONFIG["se_reduction"]
        assert pre_meta["mbconv_expand_ratio"] == cfg.PREPROCESSOR_CONFIG["mbconv_expand_ratio"]

        ref_model = train_mod.build_model()
        ref_model.load_state_dict(raw_ckpt["model_state_dict"])
        ref_model.eval()
        with torch.no_grad():
            y_ref = ref_model(test_x)

        loaded, info = analyze_mod.load_model_and_config(ckpt_path, map_location="cpu")
        loaded.eval()
        assert loaded.kan.kan.auto_save is False
        assert loaded.kan.kan.symbolic_enabled is False
        assert info["preprocessor_type"] == cfg.PREPROCESSOR_CONFIG["preprocessor_type"]
        assert info["stage_channels"] == cfg.PREPROCESSOR_CONFIG["stage_channels"]
        with torch.no_grad():
            y_loaded = loaded(test_x)
        assert torch.allclose(y_ref, y_loaded, atol=1e-6)

    assert best_raw["epoch"] == 1
    assert not (tmp_path / "model").exists()
