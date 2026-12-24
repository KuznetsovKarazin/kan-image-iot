"""
Fast regression tests for pipeline stability and bug fixes.
Self-contained: relies only on synthetic data/checkpoints in tmp_path.
"""

import copy
import json
import subprocess
import sys
from pathlib import Path

from PIL import Image
import pytest
import torch
import torch.nn as nn
from torchvision import transforms
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, TensorDataset

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
SCRIPTS_DIR = REPO_ROOT / "scripts"
for p in (str(REPO_ROOT), str(SRC_DIR), str(SCRIPTS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import config as cfg
import analyze as analyze_mod
import train as train_mod
import download_dataset as download_mod
from models.kan_model import ImagePreprocessor, KANImageClassifier, RegularizedKAN
from utils.device import resolve_device
from utils.visualization import show_misclassified


# ---------------------------------------------------------------------------
# 1. Dataset config & resolve_eval_split behavior
# ---------------------------------------------------------------------------
def test_dataset_config_and_resolve_eval_split(tmp_path, monkeypatch, capsys):
    assert cfg.DATASET_CONFIG["val_samples_per_class"] == 2415
    assert "independent_test_dir" in cfg.DATASET_CONFIG

    subset_dir = tmp_path / "vww_subset"
    val_dir = subset_dir / "val"
    legacy_test_dir = subset_dir / "test"
    ind_dir = tmp_path / "coco-pilot" / "images"
    val_dir.mkdir(parents=True)
    legacy_test_dir.mkdir(parents=True)
    ind_dir.mkdir(parents=True)

    monkeypatch.setitem(cfg.DATASET_CONFIG, "subset_dir", subset_dir)
    monkeypatch.setitem(cfg.DATASET_CONFIG, "independent_test_dir", ind_dir)

    eval_dir, split_name = analyze_mod.resolve_eval_split(split=None)
    assert split_name == "independent_test"
    assert eval_dir == ind_dir

    legacy_dir, legacy_name = analyze_mod.resolve_eval_split(split="legacy_test")
    assert legacy_name == "legacy_test"
    assert legacy_dir == legacy_test_dir
    assert "test ⊂ val" in capsys.readouterr().out

    explicit_dir, explicit_name = analyze_mod.resolve_eval_split(test_dir=legacy_test_dir)
    assert explicit_dir == legacy_test_dir
    assert explicit_name == "custom"
    assert "test ⊂ val" in capsys.readouterr().out

    # Fallback to val with warning when independent_test_dir is missing
    missing_ind = tmp_path / "missing_ind"
    monkeypatch.setitem(cfg.DATASET_CONFIG, "independent_test_dir", missing_ind)
    fb_dir, fb_name = analyze_mod.resolve_eval_split(split=None)
    assert fb_name == "val"
    assert fb_dir == val_dir
    assert "WARNING" in capsys.readouterr().out

    # Explicit --split independent_test raises when missing
    with pytest.raises(FileNotFoundError):
        analyze_mod.resolve_eval_split(split="independent_test")


# ---------------------------------------------------------------------------
# 2. No in-place mutation of `width`, auto_save=False, and kan.speed()
# ---------------------------------------------------------------------------
def test_no_width_mutation_and_no_autosave(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    width = [64, 32, 24, 16, 2]
    model = KANImageClassifier(
        input_channels=3,
        img_size=128,
        num_classes=2,
        feature_dim=64,
        kan_hidden_dims=[32, 24, 16],
        kan_grid=5,
        kan_degree=3,
        conv_channels=[16, 24, 32],
        kernel_size=[3, 3, 3],
        enable_kan_regularization=False,
    )
    assert width == [64, 32, 24, 16, 2]
    assert model.kan.orig_width == [64, 32, 24, 16, 2]
    assert model.preprocessor.kernel_sizes == [3, 3, 3]
    assert model.kan.kan.save_act is False
    assert not (tmp_path / "model").exists()

    reg_kan = RegularizedKAN(width=width, grid=5, degree=3)
    assert width == [64, 32, 24, 16, 2]
    assert reg_kan.orig_width == [64, 32, 24, 16, 2]
    assert reg_kan.kan.save_act is False
    assert not (tmp_path / "model").exists()


# ---------------------------------------------------------------------------
# 3. Forward/backward on CPU & CUDA, kernel_size list/int, and x.flatten(1)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("dev_name", ["cpu", "cuda"])
def test_forward_backward_cpu_and_cuda(dev_name):
    if dev_name == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    device = torch.device(dev_name)

    model = KANImageClassifier(
        input_channels=3,
        img_size=128,
        num_classes=2,
        feature_dim=16,
        kan_hidden_dims=[8],
        kan_grid=3,
        kan_degree=3,
        conv_channels=[8, 12, 16],
        kernel_size=[3, 5, 3],
        enable_kan_regularization=False,
    ).to(device)
    assert model.preprocessor.kernel_sizes == [3, 5, 3]

    # Non-contiguous channels-last input verifies flatten(1) handles non-contiguous tensors
    x = torch.randn(4, 3, 128, 128, device=device).to(memory_format=torch.channels_last)
    out = model(x)
    assert out.shape == (4, 2)
    assert out.device.type == device.type
    out.sum().backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad]
    assert any(g is not None and torch.isfinite(g).all() for g in grads)


# ---------------------------------------------------------------------------
# 4. `.to(device)` synchronizes `kan.device` and `kan.input_id`
# ---------------------------------------------------------------------------
def test_to_device_syncs_pykan_state():
    model = KANImageClassifier(
        feature_dim=16,
        kan_hidden_dims=[8],
        kan_grid=3,
        kan_degree=3,
        conv_channels=[4, 8],
        kernel_size=3,
    )
    assert str(model.kan.kan.device) == "cpu"
    assert model.kan.kan.input_id.device.type == "cpu"

    target = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
    model = model.to(target)
    assert torch.device(model.kan.kan.device) == target
    assert model.kan.kan.input_id.device == target
    for layer in list(model.kan.kan.act_fun) + list(model.kan.kan.symbolic_fun):
        assert torch.device(layer.device) == target


# ---------------------------------------------------------------------------
# 5. `enable_kan_regularization=True` applies BN, Dropout, and hidden L1
# ---------------------------------------------------------------------------
def test_kan_regularization_mode():
    model = KANImageClassifier(
        feature_dim=16,
        kan_hidden_dims=[12, 8],
        kan_grid=3,
        kan_degree=3,
        conv_channels=[4, 8],
        kernel_size=3,
        use_batch_norm=True,
        dropout_rate=0.2,
        activation_l1=1e-3,
        enable_kan_regularization=True,
    )
    assert model.kan.bn_layers is not None
    assert all(isinstance(bn, nn.BatchNorm1d) for bn in model.kan.bn_layers)
    assert [bn.num_features for bn in model.kan.bn_layers] == [12, 8]
    assert model.kan.dropout is not None

    model.train()
    x = torch.randn(4, 3, 128, 128)
    out = model(x)
    assert out.shape == (4, 2)
    assert len(model.kan.activations) == 3
    reg = model.get_activation_regularization()
    assert isinstance(reg, torch.Tensor) and reg.item() > 0.0
    (out.sum() + reg).backward()


# ---------------------------------------------------------------------------
# 6. Synthetic legacy (C, 0) bn_layers checkpoint load (weights_only=True, no mutation)
# ---------------------------------------------------------------------------
def test_synthetic_legacy_checkpoint_and_non_mutating_load(tmp_path):
    base_model = KANImageClassifier(
        input_channels=3,
        img_size=128,
        num_classes=2,
        feature_dim=16,
        kan_hidden_dims=[12, 8],
        kan_grid=3,
        kan_degree=3,
        conv_channels=[4, 8],
        kernel_size=[3, 3],
        enable_kan_regularization=False,
    )
    legacy_sd = dict(base_model.state_dict())
    # Inject degenerate (C, 0) bn_layers tensors as produced by legacy code
    for idx, c in enumerate([12, 8]):
        legacy_sd[f"kan.bn_layers.{idx}.weight"] = torch.empty(c, 0)
        legacy_sd[f"kan.bn_layers.{idx}.bias"] = torch.empty(c, 0)
        legacy_sd[f"kan.bn_layers.{idx}.running_mean"] = torch.empty(c, 0)
        legacy_sd[f"kan.bn_layers.{idx}.running_var"] = torch.empty(c, 0)
        legacy_sd[f"kan.bn_layers.{idx}.num_batches_tracked"] = torch.tensor(0, dtype=torch.long)

    ckpt_path = tmp_path / "synthetic_legacy.pt"
    torch.save(
        {
            "epoch": 5,
            "val_acc": 81.5,
            "model_state_dict": legacy_sd,
            "model_info": {
                "config": {
                    "img_size": 128,
                    "preprocessor": {
                        "input_channels": 3,
                        "conv_channels": [4, 8],
                        "kernel_size": [3, 3],
                        "use_batch_norm": True,
                    },
                    "kan": {
                        "feature_dim": 16,
                        "hidden_dims": [12, 8],
                        "grid": 3,
                        "degree": 3,
                    },
                }
            },
        },
        ckpt_path,
    )

    loaded_model, info = analyze_mod.load_model_and_config(ckpt_path, map_location="cpu")
    loaded_model.eval()
    base_model.eval()
    assert info["img_size"] == 128
    assert info["hidden_dims"] == [12, 8]
    assert loaded_model.kan.enable_kan_regularization is False
    assert loaded_model.kan.bn_layers is None

    torch.manual_seed(0)
    x = torch.randn(3, 3, 128, 128)
    with torch.no_grad():
        assert torch.allclose(loaded_model(x), base_model(x), atol=1e-6)

    # Verify caller's dict is NOT mutated by load_state_dict or direct _load_from_state_dict
    orig_keys = set(legacy_sd.keys())
    orig_shape = legacy_sd["kan.bn_layers.0.weight"].shape

    reg_model = KANImageClassifier(
        input_channels=3,
        img_size=128,
        num_classes=2,
        feature_dim=16,
        kan_hidden_dims=[12, 8],
        kan_grid=3,
        kan_degree=3,
        conv_channels=[4, 8],
        kernel_size=[3, 3],
        enable_kan_regularization=True,
    )
    reg_model.load_state_dict(legacy_sd)
    assert set(legacy_sd.keys()) == orig_keys
    assert legacy_sd["kan.bn_layers.0.weight"].shape == orig_shape

    # Also test direct _load_from_state_dict call on RegularizedKAN (both modes)
    kan_sd = {k[len("kan."):]: v for k, v in legacy_sd.items() if k.startswith("kan.")}
    kan_keys_before = set(kan_sd.keys())
    loaded_model.kan._load_from_state_dict(kan_sd, "", {}, True, [], [], [])
    assert set(kan_sd.keys()) == kan_keys_before
    reg_model.kan.bn_layers[0]._load_from_state_dict(
        kan_sd, "bn_layers.0.", {}, True, [], [], []
    )
    assert kan_sd["bn_layers.0.weight"].shape == orig_shape


# ---------------------------------------------------------------------------
# 7. `analyze.py` returns non-zero exit code & avoids creating dirs on errors
# ---------------------------------------------------------------------------
def test_analyze_errors_return_nonzero_and_do_not_create_dirs(tmp_path, monkeypatch):
    out_dir = tmp_path / "exp_out"
    monkeypatch.setattr(cfg, "OUTPUT_DIR", out_dir)
    monkeypatch.setattr(analyze_mod, "OUTPUT_DIR", out_dir)

    rc = analyze_mod.main(["--model_path", str(tmp_path / "nonexistent.pt"), "--device", "cpu"])
    assert rc != 0
    assert not out_dir.exists()

    # Valid checkpoint, missing evaluation split -> also exits non-zero and creates no dirs
    model = KANImageClassifier(feature_dim=8, kan_hidden_dims=[4], kan_grid=3, conv_channels=[4])
    ckpt_path = tmp_path / "valid.pt"
    torch.save({"epoch": 1, "model_state_dict": model.state_dict()}, ckpt_path)
    monkeypatch.setitem(cfg.DATASET_CONFIG, "independent_test_dir", tmp_path / "missing_ind")

    rc2 = analyze_mod.main(
        ["--model_path", str(ckpt_path), "--split", "independent_test", "--device", "cpu"]
    )
    assert rc2 != 0
    assert not out_dir.exists()


# ---------------------------------------------------------------------------
# 8. `analyze.py` selects model img_size & `show_misclassified` works on CUDA
# ---------------------------------------------------------------------------
def test_analyze_img128_selection_and_show_misclassified_cuda(tmp_path):
    mock_results = [
        {"image_size": 96, "batch_size": 1, "batch_time_ms": 1.1, "per_image_time_ms": 1.10},
        {"image_size": 96, "batch_size": 16, "batch_time_ms": 3.2, "per_image_time_ms": 0.20},
        {"image_size": 96, "batch_size": 32, "batch_time_ms": 6.4, "per_image_time_ms": 0.20},
        {"image_size": 128, "batch_size": 1, "batch_time_ms": 2.5, "per_image_time_ms": 2.50},
        {"image_size": 128, "batch_size": 16, "batch_time_ms": 8.0, "per_image_time_ms": 0.50},
        {"image_size": 128, "batch_size": 32, "batch_time_ms": 12.8, "per_image_time_ms": 0.40},
    ]
    summary_block = analyze_mod.format_inference_summary(mock_results, image_size=128)
    assert "Input resolution: 128x128" in summary_block
    assert "Single image inference: 2.50 ms" in summary_block
    assert "Batch inference (16 images): 0.50 ms per image" in summary_block
    assert "Batch inference (32 images): 0.40 ms per image" in summary_block

    device = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
    model = KANImageClassifier(
        feature_dim=16,
        kan_hidden_dims=[8],
        kan_grid=3,
        kan_degree=3,
        conv_channels=[4, 8],
        kernel_size=3,
    ).to(device)

    images = torch.randn(4, 3, 128, 128)
    with torch.no_grad():
        preds = model(images.to(device)).argmax(dim=1).cpu()
    wrong_targets = 1 - preds
    loader = DataLoader(TensorDataset(images, wrong_targets), batch_size=4)

    fig_path = show_misclassified(
        model, loader, classes=["no_person", "person"], save_dir=tmp_path, num_images=2
    )
    assert fig_path is not None and fig_path.exists()


# ---------------------------------------------------------------------------
# 9. `train.py` CLI overrides, `--config` allowlist, and `--device auto`
# ---------------------------------------------------------------------------
def test_train_cli_overrides_config_allowlist_and_device_auto(tmp_path, monkeypatch):
    saved_training = copy.deepcopy(cfg.TRAINING_CONFIG)
    saved_kan = copy.deepcopy(cfg.KAN_CONFIG)
    try:
        monkeypatch.setattr(cfg, "OUTPUT_DIR", tmp_path)

        custom_cfg = tmp_path / "custom_cfg.json"
        custom_cfg.write_text(
            json.dumps(
                {
                    "training_config": {"epochs": 99, "batch_size": 32},
                    "kan_config": {"grid": 4},
                    "os": {"environ": "should_not_mutate"},
                    "unknown_section": {"foo": "bar"},
                }
            )
        )
        orig_os = train_mod.os

        args = train_mod.build_arg_parser().parse_args(
            [
                "--config",
                str(custom_cfg),
                "--epochs",
                "3",
                "--lr",
                "0.0005",
                "--batch_size",
                "16",
                "--precision",
                "mixed",
                "--device",
                "auto",
            ]
        )
        paths, _ = train_mod.setup_experiment(args)

        assert train_mod.os is orig_os
        assert cfg.KAN_CONFIG["grid"] == 4
        assert "_bs16_lr0.0005_" in paths["experiment_dir"].name
        saved_cfg = json.loads((paths["experiment_dir"] / "config.json").read_text())
        assert saved_cfg["training_config"]["epochs"] == 3
        assert saved_cfg["training_config"]["learning_rate"] == 0.0005
        assert saved_cfg["training_config"]["batch_size"] == 16
        assert saved_cfg["training_config"]["precision"] == "mixed"
        # Global DATASET_CONFIG Path objects remain Path instances (not mutated to str)
        assert isinstance(cfg.DATASET_CONFIG["subset_dir"], Path)

        dev = resolve_device(args.device, args.gpu_index, verbose=False)
        expected = "cuda" if torch.cuda.is_available() else "cpu"
        assert dev.type == expected
    finally:
        cfg.TRAINING_CONFIG.clear()
        cfg.TRAINING_CONFIG.update(saved_training)
        cfg.KAN_CONFIG.clear()
        cfg.KAN_CONFIG.update(saved_kan)


# ---------------------------------------------------------------------------
# 10. ReduceLROnPlateau, cuDNN determinism preservation, and EMA BN sync
# ---------------------------------------------------------------------------
def test_scheduler_determinism_and_ema_bn_sync():
    model = KANImageClassifier(
        feature_dim=16,
        kan_hidden_dims=[8],
        kan_grid=3,
        kan_degree=3,
        conv_channels=[4, 8],
        kernel_size=3,
    )
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    sched = train_mod.get_scheduler("reducelr", opt, epochs=5, factor=0.5, patience=2)
    assert isinstance(sched, ReduceLROnPlateau)
    sched.step(0.5)

    # seed_everything sets deterministic=True, benchmark=False; initialize_amp must keep it
    prev_det = torch.backends.cudnn.deterministic
    prev_bench = torch.backends.cudnn.benchmark
    try:
        train_mod.seed_everything(42)
        train_mod.initialize_amp("mixed", "cuda")
        assert torch.backends.cudnn.deterministic is True
        assert torch.backends.cudnn.benchmark is False
    finally:
        torch.backends.cudnn.deterministic = prev_det
        torch.backends.cudnn.benchmark = prev_bench

    # EMA + sync_ema_bn updates BN running_mean/var and restore() brings back live buffers
    ema = train_mod.EMA(model, decay=0.5)
    # Shift live weights and buffers away from EMA shadow
    with torch.no_grad():
        for p in model.parameters():
            p.add_(2.0)
        for m in model.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.running_mean.fill_(123.0)
    live_mean_before = model.preprocessor.conv_layers[0][1].running_mean.clone()

    # Include an odd sample count (5 with batch_size=4 -> batches [4, 1]) to test <2 guard
    loader = DataLoader(TensorDataset(torch.randn(5, 3, 128, 128), torch.zeros(5, dtype=torch.long)), batch_size=4)
    ema.apply_shadow()
    train_mod.sync_ema_bn(model, loader, torch.device("cpu"))
    ema_mean = model.preprocessor.conv_layers[0][1].running_mean.clone()
    assert not torch.allclose(ema_mean, live_mean_before)
    assert torch.isfinite(ema_mean).all()

    ema.restore()
    assert torch.allclose(model.preprocessor.conv_layers[0][1].running_mean, live_mean_before)


# ---------------------------------------------------------------------------
# 11. `scripts/download_dataset.py` never passes shell=True
# ---------------------------------------------------------------------------
def test_download_dataset_no_shell_true(monkeypatch):
    calls = []

    def fake_run(cmd, **kwargs):
        calls.append((cmd, kwargs))
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(download_mod.subprocess, "run", fake_run)
    download_mod.run_command([sys.executable, "-c", "print('ok')"])
    assert len(calls) == 1
    assert isinstance(calls[0][0], list)
    assert calls[0][1].get("shell", False) is False


# ---------------------------------------------------------------------------
# 12. Cross-validation uses val_transform (no random augs) & `--resume_from`
# ---------------------------------------------------------------------------
def test_cv_uses_val_transform_and_resume_from(tmp_path, monkeypatch):
    saved_training = copy.deepcopy(cfg.TRAINING_CONFIG)
    saved_dataset = copy.deepcopy(cfg.DATASET_CONFIG)
    saved_kan = copy.deepcopy(cfg.KAN_CONFIG)
    saved_pre = copy.deepcopy(cfg.PREPROCESSOR_CONFIG)
    try:
        subset_dir = tmp_path / "vww_subset"
        for split in ("train", "val"):
            for cls in ("no_person", "person"):
                d = subset_dir / split / cls
                d.mkdir(parents=True)
                for i in range(2):
                    Image.new("RGB", (32, 32), color=(i * 40, 10, 10)).save(d / f"{i}.jpg")

        out_dir = tmp_path / "out"
        cv_cfg = tmp_path / "cv_cfg.json"
        cv_cfg.write_text(
            json.dumps(
                {
                    "dataset_config": {"subset_dir": str(subset_dir), "img_size": 32},
                    "preprocessor_config": {"output_features": 8, "conv_channels": [4], "kernel_size": 3},
                    "kan_config": {"feature_dim": 8, "hidden_dims": [4], "grid": 3, "degree": 3},
                    "training_config": {"cross_validation_folds": 2, "num_workers": 0},
                }
            )
        )
        monkeypatch.setattr(cfg, "OUTPUT_DIR", out_dir)

        seen_folds = []

        def fake_train_single_run(**kwargs):
            seen_folds.append(
                (
                    kwargs["train_loader"].dataset.transform,
                    kwargs["val_loader"].dataset.transform,
                )
            )
            return 75.0

        monkeypatch.setattr(train_mod, "train_single_run", fake_train_single_run)
        train_mod.main(
            ["--config", str(cv_cfg), "--epochs", "1", "--batch_size", "2", "--device", "cpu"]
        )

        assert len(seen_folds) == 2
        for tr_tf, val_tf in seen_folds:
            assert tr_tf is not val_tf
            val_types = [type(t) for t in val_tf.transforms]
            tr_types = [type(t) for t in tr_tf.transforms]
            assert transforms.RandomHorizontalFlip not in val_types
            assert transforms.RandomRotation not in val_types
            assert transforms.RandomHorizontalFlip in tr_types

        # Test --resume_from (with weights_only=True) on a single-run smoke call
        resume_model = train_mod.build_model()
        with torch.no_grad():
            for p in resume_model.parameters():
                p.fill_(0.25)
        resume_ckpt = tmp_path / "resume.pt"
        torch.save({"epoch": 2, "val_acc": 80.0, "model_state_dict": resume_model.state_dict()}, resume_ckpt)

        single_cfg = tmp_path / "single_cfg.json"
        single_cfg.write_text(
            json.dumps(
                {
                    "dataset_config": {"subset_dir": str(subset_dir), "img_size": 32},
                    "preprocessor_config": {"output_features": 8, "conv_channels": [4], "kernel_size": 3},
                    "kan_config": {"feature_dim": 8, "hidden_dims": [4], "grid": 3, "degree": 3},
                    "training_config": {"cross_validation_folds": 0, "num_workers": 0},
                }
            )
        )
        resumed_models = []

        def fake_single_run(**kwargs):
            resumed_models.append(kwargs["ema"].shadow["preprocessor.projection.0.weight"].clone())
            return 80.0

        monkeypatch.setattr(train_mod, "train_single_run", fake_single_run)
        train_mod.main(
            [
                "--config",
                str(single_cfg),
                "--epochs",
                "1",
                "--batch_size",
                "2",
                "--resume_from",
                str(resume_ckpt),
                "--device",
                "cpu",
            ]
        )
        assert len(resumed_models) == 1
        assert torch.allclose(resumed_models[0], torch.full_like(resumed_models[0], 0.25))
    finally:
        cfg.TRAINING_CONFIG.clear()
        cfg.TRAINING_CONFIG.update(saved_training)
        cfg.DATASET_CONFIG.clear()
        cfg.DATASET_CONFIG.update(saved_dataset)
        cfg.KAN_CONFIG.clear()
        cfg.KAN_CONFIG.update(saved_kan)
        cfg.PREPROCESSOR_CONFIG.clear()
        cfg.PREPROCESSOR_CONFIG.update(saved_pre)

