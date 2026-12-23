"""Self-contained tests for `src/export_deploy.py` and `src/infer.py`."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
for p in (str(REPO_ROOT), str(SRC_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import export_deploy as export_mod
import infer as infer_mod
from models.kan_model import KANImageClassifier
from utils.checkpoint import load_model_and_config


def _build_synthetic_checkpoint(
    tmp_path: Path,
    name: str,
    preprocessor_type: str = "fastres_se",
    stage_channels: list[int] | None = None,
    feature_dim: int = 32,
    hidden_dims: list[int] | None = None,
    conv_channels: list[int] | None = None,
    epoch: int | None = 12,
    frozen_threshold: float | None = None,
    threshold_default: float = 0.5,
) -> Path:
    """Create a realistic synthetic training checkpoint in ``tmp_path``."""
    hidden_dims = hidden_dims or [8]
    conv_channels = conv_channels or [8, 12, 16]
    if stage_channels is None and preprocessor_type == "fastres_se":
        stage_channels = [8, 12, 16, 24]

    torch.manual_seed(17)
    model = KANImageClassifier(
        input_channels=3,
        img_size=128,
        num_classes=2,
        feature_dim=feature_dim,
        kan_hidden_dims=hidden_dims,
        kan_grid=3,
        kan_degree=3,
        conv_channels=conv_channels,
        kernel_size=3,
        dropout_rate=0.05,
        preprocessor_type=preprocessor_type,
        stage_channels=stage_channels,
        se_reduction=4,
        mbconv_expand_ratio=2,
    )
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    # Run one optimizer step so AdamW state buffers (exp_avg / exp_avg_sq) are populated
    loss = model(torch.randn(2, 3, 128, 128)).sum()
    loss.backward()
    opt.step()
    opt.zero_grad()

    tmp_path.mkdir(parents=True, exist_ok=True)
    ckpt_path = tmp_path / f"{name}.pt"
    payload = {
        "epoch": epoch,
        "val_acc": 88.5,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": opt.state_dict(),
        "history": {"train_loss": [0.5, 0.4], "val_acc": [80.0, 88.5]},
        "used_ema": True,
        "model_info": {
            "config": {
                "img_size": 128,
                "preprocessor": {
                    "preprocessor_type": preprocessor_type,
                    "input_channels": 3,
                    "output_features": feature_dim,
                    "conv_channels": conv_channels,
                    "stage_channels": stage_channels,
                    "se_reduction": 4,
                    "mbconv_expand_ratio": 2,
                    "kernel_size": 3,
                    "use_batch_norm": True,
                },
                "kan": {
                    "feature_dim": feature_dim,
                    "hidden_dims": hidden_dims,
                    "grid": 3,
                    "degree": 3,
                    "dropout_rate": 0.05,
                    "activation_l1": 0.0,
                    "seed": 42,
                    "enable_kan_regularization": False,
                },
            }
        },
    }
    if frozen_threshold is not None:
        payload["frozen_threshold_f1_opt"] = frozen_threshold
    if threshold_default != 0.5:
        payload["threshold_default"] = threshold_default
    torch.save(payload, ckpt_path)
    return ckpt_path


def _make_sample_images(root: Path) -> Path:
    img_dir = root / "samples"
    (img_dir / "nested").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(123)
    for rel in ["a_img.jpg", "b_img.png", "nested/c_img.bmp", "nested/d_img.webp"]:
        arr = rng.integers(0, 256, size=(160, 160, 3), dtype=np.uint8)
        Image.fromarray(arr, mode="RGB").save(img_dir / rel)
    (img_dir / "notes.txt").write_text("not an image", encoding="utf-8")
    return img_dir


def test_infer_has_no_heavy_analysis_imports():
    """`src/infer.py` must not depend on `src/analyze.py` or seaborn."""
    import ast

    for src_file in (REPO_ROOT / "src" / "infer.py", REPO_ROOT / "src" / "utils" / "checkpoint.py"):
        tree = ast.parse(src_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [a.name.split(".")[0] for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module.split(".")[0]]
            else:
                names = []
            for n in names:
                assert n not in ("analyze", "matplotlib", "seaborn", "sklearn", "tqdm"), (src_file, n)

    code = (
        "import sys; sys.path.insert(0, 'src'); import infer; "
        "banned = [m for m in ('analyze', 'seaborn') if m in sys.modules]; "
        "assert not banned, f'Unexpected heavy imports: {banned}'"
    )
    res = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr


@pytest.mark.parametrize(
    "preprocessor_type,stage_channels,feature_dim",
    [
        ("legacy_cnn", None, 16),
        ("fastres_se", [8, 12, 16, 24], 32),
        ("mbconv_se", [8, 12, 16, 24, 32], 32),
    ],
)
def test_export_deploy_roundtrip_and_parity(
    tmp_path, monkeypatch, preprocessor_type, stage_channels, feature_dim
):
    monkeypatch.chdir(tmp_path)
    best_ckpt = _build_synthetic_checkpoint(
        tmp_path,
        name=f"{preprocessor_type}_best",
        preprocessor_type=preprocessor_type,
        stage_channels=stage_channels,
        feature_dim=feature_dim,
    )
    out_ckpt = tmp_path / f"{preprocessor_type}_deploy.pt"
    expected_t = 0.4321
    info = export_mod.export_deploy_checkpoint(
        best_ckpt, output_path=out_ckpt, frozen_threshold_f1_opt=expected_t
    )
    assert out_ckpt.exists()
    assert info["size_reduction_factor"] > 1.5
    assert info["frozen_threshold_f1_opt"] == pytest.approx(expected_t, abs=1e-12)

    payload = torch.load(out_ckpt, map_location="cpu", weights_only=True)
    assert set(payload.keys()) == {
        "model_state_dict",
        "model_info",
        "frozen_threshold_f1_opt",
        "threshold_default",
    }
    assert set(payload["model_info"].keys()) == {"config", "best_epoch", "parameters"}
    assert payload["model_info"]["best_epoch"] == 12
    assert payload["threshold_default"] == 0.5

    best_model, _ = load_model_and_config(best_ckpt, map_location="cpu")
    dep_model, dep_info = load_model_and_config(out_ckpt, map_location="cpu")
    assert dep_info["best_epoch"] == 12
    assert dep_info["frozen_threshold_f1_opt"] == pytest.approx(expected_t, abs=1e-12)

    best_model.eval()
    dep_model.eval()
    torch.manual_seed(0)
    x = torch.randn(4, 3, 128, 128)
    with torch.inference_mode():
        p_best = torch.softmax(best_model(x).double(), dim=1)[:, 1].numpy()
        p_dep = torch.softmax(dep_model(x).double(), dim=1)[:, 1].numpy()
    assert float(np.max(np.abs(p_best - p_dep))) == 0.0
    assert not (tmp_path / "model").exists()


def test_export_deploy_edge_cases_and_thresholds_json(tmp_path, capsys):
    ckpt = _build_synthetic_checkpoint(tmp_path, name="epoch_none", epoch=None)

    # epoch=None handled gracefully, fallback to 0.5 emits explicit warning
    out_ckpt = tmp_path / "deploy.pt"
    info = export_mod.export_deploy_checkpoint(ckpt, output_path=out_ckpt)
    err_out = capsys.readouterr().err
    assert info["best_epoch"] == 0
    assert info["frozen_threshold_f1_opt"] == pytest.approx(0.5)
    assert "Warning:" in err_out and "0.5" in err_out

    # Guard against overwriting input checkpoint
    with pytest.raises(ValueError, match="overwrite"):
        export_mod.export_deploy_checkpoint(ckpt, output_path=ckpt, frozen_threshold_f1_opt=0.4)

    # Reject invalid thresholds (nan, inf, <0, >1)
    for bad in (float("nan"), float("inf"), float("-inf"), -0.01, 1.01):
        with pytest.raises(ValueError, match="finite"):
            export_mod.export_deploy_checkpoint(
                ckpt, output_path=tmp_path / "bad.pt", frozen_threshold_f1_opt=bad
            )
        rc = export_mod.main(
            [
                "--checkpoint",
                str(ckpt),
                "--output",
                str(tmp_path / "bad_cli.pt"),
                f"--frozen_threshold={bad}",
            ]
        )
        assert rc != 0
        assert "Error:" in capsys.readouterr().err

    # Batch export via --thresholds_json
    ckpt_a = _build_synthetic_checkpoint(tmp_path / "a", name="best", preprocessor_type="fastres_se")
    ckpt_b = _build_synthetic_checkpoint(
        tmp_path / "b",
        name="best",
        preprocessor_type="mbconv_se",
        stage_channels=[8, 12, 16, 24, 32],
    )
    thresholds_json = tmp_path / "thresholds.json"
    thresholds_json.write_text(
        json.dumps(
            {
                "models": {
                    "compact": {"checkpoint_path": str(ckpt_a), "val_f1_opt_threshold": 0.41},
                    "isoparam": {"checkpoint_path": str(ckpt_b), "val_f1_opt_threshold": 0.49},
                }
            }
        ),
        encoding="utf-8",
    )
    rc = export_mod.main(["--thresholds_json", str(thresholds_json)])
    assert rc == 0
    out_text = capsys.readouterr().out
    assert "[compact]" in out_text and "[isoparam]" in out_text
    dep_a = ckpt_a.parent / export_mod.DEPLOY_FILENAME
    dep_b = ckpt_b.parent / export_mod.DEPLOY_FILENAME
    assert dep_a.exists() and dep_b.exists()
    assert load_model_and_config(dep_a)[1]["frozen_threshold_f1_opt"] == pytest.approx(0.41)
    assert load_model_and_config(dep_b)[1]["frozen_threshold_f1_opt"] == pytest.approx(0.49)


def test_infer_image_modes_16bit_32bit_alpha_and_exif(tmp_path):
    # 16-bit unsigned grayscale (I;16) scales [0, 32768, 65535] -> [0, 128, 255]
    arr16 = np.array([[0, 32768, 65535], [16384, 49152, 0]], dtype=np.uint16)
    p16 = tmp_path / "gray16.png"
    Image.fromarray(arr16).save(p16)
    rgb16 = np.asarray(infer_mod.load_rgb_image(p16))
    assert rgb16.shape == (2, 3, 3)
    assert rgb16[0, 0].tolist() == [0, 0, 0]
    assert rgb16[0, 1].tolist() == [128, 128, 128]
    assert rgb16[0, 2].tolist() == [255, 255, 255]

    # 32-bit integer mode ('I') scales cleanly to [0, 255]
    arr32 = np.array([[0, 500000, 1000000]], dtype=np.int32)
    p32 = tmp_path / "gray32.tif"
    Image.fromarray(arr32).save(p32)
    rgb32 = np.asarray(infer_mod.load_rgb_image(p32))
    assert rgb32[0, 0].tolist() == [0, 0, 0]
    assert rgb32[0, 1].tolist() == [128, 128, 128]
    assert rgb32[0, 2].tolist() == [255, 255, 255]

    # RGBA transparent pixel composites onto neutral gray (128, 128, 128), not leaked RGB
    rgba = np.zeros((2, 2, 4), dtype=np.uint8)
    rgba[0, 0] = [255, 0, 0, 0]    # fully transparent red -> neutral gray
    rgba[0, 1] = [10, 20, 30, 255]  # opaque -> preserved
    p_rgba = tmp_path / "alpha.png"
    Image.fromarray(rgba, mode="RGBA").save(p_rgba)
    rgb_rgba = np.asarray(infer_mod.load_rgb_image(p_rgba))
    assert rgb_rgba[0, 0].tolist() == [128, 128, 128]
    assert rgb_rgba[0, 1].tolist() == [10, 20, 30]

    # LA (luminance + alpha) transparent pixel -> neutral gray
    la = np.array([[[250, 0], [40, 255]]], dtype=np.uint8)
    p_la = tmp_path / "la.png"
    Image.fromarray(la, mode="LA").save(p_la)
    rgb_la = np.asarray(infer_mod.load_rgb_image(p_la))
    assert rgb_la[0, 0].tolist() == [128, 128, 128]
    assert rgb_la[0, 1].tolist() == [40, 40, 40]

    # Palette ('P') with transparency composites onto neutral gray
    pal_img = Image.new("P", (2, 1))
    pal_img.putpalette([255, 0, 0, 0, 200, 0] + [0] * (256 * 3 - 6))
    pal_img.putdata([0, 1])
    p_pal = tmp_path / "pal.png"
    pal_img.save(p_pal, transparency=0)
    rgb_pal = np.asarray(infer_mod.load_rgb_image(p_pal))
    assert rgb_pal[0, 0].tolist() == [128, 128, 128]
    assert rgb_pal[0, 1].tolist() == [0, 200, 0]

    # EXIF orientation tag (6 = Rotate 90 CW) swaps dimensions (width=20, height=10 -> 10x20)
    img_exif = Image.new("RGB", (20, 10), color=(20, 40, 60))
    exif = img_exif.getexif()
    exif[0x0112] = 6
    p_exif = tmp_path / "exif_rot.jpg"
    img_exif.save(p_exif, exif=exif.tobytes())
    loaded_exif = infer_mod.load_rgb_image(p_exif)
    assert loaded_exif.size == (10, 20)


def test_infer_corrupt_file_in_batch_and_parity(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    best_ckpt = _build_synthetic_checkpoint(tmp_path, name="best")
    deploy_ckpt = tmp_path / "deploy_fp32.pt"
    export_mod.export_deploy_checkpoint(best_ckpt, output_path=deploy_ckpt, frozen_threshold_f1_opt=0.45)

    img_dir = _make_sample_images(tmp_path)
    # Parity check between best.pt and deploy_fp32.pt on clean folder
    json_dep = tmp_path / "dep.json"
    json_best = tmp_path / "best.json"
    assert (
        infer_mod.main(
            ["--input", str(img_dir), "--checkpoint", str(deploy_ckpt), "--device", "cpu", "--batch_size", "2", "--json_out", str(json_dep)]
        )
        == 0
    )
    capsys.readouterr()
    assert (
        infer_mod.main(
            ["--input", str(img_dir), "--checkpoint", str(best_ckpt), "--device", "cpu", "--batch_size", "2", "--json_out", str(json_best)]
        )
        == 0
    )
    capsys.readouterr()
    dep_data = json.loads(json_dep.read_text(encoding="utf-8"))
    best_data = json.loads(json_best.read_text(encoding="utf-8"))
    p_dep = np.array([r["p_person"] for r in dep_data["predictions"]])
    p_best = np.array([r["p_person"] for r in best_data["predictions"]])
    assert float(np.max(np.abs(p_dep - p_best))) == 0.0

    # Add corrupt image in batch; valid images still succeed, error is reported, rc == 1
    (img_dir / "broken.jpg").write_bytes(b"not-a-valid-jpeg-payload")
    json_err = tmp_path / "with_corrupt.json"
    rc = infer_mod.main(
        ["--input", str(img_dir), "--checkpoint", str(deploy_ckpt), "--device", "cpu", "--batch_size", "3", "--json_out", str(json_err)]
    )
    captured = capsys.readouterr()
    assert rc == 1
    assert "broken.jpg" in captured.err
    assert "errors=1" in captured.out
    err_data = json.loads(json_err.read_text(encoding="utf-8"))
    assert err_data["summary"]["total_images"] == 5
    assert err_data["summary"]["error_count"] == 1
    assert err_data["summary"]["person_count"] + err_data["summary"]["no_person_count"] == 4
    by_name = {r["filename"]: r for r in err_data["predictions"]}
    assert by_name["broken.jpg"]["prediction"] == "ERROR"
    assert by_name["broken.jpg"]["p_person"] is None
    assert isinstance(by_name["a_img.jpg"]["p_person"], float)


def test_infer_cli_validation_and_corrupt_checkpoint_thresholds(tmp_path, capsys):
    ckpt = _build_synthetic_checkpoint(tmp_path, name="valid_ckpt")
    img = tmp_path / "sample.png"
    Image.new("RGB", (64, 64), color=(10, 20, 30)).save(img)

    # Empty --input "" must fail cleanly (never silently scan cwd)
    assert infer_mod.main(["--input", "", "--checkpoint", str(ckpt), "--device", "cpu"]) == 1
    assert "Error:" in capsys.readouterr().err

    # Directory passed as --checkpoint must fail cleanly
    assert infer_mod.main(["--input", str(img), "--checkpoint", str(tmp_path), "--device", "cpu"]) == 1
    assert "Error:" in capsys.readouterr().err

    # Invalid / nonexistent --device must fail cleanly
    for bad_dev in ("", "bogus_device", "cuda:99", "cuda:abc"):
        assert infer_mod.main(["--input", str(img), "--checkpoint", str(ckpt), "--device", bad_dev]) == 1
        assert "Error:" in capsys.readouterr().err

    # NaN / inf / out-of-range checkpoint thresholds must be rejected
    for bad_t in (float("nan"), float("inf"), -0.1, 1.5):
        bad_ckpt = _build_synthetic_checkpoint(
            tmp_path, name=f"bad_t_{abs(hash(str(bad_t)))}", frozen_threshold=bad_t
        )
        assert infer_mod.main(["--input", str(img), "--checkpoint", str(bad_ckpt), "--device", "cpu"]) == 1
        assert "Error:" in capsys.readouterr().err

    bad_def_ckpt = _build_synthetic_checkpoint(
        tmp_path, name="bad_default", threshold_default=math.nan
    )
    assert infer_mod.main(["--input", str(img), "--checkpoint", str(bad_def_ckpt), "--device", "cpu"]) == 1
    assert "Error:" in capsys.readouterr().err
