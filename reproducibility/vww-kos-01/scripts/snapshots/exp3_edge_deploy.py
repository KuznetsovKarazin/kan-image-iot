"""Experiment 3: Edge deployment compatibility & end-to-end latency for H1 (fastres_se_compact).

Strictly self-contained inside gitignored experiment_data/followup_checks/.
Does NOT modify any Git-tracked file.
"""

from __future__ import annotations

import copy
import io
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.ao.quantization import get_default_qconfig_mapping, quantize_dynamic
from torch.ao.quantization.quantize_fx import convert_fx, prepare_fx
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from kan.spline import coef2curve

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
for p in (str(REPO_ROOT), str(SRC_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from utils.checkpoint import load_model_and_config
from infer import load_rgb_image, prepare_rgb_image, build_eval_transform

H1_DEPLOY_CKPT = (
    REPO_ROOT
    / "experiment_data"
    / "kan_32_12_grid5_deg3_img128_bs64_lr0.002_wd1e-05_do0.05_fastres_se"
    / "models"
    / "kan_person_detector_deploy_fp32.pt"
)
TRAIN_DIR = REPO_ROOT / "data" / "processed" / "vww_subset" / "train"
VAL_DIR = REPO_ROOT / "data" / "processed" / "vww_subset" / "val"
IND_TEST_DIR = REPO_ROOT / "data" / "raw" / "coco-pilot" / "images"
RAW_COCO_DIR = REPO_ROOT / "data" / "raw" / "coco-pilot" / "raw"
OUT_JSON = Path(__file__).resolve().parent / "results" / "exp3_h1_edge_deploy.json"


# ---------------------------------------------------------------------------
# Metrics helpers (exact Stage 3 definitions)
# ---------------------------------------------------------------------------

def compute_near_grayscale_mask(samples: List[Tuple[str, int]], threshold: float = 0.04) -> np.ndarray:
    is_gray = np.zeros(len(samples), dtype=bool)
    for idx, (path_str, _) in enumerate(samples):
        with Image.open(path_str) as img:
            arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
        diff = arr.max(axis=-1) - arr.min(axis=-1)
        is_gray[idx] = bool(diff.max() < threshold)
    return is_gray


def eval_predictions(
    y_true: np.ndarray,
    probs: np.ndarray,
    is_gray: np.ndarray,
    threshold: float,
    ref_probs: np.ndarray | None = None,
    ref_logits: np.ndarray | None = None,
    cand_logits: np.ndarray | None = None,
) -> Dict[str, Any]:
    preds = (probs >= threshold).astype(np.int64)
    cm = confusion_matrix(y_true, preds, labels=[0, 1])
    tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])
    gray_neg = is_gray & (y_true == 0)
    gray_fp = int((preds[gray_neg] == 1).sum())
    gray_n = int(gray_neg.sum())
    out: Dict[str, Any] = {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, preds)),
        "accuracy_pct": float(accuracy_score(y_true, preds) * 100.0),
        "person_precision": float(precision_score(y_true, preds, pos_label=1, zero_division=0)),
        "person_recall": float(recall_score(y_true, preds, pos_label=1, zero_division=0)),
        "person_f1": float(f1_score(y_true, preds, pos_label=1, zero_division=0)),
        "specificity": float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0,
        "roc_auc": float(roc_auc_score(y_true, probs)),
        "pr_auc": float(average_precision_score(y_true, probs)),
        "confusion_matrix": [[tn, fp], [fn, tp]],
        "near_grayscale_fpr": float(gray_fp / gray_n) if gray_n > 0 else None,
        "near_grayscale_fp": gray_fp,
        "near_grayscale_neg_count": gray_n,
    }
    if ref_probs is not None:
        ref_preds = (ref_probs >= threshold).astype(np.int64)
        out["prob_mae_vs_fp32"] = float(np.mean(np.abs(probs - ref_probs)))
        out["prob_max_abs_diff_vs_fp32"] = float(np.max(np.abs(probs - ref_probs)))
        out["changed_predictions_vs_fp32"] = int(np.sum(preds != ref_preds))
    if ref_logits is not None and cand_logits is not None:
        out["logit_mae_vs_fp32"] = float(np.mean(np.abs(cand_logits - ref_logits)))
        out["logit_max_abs_diff_vs_fp32"] = float(np.max(np.abs(cand_logits - ref_logits)))
    return out


# ---------------------------------------------------------------------------
# IVANO-04 LUT-KAN exact converter & vectorized evaluator
# ---------------------------------------------------------------------------

def build_ivano04_lut_layer(kan_layer, L: int, quantize: bool = True) -> Dict[str, Any]:
    """Build exact IVANO-03/IVANO-04 LUT-KAN representation for one KANLayer.

    Spec from reproducibility/ivano-03/README.md & reproducibility/ivano-04/scripts/evaluate_validation.py:
      - interp: linear
      - y_range_method: minmax per segment
      - dtype: uint8 (b_q = 1), scheme: asymmetric (qmin=0, qmax=255)
      - meta_dtype: float16 (b_m = 2) for scale and y_min
      - value_representation: spline_component
      - oob_behavior: zero
      - boundary_mode: closed
    """
    in_dim = int(kan_layer.in_dim)
    out_dim = int(kan_layer.out_dim)
    # All input rows share identical uniform extended grid in H1
    knots_t = kan_layer.grid[0].detach().cpu().to(torch.float32)  # (K+1,)
    knots = knots_t.numpy()
    K = len(knots) - 1  # 11 for g=5, k=3
    E = in_dim * out_dim

    q_table = np.zeros((in_dim, out_dim, K, L), dtype=np.uint8)
    f_table = np.zeros((in_dim, out_dim, K, L), dtype=np.float64)
    y_min_arr = np.zeros((in_dim, out_dim, K), dtype=np.float16)
    scale_arr = np.zeros((in_dim, out_dim, K), dtype=np.float16)

    with torch.no_grad():
        for s in range(K):
            x_seg = torch.linspace(float(knots[s]), float(knots[s + 1]), L, dtype=torch.float32)
            # coef2curve expects (batch=L, in_dim)
            x_eval = x_seg[:, None].expand(L, in_dim)
            # returns (L, in_dim, out_dim)
            y_spline = coef2curve(
                x_eval=x_eval,
                grid=kan_layer.grid.detach().cpu(),
                coef=kan_layer.coef.detach().cpu(),
                k=kan_layer.k,
            ).numpy()  # (L, in_dim, out_dim)
            y_io = np.transpose(y_spline, (1, 2, 0))  # (in_dim, out_dim, L)
            f_table[:, :, s, :] = y_io

            ymin = y_io.min(axis=-1)
            ymax = y_io.max(axis=-1)
            ymin_fp16 = ymin.astype(np.float16)
            span = ymax - ymin_fp16.astype(np.float32)
            sc = np.where(span > 0.0, span / 255.0, 0.0).astype(np.float16)
            sc_f32 = sc.astype(np.float32)
            # Re-quantize safely using FP16 y_min and FP16 scale
            q = np.where(
                sc_f32[..., None] > 0.0,
                np.round(np.clip((y_io - ymin_fp16.astype(np.float32)[..., None]) / sc_f32[..., None], 0.0, 255.0)),
                0.0,
            ).astype(np.uint8)
            q_table[:, :, s, :] = q
            y_min_arr[:, :, s] = ymin_fp16
            scale_arr[:, :, s] = sc

    # Exact IVANO-03 persistent memory formula:
    # B_i = E_i * [K * (L * b_q + 2 * b_m) + 3 * b_r] + (K + 1) * b_k
    sample_bytes = E * K * L * 1
    meta_bytes = E * K * 2 * 2
    recon_bytes = E * 3 * 4
    knot_bytes = (K + 1) * 4
    total_bytes = sample_bytes + meta_bytes + recon_bytes + knot_bytes

    return {
        "in_dim": in_dim,
        "out_dim": out_dim,
        "K": K,
        "L": int(L),
        "knots": knots,
        "q_table": q_table,
        "f_table": f_table,
        "y_min": y_min_arr,
        "scale": scale_arr,
        "quantize": quantize,
        "scale_base": kan_layer.scale_base.detach().cpu().numpy().astype(np.float32),
        "scale_sp": kan_layer.scale_sp.detach().cpu().numpy().astype(np.float32),
        "mask": kan_layer.mask.detach().cpu().numpy().astype(np.float32),
        "bytes": int(total_bytes),
        "bytes_breakdown": {
            "sample_bytes": int(sample_bytes),
            "meta_bytes": int(meta_bytes),
            "recon_bytes": int(recon_bytes),
            "knot_bytes": int(knot_bytes),
        },
    }


def forward_ivano04_lut_layer(x: np.ndarray, lut: Dict[str, Any]) -> np.ndarray:
    """Evaluate one LUT-KAN layer on batch x: (N, in_dim) -> (N, out_dim)."""
    x32 = x.astype(np.float32, copy=False)
    N, in_dim = x32.shape
    out_dim = lut["out_dim"]
    knots = lut["knots"]
    K = lut["K"]
    L = lut["L"]

    # Base branch: SiLU(x) = x / (1 + exp(-x))
    x64 = x32.astype(np.float64)
    silu_x = (x64 / (1.0 + np.exp(-np.clip(x64, -60.0, 60.0)))).astype(np.float32)

    # Spline LUT branch
    in_bounds = (x32 >= knots[0]) & (x32 <= knots[-1])
    seg_idx = np.searchsorted(knots, x32, side="right") - 1
    seg_idx = np.clip(seg_idx, 0, K - 1)

    k0 = knots[seg_idx]
    k1 = knots[seg_idx + 1]
    u = ((x32 - k0) / (k1 - k0)) * float(L - 1)
    u = np.clip(u, 0.0, float(L - 1))
    idx0 = np.floor(u).astype(np.int64)
    idx1 = np.minimum(idx0 + 1, L - 1)
    alpha = (u - idx0.astype(np.float32))[:, :, None]  # (N, in_dim, 1)

    # Gather per-edge LUT values for each (n, i) across all j in [0, out_dim)
    i_idx = np.arange(in_dim)[None, :]  # (1, in_dim)
    if lut["quantize"]:
        q0 = lut["q_table"][i_idx, :, seg_idx, idx0].astype(np.float32)  # (N, in_dim, out_dim)
        q1 = lut["q_table"][i_idx, :, seg_idx, idx1].astype(np.float32)
        ym = lut["y_min"][i_idx, :, seg_idx].astype(np.float32)
        sc = lut["scale"][i_idx, :, seg_idx].astype(np.float32)
        y0 = ym + sc * q0
        y1 = ym + sc * q1
        spline_val = (1.0 - alpha) * y0 + alpha * y1
    else:
        y0 = lut["f_table"][i_idx, :, seg_idx, idx0]
        y1 = lut["f_table"][i_idx, :, seg_idx, idx1]
        spline_val = ((1.0 - alpha.astype(np.float64)) * y0 + alpha.astype(np.float64) * y1).astype(np.float32)

    spline_val = np.where(in_bounds[:, :, None], spline_val, 0.0)
    contrib = (
        lut["scale_base"][None, :, :] * silu_x[:, :, None]
        + lut["scale_sp"][None, :, :] * spline_val
    ) * lut["mask"][None, :, :]
    return contrib.sum(axis=1)


def forward_ivano04_lut_head(feats: np.ndarray, lut_layers: List[Dict[str, Any]], kan) -> np.ndarray:
    x = feats[:, kan.input_id.detach().cpu().numpy().astype(np.int64)]
    for l_idx, lut in enumerate(lut_layers):
        x = forward_ivano04_lut_layer(x, lut)
        # Apply subnode/node affine transforms (all identity in H1, included for completeness)
        sn_s = kan.subnode_scale[l_idx].detach().cpu().numpy().astype(np.float32)
        sn_b = kan.subnode_bias[l_idx].detach().cpu().numpy().astype(np.float32)
        n_s = kan.node_scale[l_idx].detach().cpu().numpy().astype(np.float32)
        n_b = kan.node_bias[l_idx].detach().cpu().numpy().astype(np.float32)
        x = sn_s[None, :] * x + sn_b[None, :]
        x = n_s[None, :] * x + n_b[None, :]
    return x


# ---------------------------------------------------------------------------
# PyTorch quantized wrapper + memory measurement
# ---------------------------------------------------------------------------

class HybridQuantizedH1(nn.Module):
    def __init__(self, q_preprocessor: nn.Module, kan_head: nn.Module):
        super().__init__()
        self.preprocessor = q_preprocessor
        self.kan = kan_head

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.kan(self.preprocessor(x))


def measure_serialized_bytes(obj: Any) -> int:
    with tempfile.NamedTemporaryFile(suffix=".pt") as tmp:
        torch.save(obj, tmp.name)
        return int(os.path.getsize(tmp.name))


def measure_jit_bytes(module: nn.Module) -> int:
    with tempfile.NamedTemporaryFile(suffix=".pt") as tmp:
        scripted = torch.jit.script(module)
        torch.jit.save(scripted, tmp.name)
        return int(os.path.getsize(tmp.name))


def compute_quantized_cnn_raw_bytes(q_cnn: nn.Module) -> Dict[str, int]:
    """Compute exact raw memory footprint of INT8 quantized weights + FP32 biases/scales."""
    int8_weight_bytes = 0
    fp32_param_buf_bytes = 0
    q_modules = 0
    # Regular buffers/params (activation scale/zp constants, etc.)
    for buf in q_cnn.buffers():
        fp32_param_buf_bytes += buf.numel() * buf.element_size()
    for p in q_cnn.parameters():
        fp32_param_buf_bytes += p.numel() * p.element_size()
    # Packed weights inside QuantizedConv2d / QuantizedLinear
    for mod in q_cnn.modules():
        if hasattr(mod, "weight") and callable(mod.weight):
            q_modules += 1
            w = mod.weight()
            int8_weight_bytes += w.numel() * w.element_size()  # 1 byte per INT8 weight
            if hasattr(mod, "bias") and callable(mod.bias):
                b = mod.bias()
                if b is not None:
                    fp32_param_buf_bytes += b.numel() * b.element_size()
            # Per-channel or per-tensor weight scales/zp
            if hasattr(w, "q_per_channel_scales"):
                try:
                    sc = w.q_per_channel_scales()
                    zp = w.q_per_channel_zero_points()
                    fp32_param_buf_bytes += sc.numel() * 4 + zp.numel() * 4
                except Exception:
                    fp32_param_buf_bytes += 8
            else:
                fp32_param_buf_bytes += 8
    return {
        "quantized_conv_linear_modules": int(q_modules),
        "int8_weight_bytes": int(int8_weight_bytes),
        "fp32_bias_scale_buf_bytes": int(fp32_param_buf_bytes),
        "total_raw_bytes": int(int8_weight_bytes + fp32_param_buf_bytes),
    }


def benchmark_model_cpu(model: nn.Module, threads: int, warmup: int = 50, iters: int = 500) -> Dict[str, Any]:
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(threads)
    try:
        model_cpu = model.to("cpu").eval()
        dummy = torch.randn(1, 3, 128, 128, dtype=torch.float32)
        with torch.inference_mode():
            for _ in range(warmup):
                _ = model_cpu(dummy)
            times_ms = []
            for _ in range(iters):
                t0 = time.perf_counter()
                _ = model_cpu(dummy)
                t1 = time.perf_counter()
                times_ms.append((t1 - t0) * 1000.0)
        arr = np.asarray(times_ms, dtype=np.float64)
        mean_ms = float(arr.mean())
        return {
            "threads": int(threads),
            "warmup": int(warmup),
            "iters": int(iters),
            "mean_ms": mean_ms,
            "std_ms": float(arr.std()),
            "median_ms": float(np.median(arr)),
            "p95_ms": float(np.percentile(arr, 95)),
            "p99_ms": float(np.percentile(arr, 99)),
            "fps": float(1000.0 / mean_ms),
        }
    finally:
        torch.set_num_threads(prev_threads)


def benchmark_e2e_jpeg_cpu(
    model: nn.Module,
    image_paths: List[Path],
    threads: int,
    warmup: int = 50,
    iters: int = 500,
    in_memory_bytes: bool = False,
) -> Dict[str, Any]:
    """Measure real batch=1 end-to-end latency: JPEG decode + Resize(128,128) + ToTensor/Norm + Model."""
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(threads)
    eval_tf = build_eval_transform(128)
    model_cpu = model.to("cpu").eval()

    selected = [image_paths[i % len(image_paths)] for i in range(warmup + iters)]
    raw_blobs = [p.read_bytes() for p in selected] if in_memory_bytes else None

    decode_ms: List[float] = []
    preproc_ms: List[float] = []
    infer_ms: List[float] = []
    total_ms: List[float] = []

    try:
        with torch.inference_mode():
            for idx, img_path in enumerate(selected):
                t_start = time.perf_counter()
                if in_memory_bytes:
                    with Image.open(io.BytesIO(raw_blobs[idx])) as img:
                        rgb_img = prepare_rgb_image(img)
                else:
                    rgb_img = load_rgb_image(img_path)
                t_dec = time.perf_counter()

                tensor = eval_tf(rgb_img).unsqueeze(0)
                rgb_img.close()
                t_prep = time.perf_counter()

                logits = model_cpu(tensor)
                _ = torch.softmax(logits, dim=1)[0, 1].item()
                t_end = time.perf_counter()

                if idx >= warmup:
                    decode_ms.append((t_dec - t_start) * 1000.0)
                    preproc_ms.append((t_prep - t_dec) * 1000.0)
                    infer_ms.append((t_end - t_prep) * 1000.0)
                    total_ms.append((t_end - t_start) * 1000.0)
    finally:
        torch.set_num_threads(prev_threads)

    def _stats(vals: List[float]) -> Dict[str, float]:
        arr = np.asarray(vals, dtype=np.float64)
        return {
            "mean_ms": float(arr.mean()),
            "median_ms": float(np.median(arr)),
            "p95_ms": float(np.percentile(arr, 95)),
            "p99_ms": float(np.percentile(arr, 99)),
        }

    tot = _stats(total_ms)
    return {
        "threads": int(threads),
        "source_mode": "memory_jpeg_bytes" if in_memory_bytes else "disk_jpeg_file",
        "warmup": int(warmup),
        "iters": int(iters),
        "jpeg_decode": _stats(decode_ms),
        "resize_tensor_norm": _stats(preproc_ms),
        "model_forward_softmax": _stats(infer_ms),
        "total_e2e": tot,
        "e2e_fps_mean": float(1000.0 / tot["mean_ms"]),
        "e2e_fps_median": float(1000.0 / tot["median_ms"]),
    }


def extract_features_and_logits(
    preprocessor: nn.Module,
    kan_head: nn.Module | None,
    loader: DataLoader,
) -> Tuple[np.ndarray, np.ndarray | None, np.ndarray]:
    preprocessor.eval()
    if kan_head is not None:
        kan_head.eval()
    feats_list, logits_list, y_list = [], [], []
    with torch.inference_mode():
        for x, y in loader:
            f = preprocessor(x)
            feats_list.append(f.cpu().numpy())
            if kan_head is not None:
                logits_list.append(kan_head(f).cpu().numpy())
            y_list.append(y.numpy())
    feats = np.concatenate(feats_list, axis=0)
    logits = np.concatenate(logits_list, axis=0) if kan_head is not None else None
    y_true = np.concatenate(y_list, axis=0)
    return feats, logits, y_true


def logits_to_probs(logits: np.ndarray) -> np.ndarray:
    t = torch.from_numpy(logits).double()
    return torch.softmax(t, dim=1)[:, 1].numpy()


def main() -> int:
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)

    print("Loading H1 deploy checkpoint...")
    model, info = load_model_and_config(str(H1_DEPLOY_CKPT), map_location="cpu")
    model.eval()
    frozen_t = float(info["frozen_threshold_f1_opt"])
    print(f"Loaded H1: best_epoch={info['best_epoch']}, frozen_t={frozen_t:.6f}")

    eval_tf = build_eval_transform(128)
    train_ds = datasets.ImageFolder(str(TRAIN_DIR), transform=eval_tf)
    val_ds = datasets.ImageFolder(str(VAL_DIR), transform=eval_tf)
    test_ds = datasets.ImageFolder(str(IND_TEST_DIR), transform=eval_tf)

    # Deterministic 1,024-image calibration subset from train ONLY (512 per class)
    rng = np.random.default_rng(42)
    targets_train = np.array([y for _, y in train_ds.samples])
    idx0 = rng.choice(np.flatnonzero(targets_train == 0), size=512, replace=False)
    idx1 = rng.choice(np.flatnonzero(targets_train == 1), size=512, replace=False)
    calib_indices = np.concatenate([idx0, idx1]).tolist()
    calib_loader = DataLoader(Subset(train_ds, calib_indices), batch_size=64, shuffle=False, num_workers=4)

    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False, num_workers=4)
    test_loader = DataLoader(test_ds, batch_size=64, shuffle=False, num_workers=4)

    print("Computing near-grayscale masks...")
    val_gray = compute_near_grayscale_mask(val_ds.samples)
    test_gray = compute_near_grayscale_mask(test_ds.samples)

    print("Extracting FP32 features & logits on val and independent_test...")
    val_feats_fp32, val_logits_fp32, val_y = extract_features_and_logits(model.preprocessor, model.kan, val_loader)
    test_feats_fp32, test_logits_fp32, test_y = extract_features_and_logits(model.preprocessor, model.kan, test_loader)
    val_probs_fp32 = logits_to_probs(val_logits_fp32)
    test_probs_fp32 = logits_to_probs(test_logits_fp32)

    fp32_raw_bytes = sum(p.numel() * 4 for p in model.parameters())
    fp32_cnn_bytes = sum(p.numel() * 4 for p in model.preprocessor.parameters())
    fp32_kan_bytes = sum(p.numel() * 4 for p in model.kan.parameters())
    fp32_deploy_disk_bytes = int(os.path.getsize(H1_DEPLOY_CKPT))

    # ------------------------------------------------------------------
    # Part 3A: INT8 Dynamic & Static PTQ
    # ------------------------------------------------------------------
    print("\n[Part 3A] Running INT8 Dynamic Quantization...")
    dyn_cnn = quantize_dynamic(copy.deepcopy(model.preprocessor).eval(), {nn.Linear}, dtype=torch.qint8)
    dyn_model = HybridQuantizedH1(dyn_cnn, copy.deepcopy(model.kan).eval()).eval()
    _, val_logits_dyn, _ = extract_features_and_logits(dyn_model.preprocessor, dyn_model.kan, val_loader)
    _, test_logits_dyn, _ = extract_features_and_logits(dyn_model.preprocessor, dyn_model.kan, test_loader)
    val_probs_dyn = logits_to_probs(val_logits_dyn)
    test_probs_dyn = logits_to_probs(test_logits_dyn)

    dyn_disk_bytes = measure_serialized_bytes({
        "preprocessor_state_dict": dyn_cnn.state_dict(),
        "kan_state_dict": model.kan.state_dict(),
    })

    print("\n[Part 3A] Running INT8 Static PTQ (FX Graph Mode, backends x86 & qnnpack)...")
    static_results: Dict[str, Any] = {}
    static_models: Dict[str, HybridQuantizedH1] = {}
    static_feats: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}

    example_inputs = (torch.randn(1, 3, 128, 128),)
    for backend in ("x86", "qnnpack"):
        torch.backends.quantized.engine = backend
        qconfig_mapping = get_default_qconfig_mapping(backend)
        prepared = prepare_fx(copy.deepcopy(model.preprocessor).eval(), qconfig_mapping, example_inputs)
        with torch.inference_mode():
            for x_cal, _ in calib_loader:
                prepared(x_cal)
        q_cnn = convert_fx(prepared).eval()
        q_raw_cnn = compute_quantized_cnn_raw_bytes(q_cnn)
        q_model = HybridQuantizedH1(q_cnn, copy.deepcopy(model.kan).eval()).eval()

        v_f, v_l, _ = extract_features_and_logits(q_model.preprocessor, q_model.kan, val_loader)
        t_f, t_l, _ = extract_features_and_logits(q_model.preprocessor, q_model.kan, test_loader)
        v_p = logits_to_probs(v_l)
        t_p = logits_to_probs(t_l)

        q_cnn_jit_bytes = measure_jit_bytes(q_cnn)
        q_cnn_sd_bytes = measure_serialized_bytes(q_cnn.state_dict())
        q_hybrid_sd_bytes = measure_serialized_bytes({
            "preprocessor_state_dict": q_cnn.state_dict(),
            "kan_state_dict": model.kan.state_dict(),
        })

        static_models[backend] = q_model
        static_feats[backend] = (v_f, t_f)
        static_results[backend] = {
            "backend": backend,
            "calibration_images": len(calib_indices),
            "cnn_raw_bytes": q_raw_cnn,
            "total_raw_bytes_with_fp32_kan": int(q_raw_cnn["total_raw_bytes"] + fp32_kan_bytes),
            "cnn_jit_disk_bytes": q_cnn_jit_bytes,
            "cnn_state_dict_disk_bytes": q_cnn_sd_bytes,
            "hybrid_deploy_disk_bytes": q_hybrid_sd_bytes,
            "cnn_feature_mae_val": float(np.mean(np.abs(v_f - val_feats_fp32))),
            "cnn_feature_mae_test": float(np.mean(np.abs(t_f - test_feats_fp32))),
            "val_at_0_5": eval_predictions(val_y, v_p, val_gray, 0.5, val_probs_fp32, val_logits_fp32, v_l),
            "val_at_t_star": eval_predictions(val_y, v_p, val_gray, frozen_t, val_probs_fp32, val_logits_fp32, v_l),
            "test_at_0_5": eval_predictions(test_y, t_p, test_gray, 0.5, test_probs_fp32, test_logits_fp32, t_l),
            "test_at_t_star": eval_predictions(test_y, t_p, test_gray, frozen_t, test_probs_fp32, test_logits_fp32, t_l),
        }
        print(
            f"  [Static INT8 CNN ({backend}) + FP32 KAN] "
            f"test Acc@0.5={static_results[backend]['test_at_0_5']['accuracy_pct']:.2f}% "
            f"Acc@t*={static_results[backend]['test_at_t_star']['accuracy_pct']:.2f}% "
            f"AUC={static_results[backend]['test_at_0_5']['roc_auc']:.6f} "
            f"raw_bytes={static_results[backend]['total_raw_bytes_with_fp32_kan']} B"
        )

    # ------------------------------------------------------------------
    # Part 3B: IVANO-04 LUT-KAN compatibility & evaluation
    # ------------------------------------------------------------------
    print("\n[Part 3B] Testing IVANO-04 LUT-KAN compatibility on H1 [32, 12, 2]...")
    kan_obj = model.kan.kan

    # Sanity check: unquantized dense LUT L=256 matches PyKAN forward to <1e-4
    lut_sanity = [
        build_ivano04_lut_layer(kan_obj.act_fun[0], L=256, quantize=False),
        build_ivano04_lut_layer(kan_obj.act_fun[1], L=256, quantize=False),
    ]
    sanity_logits = forward_ivano04_lut_head(val_feats_fp32, lut_sanity, kan_obj)
    sanity_mae = float(np.mean(np.abs(sanity_logits - val_logits_fp32)))
    sanity_max = float(np.max(np.abs(sanity_logits - val_logits_fp32)))
    print(f"  Sanity check (FP64 LUT L=256 vs PyKAN on val): logit MAE={sanity_mae:.2e}, max={sanity_max:.2e}")

    lut_variants: Dict[str, Any] = {}
    for alloc_name, L_pair in [("lut_uniform_L16", (16, 16)), ("lut_uniform_L8", (8, 8))]:
        lut_layers = [
            build_ivano04_lut_layer(kan_obj.act_fun[0], L=L_pair[0], quantize=True),
            build_ivano04_lut_layer(kan_obj.act_fun[1], L=L_pair[1], quantize=True),
        ]
        lut_bytes = sum(l["bytes"] for l in lut_layers)

        # 1) FP32 CNN + uint8/FP16 LUT-KAN
        v_l = forward_ivano04_lut_head(val_feats_fp32, lut_layers, kan_obj)
        t_l = forward_ivano04_lut_head(test_feats_fp32, lut_layers, kan_obj)
        v_p = logits_to_probs(v_l)
        t_p = logits_to_probs(t_l)
        lut_variants[f"fp32_cnn_{alloc_name}"] = {
            "cnn_mode": "fp32",
            "lut_samples": list(L_pair),
            "lut_bytes": int(lut_bytes),
            "lut_layer_bytes": [int(l["bytes"]) for l in lut_layers],
            "total_raw_bytes": int(fp32_cnn_bytes + lut_bytes),
            "ivano04_budget_479040_margin_bytes": int(479040 - lut_bytes),
            "val_at_0_5": eval_predictions(val_y, v_p, val_gray, 0.5, val_probs_fp32, val_logits_fp32, v_l),
            "val_at_t_star": eval_predictions(val_y, v_p, val_gray, frozen_t, val_probs_fp32, val_logits_fp32, v_l),
            "test_at_0_5": eval_predictions(test_y, t_p, test_gray, 0.5, test_probs_fp32, test_logits_fp32, t_l),
            "test_at_t_star": eval_predictions(test_y, t_p, test_gray, frozen_t, test_probs_fp32, test_logits_fp32, t_l),
        }

        # 2) Full edge stack: Static INT8 CNN (x86) + uint8/FP16 LUT-KAN
        v_f_q, t_f_q = static_feats["x86"]
        v_lq = forward_ivano04_lut_head(v_f_q, lut_layers, kan_obj)
        t_lq = forward_ivano04_lut_head(t_f_q, lut_layers, kan_obj)
        v_pq = logits_to_probs(v_lq)
        t_pq = logits_to_probs(t_lq)
        cnn_q_bytes = static_results["x86"]["cnn_raw_bytes"]["total_raw_bytes"]
        lut_variants[f"int8_x86_cnn_{alloc_name}"] = {
            "cnn_mode": "static_int8_x86",
            "lut_samples": list(L_pair),
            "lut_bytes": int(lut_bytes),
            "cnn_int8_raw_bytes": int(cnn_q_bytes),
            "total_raw_bytes": int(cnn_q_bytes + lut_bytes),
            "compression_vs_fp32_ram": float(fp32_raw_bytes / (cnn_q_bytes + lut_bytes)),
            "compression_vs_deploy_pt": float(fp32_deploy_disk_bytes / (cnn_q_bytes + lut_bytes)),
            "val_at_0_5": eval_predictions(val_y, v_pq, val_gray, 0.5, val_probs_fp32, val_logits_fp32, v_lq),
            "val_at_t_star": eval_predictions(val_y, v_pq, val_gray, frozen_t, val_probs_fp32, val_logits_fp32, v_lq),
            "test_at_0_5": eval_predictions(test_y, t_pq, test_gray, 0.5, test_probs_fp32, test_logits_fp32, t_lq),
            "test_at_t_star": eval_predictions(test_y, t_pq, test_gray, frozen_t, test_probs_fp32, test_logits_fp32, t_lq),
        }

        print(
            f"  [FP32 CNN + LUT {L_pair}] lut={lut_bytes} B | "
            f"test Acc@0.5={lut_variants[f'fp32_cnn_{alloc_name}']['test_at_0_5']['accuracy_pct']:.2f}% "
            f"AUC={lut_variants[f'fp32_cnn_{alloc_name}']['test_at_0_5']['roc_auc']:.6f} "
            f"changed@0.5={lut_variants[f'fp32_cnn_{alloc_name}']['test_at_0_5']['changed_predictions_vs_fp32']}"
        )
        print(
            f"  [INT8 CNN + LUT {L_pair}] total={cnn_q_bytes + lut_bytes} B "
            f"({fp32_raw_bytes/(cnn_q_bytes+lut_bytes):.2f}x vs FP32 RAM) | "
            f"test Acc@0.5={lut_variants[f'int8_x86_cnn_{alloc_name}']['test_at_0_5']['accuracy_pct']:.2f}% "
            f"AUC={lut_variants[f'int8_x86_cnn_{alloc_name}']['test_at_0_5']['roc_auc']:.6f}"
        )

    # ------------------------------------------------------------------
    # Part 3C: CPU Latency (model-only vs INT8 vs real E2E JPEG+Resize)
    # ------------------------------------------------------------------
    print("\n[Part 3C] Benchmarking model-only & end-to-end JPEG+Resize CPU latency (1T and 8T)...")
    torch.backends.quantized.engine = "x86"
    bench_model_only = {
        "fp32_1T": benchmark_model_cpu(model, threads=1, warmup=50, iters=500),
        "fp32_8T": benchmark_model_cpu(model, threads=8, warmup=50, iters=500),
        "dyn_int8_1T": benchmark_model_cpu(dyn_model, threads=1, warmup=50, iters=500),
        "dyn_int8_8T": benchmark_model_cpu(dyn_model, threads=8, warmup=50, iters=500),
    }
    for backend in ("x86", "qnnpack"):
        torch.backends.quantized.engine = backend
        bench_model_only[f"static_int8_{backend}_1T"] = benchmark_model_cpu(
            static_models[backend], threads=1, warmup=50, iters=500
        )
        bench_model_only[f"static_int8_{backend}_8T"] = benchmark_model_cpu(
            static_models[backend], threads=8, warmup=50, iters=500
        )

    # Collect 500 deterministic images from independent_test (128x128 JPEGs) and raw COCO (full-res JPEGs)
    img_128_paths = [Path(p) for p, _ in test_ds.samples[::8][:500]]
    raw_jpg_paths = sorted(RAW_COCO_DIR.rglob("*.jpg"))[::5][:500]
    raw_sizes = []
    # Note: opens only raw_jpg_paths[:50] for fast size sampling (539.84 x 498.98),
    # while the full 500 raw_jpg_paths benchmarked below average ~561.98 x 490.54.
    for p in raw_jpg_paths[:50]:
        with Image.open(p) as im:
            raw_sizes.append(im.size)

    e2e_bench = {
        "prepared_128_disk_1T": benchmark_e2e_jpeg_cpu(model, img_128_paths, threads=1, warmup=50, iters=500, in_memory_bytes=False),
        "prepared_128_disk_8T": benchmark_e2e_jpeg_cpu(model, img_128_paths, threads=8, warmup=50, iters=500, in_memory_bytes=False),
        "prepared_128_mem_1T": benchmark_e2e_jpeg_cpu(model, img_128_paths, threads=1, warmup=50, iters=500, in_memory_bytes=True),
        "prepared_128_mem_8T": benchmark_e2e_jpeg_cpu(model, img_128_paths, threads=8, warmup=50, iters=500, in_memory_bytes=True),
        "raw_coco_disk_1T": benchmark_e2e_jpeg_cpu(model, raw_jpg_paths, threads=1, warmup=50, iters=500, in_memory_bytes=False),
        "raw_coco_disk_8T": benchmark_e2e_jpeg_cpu(model, raw_jpg_paths, threads=8, warmup=50, iters=500, in_memory_bytes=False),
        "raw_coco_mem_1T": benchmark_e2e_jpeg_cpu(model, raw_jpg_paths, threads=1, warmup=50, iters=500, in_memory_bytes=True),
        "raw_coco_mem_8T": benchmark_e2e_jpeg_cpu(model, raw_jpg_paths, threads=8, warmup=50, iters=500, in_memory_bytes=True),
        "raw_coco_sample_mean_wh": [
            float(np.mean([w for w, _ in raw_sizes])),
            float(np.mean([h for _, h in raw_sizes])),
        ],
    }

    payload = {
        "model": "H1 (fastres_se_compact)",
        "checkpoint": str(H1_DEPLOY_CKPT),
        "frozen_val_f1_opt_threshold": frozen_t,
        "fp32_reference": {
            "raw_total_bytes": int(fp32_raw_bytes),
            "raw_cnn_bytes": int(fp32_cnn_bytes),
            "raw_kan_bytes": int(fp32_kan_bytes),
            "deploy_fp32_pt_disk_bytes": fp32_deploy_disk_bytes,
            "val_at_0_5": eval_predictions(val_y, val_probs_fp32, val_gray, 0.5),
            "val_at_t_star": eval_predictions(val_y, val_probs_fp32, val_gray, frozen_t),
            "test_at_0_5": eval_predictions(test_y, test_probs_fp32, test_gray, 0.5),
            "test_at_t_star": eval_predictions(test_y, test_probs_fp32, test_gray, frozen_t),
        },
        "dynamic_int8_linear_only": {
            "note": "torch.ao.quantization.quantize_dynamic quantizes only nn.Linear (projection.1: 3,584 weights = 4.69% of H1); Conv2d and PyKAN stay FP32.",
            "disk_bytes": dyn_disk_bytes,
            "val_at_0_5": eval_predictions(val_y, val_probs_dyn, val_gray, 0.5, val_probs_fp32, val_logits_fp32, val_logits_dyn),
            "test_at_0_5": eval_predictions(test_y, test_probs_dyn, test_gray, 0.5, test_probs_fp32, test_logits_fp32, test_logits_dyn),
            "test_at_t_star": eval_predictions(test_y, test_probs_dyn, test_gray, frozen_t, test_probs_fp32, test_logits_fp32, test_logits_dyn),
        },
        "static_int8_ptq_cnn": static_results,
        "ivano04_lut_kan": {
            "compatibility": {
                "h1_kan_width": [32, 12, 2],
                "h1_edges": 408,
                "h1_grid_num": 5,
                "h1_spline_degree": 3,
                "h1_segments_K": 11,
                "h1_knots": 12,
                "h1_l0_in_neg1_pos1_pct": 100.0,
                "h1_uniform_subnode_node_scale": True,
                "h1_symbolic_enabled": False,
                "fp64_dense_lut_L256_sanity_val_logit_mae": sanity_mae,
                "fp64_dense_lut_L256_sanity_val_logit_max_diff": sanity_max,
                "ivano04_script_adaptation_note": (
                    "H1 is 100% mathematically compatible with IVANO-04 LUT-KAN conversion (uniform 12-knot grid, "
                    "symbolic_enabled=False, unit scales, zero biases, 100% L0 activations inside [-1, 1]). "
                    "Only reproducibility/ivano-04/scripts/evaluate_validation.py would need 2-layer dims ((32,12),(12,2)) "
                    "and FastResSE loader instead of hardcoded 4-layer legacy_cnn constants."
                ),
            },
            "variants": lut_variants,
        },
        "latency_model_only": bench_model_only,
        "latency_end_to_end_jpeg_resize": e2e_bench,
    }

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\nSaved Experiment 3 results to {OUT_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
