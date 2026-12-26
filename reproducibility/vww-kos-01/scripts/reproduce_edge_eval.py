"""Standalone reproduction of H1 INT8 PTQ, IVANO-04 LUT-KAN, and CPU model-only vs E2E JPEG benchmarks."""

from __future__ import annotations

import argparse
import copy
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.ao.quantization import get_default_qconfig_mapping, quantize_dynamic
from torch.ao.quantization.quantize_fx import convert_fx, prepare_fx
from kan.spline import coef2curve
from PIL import Image, ImageOps
from sklearn.metrics import confusion_matrix
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

SCRIPT_DIR = Path(__file__).resolve().parent
REPRO_ROOT = SCRIPT_DIR.parent
REPO_ROOT = REPRO_ROOT.parent.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from model_zoo import load_run_model  # noqa: E402


def build_eval_transform(img_size: int = 128) -> transforms.Compose:
    """Standard ImageNet-normalized evaluation transform."""
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


def prepare_rgb_image(img: Image.Image) -> Image.Image:
    """Apply EXIF orientation and convert to 8-bit RGB."""
    transposed = ImageOps.exif_transpose(img)
    try:
        return transposed.convert("RGB")
    finally:
        if transposed is not img:
            transposed.close()


class HybridQuantizedH1(nn.Module):
    """Quantized CNN preprocessor coupled with FP32 KAN head."""

    def __init__(self, q_preprocessor: nn.Module, kan_head: nn.Module) -> None:
        super().__init__()
        self.preprocessor = q_preprocessor
        self.kan = kan_head

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.kan(self.preprocessor(x))


def build_ivano04_lut_layer(kan_layer: nn.Module, L: int, quantize: bool = True) -> Dict[str, Any]:
    """Build exact IVANO-03/IVANO-04 uint8/FP16 LUT representation for one KANLayer."""
    in_dim = int(kan_layer.in_dim)
    out_dim = int(kan_layer.out_dim)
    knots = kan_layer.grid[0].detach().cpu().to(torch.float32).numpy()
    K = len(knots) - 1
    E = in_dim * out_dim

    q_table = np.zeros((in_dim, out_dim, K, L), dtype=np.uint8)
    f_table = np.zeros((in_dim, out_dim, K, L), dtype=np.float64)
    y_min_arr = np.zeros((in_dim, out_dim, K), dtype=np.float16)
    scale_arr = np.zeros((in_dim, out_dim, K), dtype=np.float16)

    with torch.no_grad():
        for s in range(K):
            x_seg = torch.linspace(float(knots[s]), float(knots[s + 1]), L, dtype=torch.float32)
            x_eval = x_seg[:, None].expand(L, in_dim)
            y_spline = coef2curve(
                x_eval=x_eval,
                grid=kan_layer.grid.detach().cpu(),
                coef=kan_layer.coef.detach().cpu(),
                k=kan_layer.k,
            ).numpy()
            y_io = np.transpose(y_spline, (1, 2, 0))
            f_table[:, :, s, :] = y_io

            ymin_fp16 = y_io.min(axis=-1).astype(np.float16)
            span = y_io.max(axis=-1) - ymin_fp16.astype(np.float32)
            sc = np.where(span > 0.0, span / 255.0, 0.0).astype(np.float16)
            sc_f32 = sc.astype(np.float32)
            q = np.where(
                sc_f32[..., None] > 0.0,
                np.round(np.clip((y_io - ymin_fp16.astype(np.float32)[..., None]) / sc_f32[..., None], 0.0, 255.0)),
                0.0,
            ).astype(np.uint8)
            q_table[:, :, s, :] = q
            y_min_arr[:, :, s] = ymin_fp16
            scale_arr[:, :, s] = sc

    total_bytes = E * (K * (L * 1 + 2 * 2) + 3 * 4) + (K + 1) * 4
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
    }


def forward_ivano04_lut_layer(x: np.ndarray, lut: Dict[str, Any]) -> np.ndarray:
    x32 = x.astype(np.float32, copy=False)
    in_dim = x32.shape[1]
    knots, K, L = lut["knots"], lut["K"], lut["L"]

    x64 = x32.astype(np.float64)
    silu_x = (x64 / (1.0 + np.exp(-np.clip(x64, -60.0, 60.0)))).astype(np.float32)

    in_bounds = (x32 >= knots[0]) & (x32 <= knots[-1])
    seg_idx = np.clip(np.searchsorted(knots, x32, side="right") - 1, 0, K - 1)
    u = np.clip(((x32 - knots[seg_idx]) / (knots[seg_idx + 1] - knots[seg_idx])) * float(L - 1), 0.0, float(L - 1))
    idx0 = np.floor(u).astype(np.int64)
    idx1 = np.minimum(idx0 + 1, L - 1)
    alpha = (u - idx0.astype(np.float32))[:, :, None]

    i_idx = np.arange(in_dim)[None, :]
    if lut["quantize"]:
        q0 = lut["q_table"][i_idx, :, seg_idx, idx0].astype(np.float32)
        q1 = lut["q_table"][i_idx, :, seg_idx, idx1].astype(np.float32)
        ym = lut["y_min"][i_idx, :, seg_idx].astype(np.float32)
        sc = lut["scale"][i_idx, :, seg_idx].astype(np.float32)
        spline_val = (1.0 - alpha) * (ym + sc * q0) + alpha * (ym + sc * q1)
    else:
        y0 = lut["f_table"][i_idx, :, seg_idx, idx0]
        y1 = lut["f_table"][i_idx, :, seg_idx, idx1]
        spline_val = ((1.0 - alpha.astype(np.float64)) * y0 + alpha.astype(np.float64) * y1).astype(np.float32)

    spline_val = np.where(in_bounds[:, :, None], spline_val, 0.0)
    contrib = (lut["scale_base"][None, :, :] * silu_x[:, :, None] + lut["scale_sp"][None, :, :] * spline_val) * lut["mask"][None, :, :]
    return contrib.sum(axis=1)


def forward_ivano04_lut_head(feats: np.ndarray, lut_layers: List[Dict[str, Any]], kan: nn.Module) -> np.ndarray:
    x = feats[:, kan.input_id.detach().cpu().numpy().astype(np.int64)]
    for l_idx, lut in enumerate(lut_layers):
        x = forward_ivano04_lut_layer(x, lut)
        sn_s = kan.subnode_scale[l_idx].detach().cpu().numpy().astype(np.float32)
        sn_b = kan.subnode_bias[l_idx].detach().cpu().numpy().astype(np.float32)
        n_s = kan.node_scale[l_idx].detach().cpu().numpy().astype(np.float32)
        n_b = kan.node_bias[l_idx].detach().cpu().numpy().astype(np.float32)
        x = n_s[None, :] * (sn_s[None, :] * x + sn_b[None, :]) + n_b[None, :]
    return x


def extract_features_and_logits(preprocessor: nn.Module, kan_head: nn.Module, loader: DataLoader) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    preprocessor.eval()
    kan_head.eval()
    feats_list, logits_list, y_list = [], [], []
    with torch.inference_mode():
        for x, y in loader:
            f = preprocessor(x)
            feats_list.append(f.cpu().numpy())
            logits_list.append(kan_head(f).cpu().numpy())
            y_list.append(y.numpy())
    return np.concatenate(feats_list, axis=0), np.concatenate(logits_list, axis=0), np.concatenate(y_list, axis=0)


def logits_to_probs(logits: np.ndarray) -> np.ndarray:
    return torch.softmax(torch.from_numpy(logits).double(), dim=1)[:, 1].numpy()


def benchmark_model_cpu(model: nn.Module, threads: int, warmup: int = 50, iters: int = 500) -> Dict[str, float]:
    prev = torch.get_num_threads()
    torch.set_num_threads(threads)
    try:
        m = model.to("cpu").eval()
        dummy = torch.randn(1, 3, 128, 128, dtype=torch.float32)
        with torch.inference_mode():
            for _ in range(warmup):
                _ = m(dummy)
            times = []
            for _ in range(iters):
                t0 = time.perf_counter()
                _ = m(dummy)
                times.append((time.perf_counter() - t0) * 1000.0)
        arr = np.asarray(times, dtype=np.float64)
        return {"mean_ms": float(arr.mean()), "median_ms": float(np.median(arr)), "p95_ms": float(np.percentile(arr, 95))}
    finally:
        torch.set_num_threads(prev)


def benchmark_e2e_jpeg_cpu(
    model: nn.Module,
    image_paths: List[Path],
    threads: int,
    warmup: int = 50,
    iters: int = 500,
    in_memory_bytes: bool = True,
) -> Dict[str, Dict[str, float]]:
    import io

    prev = torch.get_num_threads()
    torch.set_num_threads(threads)
    eval_tf = build_eval_transform(128)
    m = model.to("cpu").eval()
    selected = [image_paths[i % len(image_paths)] for i in range(warmup + iters)]
    blobs = [p.read_bytes() for p in selected] if in_memory_bytes else []
    dec_ms, prep_ms, fwd_ms, tot_ms = [], [], [], []
    try:
        with torch.inference_mode():
            for idx, img_path in enumerate(selected):
                t0 = time.perf_counter()
                if in_memory_bytes:
                    with Image.open(io.BytesIO(blobs[idx])) as img:
                        rgb = prepare_rgb_image(img)
                else:
                    with Image.open(img_path) as img:
                        rgb = prepare_rgb_image(img)
                t1 = time.perf_counter()
                ten = eval_tf(rgb).unsqueeze(0)
                rgb.close()
                t2 = time.perf_counter()
                _ = torch.softmax(m(ten), dim=1)[0, 1].item()
                t3 = time.perf_counter()
                if idx >= warmup:
                    dec_ms.append((t1 - t0) * 1000.0)
                    prep_ms.append((t2 - t1) * 1000.0)
                    fwd_ms.append((t3 - t2) * 1000.0)
                    tot_ms.append((t3 - t0) * 1000.0)
    finally:
        torch.set_num_threads(prev)

    def _s(v: List[float]) -> Dict[str, float]:
        a = np.asarray(v, dtype=np.float64)
        return {"mean_ms": float(a.mean()), "median_ms": float(np.median(a))}

    return {"jpeg_decode": _s(dec_ms), "resize_tensor_norm": _s(prep_ms), "model_forward_softmax": _s(fwd_ms), "total_e2e": _s(tot_ms)}


def verify_saved_edge_predictions(repro_root: Path) -> Dict[str, np.ndarray]:
    """Verify edge_h1_predictions.csv matches exp3_h1_edge_deploy.json 1-to-1 and return saved columns."""
    exp3 = json.loads((repro_root / "results" / "followup" / "exp3_h1_edge_deploy.json").read_text(encoding="utf-8"))
    t_star = float(exp3["frozen_val_f1_opt_threshold"])

    with open(repro_root / "predictions" / "edge_h1_predictions.csv", "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        cols = [c for c in (reader.fieldnames or []) if c.startswith("p_")]
        y_list = []
        probs: Dict[str, List[float]] = {c: [] for c in cols}
        for row in reader:
            y_list.append(int(row["y_true"]))
            for c in cols:
                probs[c].append(float(row[c]))
    y_true = np.asarray(y_list, dtype=np.int64)
    probs_arr = {c: np.asarray(v, dtype=np.float64) for c, v in probs.items()}

    expected_map = {
        "p_H1_cpu_fp32": exp3["fp32_reference"],
        "p_H1_dyn_int8": exp3["dynamic_int8_linear_only"],
        "p_H1_static_int8_qnnpack": exp3["static_int8_ptq_cnn"]["qnnpack"],
        "p_H1_static_int8_x86": exp3["static_int8_ptq_cnn"]["x86"],
        "p_H1_fp32_lut16": exp3["ivano04_lut_kan"]["variants"]["fp32_cnn_lut_uniform_L16"],
        "p_H1_fp32_lut8": exp3["ivano04_lut_kan"]["variants"]["fp32_cnn_lut_uniform_L8"],
        "p_H1_int8_x86_lut16": exp3["ivano04_lut_kan"]["variants"]["int8_x86_cnn_lut_uniform_L16"],
        "p_H1_int8_x86_lut8": exp3["ivano04_lut_kan"]["variants"]["int8_x86_cnn_lut_uniform_L8"],
    }
    for col, ref_blk in expected_map.items():
        arr = probs_arr[col]
        for reg, thr in (("test_at_0_5", 0.5), ("test_at_t_star", t_star)):
            cm = confusion_matrix(y_true, (arr >= thr).astype(np.int64), labels=[0, 1]).tolist()
            assert cm == ref_blk[reg]["confusion_matrix"], f"{col} {reg} CM mismatch: {cm} vs {ref_blk[reg]['confusion_matrix']}"
    print("[PASS] edge_h1_predictions.csv matches all 16 confusion matrices in exp3_h1_edge_deploy.json.")
    return probs_arr


def _assert_live_variant_parity(
    name: str,
    p_live: np.ndarray,
    p_saved: np.ndarray,
    y_true: np.ndarray,
    t_star: float,
    ref_blk: Dict[str, Any],
    prob_tol: float = 1e-12,
) -> int:
    """Assert live probabilities and both @0.5 and @t* confusion matrices match saved results."""
    max_diff = float(np.max(np.abs(p_live - p_saved)))
    assert max_diff <= prob_tol, f"{name} prob diff {max_diff:.3e} > {prob_tol:.3e}"
    checked = 0
    for reg, thr in (("test_at_0_5", 0.5), ("test_at_t_star", t_star)):
        cm = confusion_matrix(y_true, (p_live >= thr).astype(np.int64), labels=[0, 1]).tolist()
        assert cm == ref_blk[reg]["confusion_matrix"], f"{name} {reg} CM mismatch: {cm} vs {ref_blk[reg]['confusion_matrix']}"
        checked += 1
    return checked


def run_live_edge_eval(
    weights_dir: Path,
    train_dir: Path,
    test_dir: Path,
    raw_coco_dir: Path | None,
    run_benchmarks: bool,
    saved_probs: Dict[str, np.ndarray],
) -> None:
    """Re-run all 8 H1 FP32 / Dynamic INT8 / Static INT8 PTQ / IVANO-04 LUT-KAN variants live."""
    exp3 = json.loads((REPRO_ROOT / "results" / "followup" / "exp3_h1_edge_deploy.json").read_text(encoding="utf-8"))
    model, info = load_run_model("h1_seed42", weights_dir=weights_dir, role="deploy_fp32", map_location="cpu")
    model.eval()
    t_star = float(info["frozen_threshold_f1_opt"])

    eval_tf = build_eval_transform(128)
    train_ds = datasets.ImageFolder(str(train_dir), transform=eval_tf)
    test_ds = datasets.ImageFolder(str(test_dir), transform=eval_tf)

    rng = np.random.default_rng(42)
    targets_train = np.array([y for _, y in train_ds.samples])
    idx0 = rng.choice(np.flatnonzero(targets_train == 0), size=512, replace=False)
    idx1 = rng.choice(np.flatnonzero(targets_train == 1), size=512, replace=False)
    calib_loader = DataLoader(Subset(train_ds, np.concatenate([idx0, idx1]).tolist()), batch_size=64, shuffle=False, num_workers=2)
    test_loader = DataLoader(test_ds, batch_size=64, shuffle=False, num_workers=2)

    matrices_verified = 0
    test_feats, test_logits_fp32, test_y = extract_features_and_logits(model.preprocessor, model.kan, test_loader)
    p_fp32 = logits_to_probs(test_logits_fp32)
    matrices_verified += _assert_live_variant_parity(
        "fp32_reference", p_fp32, saved_probs["p_H1_cpu_fp32"], test_y, t_star, exp3["fp32_reference"]
    )

    torch.backends.quantized.engine = "x86"
    dyn_cnn = quantize_dynamic(copy.deepcopy(model.preprocessor).eval(), {nn.Linear}, dtype=torch.qint8)
    dyn_model = HybridQuantizedH1(dyn_cnn, copy.deepcopy(model.kan).eval()).eval()
    _, tl_dyn, _ = extract_features_and_logits(dyn_model.preprocessor, dyn_model.kan, test_loader)
    p_dyn = logits_to_probs(tl_dyn)
    matrices_verified += _assert_live_variant_parity(
        "dynamic_int8_linear_only", p_dyn, saved_probs["p_H1_dyn_int8"], test_y, t_star, exp3["dynamic_int8_linear_only"]
    )

    static_models: Dict[str, nn.Module] = {}
    static_feats: Dict[str, np.ndarray] = {}
    example_inputs = (torch.randn(1, 3, 128, 128),)
    for backend in ("x86", "qnnpack"):
        torch.backends.quantized.engine = backend
        qmap = get_default_qconfig_mapping(backend)
        prep = prepare_fx(copy.deepcopy(model.preprocessor).eval(), qmap, example_inputs)
        with torch.inference_mode():
            for x_cal, _ in calib_loader:
                prep(x_cal)
        q_cnn = convert_fx(prep).eval()
        q_model = HybridQuantizedH1(q_cnn, copy.deepcopy(model.kan).eval()).eval()
        tf_q, tl_q, _ = extract_features_and_logits(q_model.preprocessor, q_model.kan, test_loader)
        tp_q = logits_to_probs(tl_q)
        matrices_verified += _assert_live_variant_parity(
            f"static_int8_{backend}",
            tp_q,
            saved_probs[f"p_H1_static_int8_{backend}"],
            test_y,
            t_star,
            exp3["static_int8_ptq_cnn"][backend],
        )
        static_models[backend] = q_model
        static_feats[backend] = tf_q

    kan_obj = model.kan.kan
    for tag, l_val, l_short in [("lut_uniform_L16", 16, "16"), ("lut_uniform_L8", 8, "8")]:
        luts = [
            build_ivano04_lut_layer(kan_obj.act_fun[0], l_val, True),
            build_ivano04_lut_layer(kan_obj.act_fun[1], l_val, True),
        ]
        assert sum(l["bytes"] for l in luts) == exp3["ivano04_lut_kan"]["variants"][f"fp32_cnn_{tag}"]["lut_bytes"]
        p_fp_lut = logits_to_probs(forward_ivano04_lut_head(test_feats, luts, kan_obj))
        p_x86_lut = logits_to_probs(forward_ivano04_lut_head(static_feats["x86"], luts, kan_obj))
        matrices_verified += _assert_live_variant_parity(
            f"fp32_cnn_{tag}",
            p_fp_lut,
            saved_probs[f"p_H1_fp32_lut{l_short}"],
            test_y,
            t_star,
            exp3["ivano04_lut_kan"]["variants"][f"fp32_cnn_{tag}"],
        )
        matrices_verified += _assert_live_variant_parity(
            f"int8_x86_cnn_{tag}",
            p_x86_lut,
            saved_probs[f"p_H1_int8_x86_lut{l_short}"],
            test_y,
            t_star,
            exp3["ivano04_lut_kan"]["variants"][f"int8_x86_cnn_{tag}"],
        )

    assert matrices_verified == 16
    print(
        f"[PASS] Live H1 FP32, Dynamic INT8, Static INT8 (x86/qnnpack), and IVANO-04 LUT-KAN ([16,16]/[8,8]) "
        f"matched all {matrices_verified}/16 confusion matrices and exact saved probabilities."
    )

    if run_benchmarks:
        print("\nRunning CPU batch=1 benchmarks (1T and 8T): all 4 model-only variants vs E2E JPEG (memory & disk)...")
        img_128 = [Path(p) for p, _ in test_ds.samples[::8][:500]]
        raw_jpg = sorted(raw_coco_dir.rglob("*.jpg"))[::5][:500] if raw_coco_dir and raw_coco_dir.exists() else []
        for threads in (1, 8):
            m_fp = benchmark_model_cpu(model, threads=threads, warmup=50, iters=500)
            torch.backends.quantized.engine = "x86"
            m_dyn = benchmark_model_cpu(dyn_model, threads=threads, warmup=50, iters=500)
            m_x86 = benchmark_model_cpu(static_models["x86"], threads=threads, warmup=50, iters=500)
            torch.backends.quantized.engine = "qnnpack"
            m_qnn = benchmark_model_cpu(static_models["qnnpack"], threads=threads, warmup=50, iters=500)
            print(
                f"  [Model-only b=1, {threads}T] FP32 med={m_fp['median_ms']:.3f} | "
                f"Dyn INT8 med={m_dyn['median_ms']:.3f} | "
                f"Static x86 med={m_x86['median_ms']:.3f} | "
                f"Static qnnpack med={m_qnn['median_ms']:.3f} ms"
            )
            for in_mem, mode_lbl in ((True, "RAM"), (False, "Disk")):
                e2e_128 = benchmark_e2e_jpeg_cpu(model, img_128, threads=threads, warmup=50, iters=500, in_memory_bytes=in_mem)
                print(
                    f"  [E2E 128x128 {mode_lbl}, {threads}T] decode={e2e_128['jpeg_decode']['median_ms']:.3f} + "
                    f"resize={e2e_128['resize_tensor_norm']['median_ms']:.3f} + "
                    f"fwd={e2e_128['model_forward_softmax']['median_ms']:.3f} = "
                    f"{e2e_128['total_e2e']['median_ms']:.3f} ms"
                )
                if raw_jpg:
                    e2e_raw = benchmark_e2e_jpeg_cpu(model, raw_jpg, threads=threads, warmup=50, iters=500, in_memory_bytes=in_mem)
                    print(
                        f"  [E2E Raw COCO {mode_lbl}, {threads}T] decode={e2e_raw['jpeg_decode']['median_ms']:.3f} + "
                        f"resize={e2e_raw['resize_tensor_norm']['median_ms']:.3f} + "
                        f"fwd={e2e_raw['model_forward_softmax']['median_ms']:.3f} = "
                        f"{e2e_raw['total_e2e']['median_ms']:.3f} ms"
                    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify/reproduce H1 INT8 PTQ and IVANO-04 LUT-KAN results.")
    parser.add_argument("--weights_dir", type=Path, default=REPRO_ROOT / "weights")
    parser.add_argument("--train_dir", type=Path, default=REPO_ROOT / "data" / "processed" / "vww_subset" / "train")
    parser.add_argument("--test_dir", type=Path, default=REPO_ROOT / "data" / "raw" / "coco-pilot" / "images")
    parser.add_argument("--raw_coco_dir", type=Path, default=REPO_ROOT / "data" / "raw" / "coco-pilot" / "raw")
    parser.add_argument("--live", action="store_true", help="Re-run FP32 + Dynamic/Static INT8 + LUT-KAN live across all 16 matrices.")
    parser.add_argument("--run_benchmarks", action="store_true", help="Also run CPU 1T/8T model-only (4 variants) and E2E JPEG (memory & disk) benchmarks.")
    args = parser.parse_args()

    saved_probs = verify_saved_edge_predictions(REPRO_ROOT)
    if args.live:
        run_live_edge_eval(args.weights_dir, args.train_dir, args.test_dir, args.raw_coco_dir, args.run_benchmarks, saved_probs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
