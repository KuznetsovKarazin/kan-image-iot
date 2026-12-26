# VWW-KOS-01 — Reproducibility Package (Pre-Fix Primary Snapshot)

This package freezes and documents all primary experimental materials from the `kan-image-iot` VWW person-detection study **prior to any code revisions** in PR #3 (`fix/pipeline-stability`) and PR #4 (`feat/fastres-mbconv-kan`), fulfilling [Issue #5](https://github.com/KuznetsovKarazin/kan-image-iot/issues/5).

It is branched from `main` (`6cefe6211157227da189a5d3582bf93e7aa7d8cb`) so that code PRs #3 and #4 remain strictly decoupled, and includes self-contained snapshots under `scripts/snapshots/` so all verification, table generation, plotting, and weight re-inference commands run directly on a clean checkout of this branch.

---

## 1. Environment, Hardware, and Dependencies

### Hardware & OS
- **CPU:** `AMD Ryzen 7 7700 8-Core Processor` (`8` physical cores / `16` logical threads, `x86_64`)
- **GPU:** `NVIDIA GeForce RTX 3090` (`24 GB` VRAM, CUDA `13.0`, cuDNN `92400`)
- **OS:** `Linux 6.14.0-37-generic` (`Ubuntu 24.04.1 LTS x86_64`)

### Python Environment
- **Python:** `3.12.3`
- **Core packages (`configs/pip_freeze_baseline.txt`):** `torch==2.14.0+cu130`, `torchvision==0.29.2+cu132`, `pykan==0.2.8`, `PyYAML==6.0.5`, `numpy==2.5.5`, `scipy==1.18.1`, `scikit-learn==1.10.0`, `matplotlib==3.11.2`, `pillow==13.0.0`, `pandas==3.1.2` (`pip freeze` strips local `+cu130`/`+cu132` suffixes and index URLs, so `pip_freeze_baseline.txt` lists `torch==2.14.0` and `torchvision==0.29.2`).
- **Important dependency note:** `pykan==0.2.8` omits `PyYAML` from its package metadata even though `kan/utils.py` and `kan/MultKAN.py` execute `import yaml`. Install `PyYAML>=6.0` alongside `pykan==0.2.8`.

```bash
python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install -r reproducibility/vww-kos-01/configs/pip_freeze_baseline.txt
```
*(Run from the repository root. On CPU-only hosts or machines without the CUDA 13 wheel index configured, install CPU `torch`/`torchvision` first and then install `pykan==0.2.8 PyYAML==6.0.5 numpy==2.5.5 scipy==1.18.1 scikit-learn==1.10.0 matplotlib==3.11.2 pillow==13.0.0 pandas==3.1.2` — `.pt` weights are portable between CPU and CUDA.)*

---

## 2. Checkpoints Archive (External Release + SHA-256)

Because `*.pt` and `*.pth` are globally ignored by `.gitignore`, all **35 `.pt` checkpoint files** across the 10 trained runs (`best`, `deploy_fp32` / `mlp_deploy_fp32`, `epoch_50`, and `final`) are packaged into a single archive for GitHub Release hosting:

- **Archive filename:** `vww-kos-01-weights.tar.gz` (`28,018,311` bytes = `26.72 MiB`)
- **Archive SHA-256:** `cb1bd8c77a9fa5d8974a6ad019e4ed305ecb5d422d7753f2fe3ba2637d73f065`
- **Download URL (GitHub Release):** `https://github.com/LATVIK/kan-image-iot/releases/download/vww-kos-01-weights/vww-kos-01-weights.tar.gz`

Download, verify, and unpack into `reproducibility/vww-kos-01/weights/` (`*.pt` remains gitignored so `git status` stays clean):

```bash
curl -L -o vww-kos-01-weights.tar.gz "https://github.com/LATVIK/kan-image-iot/releases/download/vww-kos-01-weights/vww-kos-01-weights.tar.gz"
echo "cb1bd8c77a9fa5d8974a6ad019e4ed305ecb5d422d7753f2fe3ba2637d73f065  vww-kos-01-weights.tar.gz" | sha256sum -c -
tar -xzf vww-kos-01-weights.tar.gz -C reproducibility/vww-kos-01/
(cd reproducibility/vww-kos-01 && sha256sum -c SHA256SUMS.txt --ignore-missing)
```

Exact per-file sizes and SHA-256 hashes for all 35 `.pt` files are recorded in `SHA256SUMS.txt` and `metadata/runs_provenance.json`.

---

## 3. Run Provenance, Code Versions, Seeds, and Logs

Every trained run (`10` runs total, `50` epochs each, `EMA decay=0.99`) is documented in `metadata/runs_provenance.json`:

| Run ID | Model | Execution Code State (at runtime) | Rebased PR Equivalent | `sync_ema_bn` | Seeds (`cli / ds / head`) | Best Epoch | Frozen `t*` (val) | Weight (`best` / `deploy`) |
|---|---|---|---|---|---|---:|---:|---|
| `baseline_seed42` | `Baseline` (`[64,32,24,16,2]`) | `main` (`6cefe6211`) + `kan_model_baseline_6cefe6211_speed.patch` | `fix/pipeline-stability` (`9608eb477`, PR #3) | `False` | `42 / 42 / 42` | `35` | `0.378548` | `weights/baseline_seed42/` |
| `h1_seed42` | `H1` (`FastRes-SE-Compact [32,12,2]`) | `feat/stage3-improvements` (`9512a4aec` train / `e4e892274` eval, local) | `feat/fastres-mbconv-kan` (`5b3c0cbd2`, PR #4) | `False` | `42 / 42 / 42` | `40` | `0.465436` | `weights/h1_seed42/` |
| `h2_seed42` | `H2` (`FastRes-SE-Wide [48,16,2]`) | `feat/stage3-improvements` (`9512a4aec` train / `e4e892274` eval, local) | `feat/fastres-mbconv-kan` (`5b3c0cbd2`, PR #4) | `False` | `42 / 42 / 42` | `47` | `0.442445` | `weights/h2_seed42/` |
| `h3_seed42` | `H3` (`MBConv-SE-IsoParam [64,16,2]`) | `feat/stage3-improvements` (`9512a4aec` train / `e4e892274` eval, local) | `feat/fastres-mbconv-kan` (`5b3c0cbd2`, PR #4) | `False` | `42 / 42 / 42` | `44` | `0.488963` | `weights/h3_seed42/` |
| `h2_seed43` | `H2` (`seed=43`) | `feat/fastres-mbconv-kan` (`5b3c0cbd2`, PR #4) | `5b3c0cbd2` (PR #4) | `True` | `43 / 43 / 43` | `37` | `0.437490` | `weights/h2_seed43/` |
| `h2_seed44` | `H2` (`seed=44`) | `feat/fastres-mbconv-kan` (`5b3c0cbd2`, PR #4) | `5b3c0cbd2` (PR #4) | `True` | `44 / 44 / 44` | `48` | `0.447382` | `weights/h2_seed44/` |
| `h3_seed43` | `H3` (`seed=43`) | `feat/fastres-mbconv-kan` (`5b3c0cbd2`, PR #4) | `5b3c0cbd2` (PR #4) | `True` | `43 / 43 / 43` | `47` | `0.454011` | `weights/h3_seed43/` |
| `h3_seed44` | `H3` (`seed=44`) | `feat/fastres-mbconv-kan` (`5b3c0cbd2`, PR #4) | `5b3c0cbd2` (PR #4) | `True` | `44 / 44 / 44` | `41` | `0.454490` | `weights/h3_seed44/` |
| `h1_mlp_seed42` | `H1-MLP` (`[32,203,2]`) | `feat/fastres-mbconv-kan` (`5b3c0cbd2`, PR #4) | `5b3c0cbd2` (PR #4) | `True` | `42 / 42 / 42` | `36` | `0.471550` | `weights/h1_mlp_seed42/` |
| `h3_mlp_seed42` | `H3-MLP` (`[64,267,2]`) | `feat/fastres-mbconv-kan` (`5b3c0cbd2`, PR #4) | `5b3c0cbd2` (PR #4) | `True` | `42 / 42 / 42` | `37` | `0.458548` | `weights/h3_mlp_seed42/` |

### Notes on Provenance & Recovered Logs
- **Historical local branches vs. PR branches:** `Baseline` and Stage 3 (`seed=42`) were trained on `2026-12-22` prior to adding `sync_ema_bn` in PR #3 (`ef22f2356` → `9608eb477`). Follow-up runs (`H1-MLP`, `H3-MLP`, `H2/H3 seeds 43 & 44`) were trained on `2026-12-23` on `5b3c0cbd2` with `sync_ema_bn` active. Despite class-name refactoring (`DualPool`, `MBConvSEBlock`) between `e4e892274` and `5b3c0cbd2`, all Stage 3 `state_dict` keys remain 100% compatible.
- **Resolved configs (`configs/*_resolved_config.json`):** Each of the 10 runs (including `h1_mlp_seed42_resolved_config.json` and `h3_mlp_seed42_resolved_config.json` reflecting `mlp_hidden=203/267`, `seed=42` in `scripts/snapshots/exp1_cnn_mlp.py`) has a resolved JSON configuration alongside the base presets. For `baseline_seed42`, `scripts/snapshots/kan_model_baseline_6cefe6211_speed.patch` records the exact `+1`-line `self.kan.speed()` call over `6cefe6211:src/models/kan_model.py` (`sync_ema_bn` only added later in PR #3).
- **Training logs (`training_logs/`):** Named `training_logs/` (rather than `logs/`, which is globally gitignored by root `.gitignore`) so all preserved logs travel in Git. Full stdout logs are preserved as `.txt` for `Baseline` (`training_logs/baseline_train.txt`), Stage 3 (`training_logs/stage3_h{1,2,3}_train.txt`, `*_analyze_val.txt`; exact process wall times `841.93 s`, `904.95 s`, `1336.60 s` are recorded in `metadata/runs_provenance.json`), and dataset download (`training_logs/prepare_coco_test.txt`). For follow-up runs (`H1-MLP`, `H3-MLP`, `H2/H3 seeds 43 & 44`), raw stdout `.log` files were not saved at runtime; complete 50-epoch training curves (`train_loss`, `train_acc`, `val_loss`, `val_acc`, `lr`) were recovered from `epoch_50` / `final` checkpoints into `training_logs/histories/*.json` alongside `results/per_run_analyses/*/training_summary.json`.
- **`results/per_run_analyses/` note:** For `baseline_seed42`, only authentic Baseline files (`model_architecture.txt`, `training_summary.json`) are kept here because the shared `analysis/` text/JSON outputs were overwritten during H3's `val` run; complete authentic Baseline metrics, summary, and timings are preserved in `results/baseline_raw_metrics.json` and `results/independent_test_baseline_metrics.json`. Duplicate `model_architecture.txt` copies for `h2_seed43/44` and `h3_seed43/44` are omitted (identical to `seed42`).
- **Stage 3.0 exploratory pilots (not in main report tables):** All exploratory pilot runs, linear probes, and baseline validation error diagnostics (`baseline_val_diagnostics.json`, `baseline_val_error_anatomy.json`, `pilot_results.json`, `pilot_results_full.json`) are preserved in `results/stage3_research/` with their scripts in `scripts/snapshots/pilot_*.py`.
- **`val` `t*` precision note (`h2_seed42` / `h3_seed42`):** Because Stage 3.1 per-image `val` probabilities were recovered from `best.pt`, `t*` recomputed from `val_predictions.csv` differs by `-5.50e-7` (`H2 seed 42`: `0.44244472` vs `0.44244527`) and `-7.17e-8` (`H3 seed 42`: `0.48896320` vs `0.48896327`) from `results/stage3_val_summary.json`, with `0` confusion-matrix differences on both `val` and `independent_test`.
- **Excluded pre-existing directory:** `experiment_data/kan_64_24-16-8_grid5_deg3_img128_bs64_lr0.002_wd1e-05_do0.05` comes from earlier commit `d496c6876` and is unrelated to these runs.

---

## 4. Dataset Manifests & IVANO-03 Comparison

Raw images are not duplicated here. `data/processed/vww_subset/` (`train`, `val`, `test`) is already tracked in the repository; on a fresh clone where `data/raw/coco-pilot/images` has not been prepared yet, generate it from the frozen IVANO-03 manifest before running disk/re-inference checks:

```bash
python reproducibility/ivano-03/scripts/prepare_coco_test.py reproducibility/ivano-03/results/coco-test-candidate.json data/raw/coco-pilot
```

File lists, labels, COCO IDs, near-grayscale flags (`(max(R,G,B) - min(R,G,B)).max() < 0.04`), and JPEG SHA-256 hashes are stored in:
- `manifests/val_manifest.csv` — `4,830` images (`2,415 no_person`, `2,415 person`; `4,830` unique COCO IDs; `145` near-grayscale [`49` neg, `96` pos]).
- `manifests/independent_test_manifest.csv` — `4,000` images (`2,000 no_person`, `2,000 person`; `4,000` unique COCO IDs; `117` near-grayscale [`42` neg, `75` pos]; `0` COCO ID overlap with `val`).

Comparison against [IVANO-03 `coco-test-candidate.json`](../ivano-03/results/coco-test-candidate.json) (`SHA-256: 1ccb7b6d750ab2383a80e6c466bac50ed8084abb4fc7a5fe3f9a7ef95c0e4126`) is recorded in `manifests/ivano03_comparison.json`:
- **Exact parity:** `4,000 / 4,000` exact matches by filename, class label, COCO ID, and Flickr ID (`0` missing, `0` extra).
- **Documented provenance details:**
  1. `1,245` files are named `COCO_val2014_*.jpg` and `2,755` are named `COCO_train2014_*.jpg` — expected because `coco-test-candidate.json` samples from `vww/annotations/instances_train.json`, which includes COCO `val2014` images not belonging to VWW's validation split (`0` overlap with `train`/`val`/`legacy_test`).
  2. Per `training_logs/prepare_coco_test.txt`, `3,999` images downloaded directly from `images.cocodataset.org` HTTP, while `COCO_train2014_000000065516.jpg` hit repeated TCP `ConnectionResetError(104)` and was fetched via the COCO S3 HTTPS mirror (`https://s3.amazonaws.com/images.cocodataset.org/train2014/COCO_train2014_000000065516.jpg`) before identical `128×128` LANCZOS preprocessing.

---

## 5. Per-Image Predictions: Primary vs. Recovered (`metadata/predictions_provenance.json`)

All per-image probabilities are stored with exact IEEE-754 `float64` round-trip precision (`repr(float)`):
- **`predictions/val_predictions.csv`** (`4,830` rows × `10` runs):
  - **Primary (originally saved `.npz`):** `p_Baseline_seed42`, `p_H2_seed43`, `p_H2_seed44`, `p_H3_seed43`, `p_H3_seed44`, `p_H1_MLP_seed42`, `p_H3_MLP_seed42` (originally stored without filenames; matched 1-to-1 to deterministic `ImageFolder` order).
  - **Recovered from saved `best.pt` weights:** `p_H1_seed42`, `p_H2_seed42`, `p_H3_seed42` — not saved per-image during Stage 3.1, recovered on `RTX 3090 CUDA` (`weights/h{1,2,3}_seed42/kan_person_detector_best.pt`) and verified **1-to-1** (`0` CM differences, `<1e-6` `t*` & `ROC-AUC` parity) against `results/stage3_val_summary.json`.
- **`predictions/independent_test_predictions.csv`** (`4,000` rows × `10` runs + Stage 2 Baseline column):
  - **All 10 runs are primary** from `experiment_data/stage3_final_eval/independent_test_predictions.npz` and `experiment_data/followup_checks/results/*_preds.npz` (with `COCO ID` and `filename` attached in verified `ImageFolder` order).
  - Also includes `p_Baseline_seed42_stage2_npz` from `experiment_data/baseline_predictions.npz` (`max |Δp| = 8.64e-8` vs `p_Baseline_seed42` due to `float32` vs `float64` softmax; `0` prediction flips).
- **`predictions/edge_h1_predictions.csv`** (`4,000` rows × `8` H1 quantization/LUT-KAN variants):
  - **Recovered deterministically** from `weights/h1_seed42/kan_person_detector_deploy_fp32.pt` (`seed=42` `1,024`-image `train` calibration subset) because `exp3_edge_deploy.py` originally stored only aggregate JSON (`results/followup/exp3_h1_edge_deploy.json`); all `16` confusion matrices (`@0.5` and `@t*`) match `exp3_h1_edge_deploy.json` **1-to-1**.

---

## 6. INT8 & LUT-KAN Edge Experiments and Latency Separation (`metadata/hardware_and_benchmark.json`)

- **Quantization & LUT-KAN (`scripts/reproduce_edge_eval.py`, `results/followup/exp3_h1_edge_deploy.json`):**
  - `Dynamic INT8`: `torch.ao.quantization.quantize_dynamic(..., {nn.Linear}, qint8)` (quantizes `projection.1` only).
  - `Static INT8 PTQ`: `prepare_fx` / `convert_fx` on `FastResSEPreprocessor` calibrated on `1,024` balanced `train` images (`512` per class, `seed=42`) for both `qnnpack` and `x86`.
  - `IVANO-04 LUT-KAN`: uniform `L=[16, 16]` (`94,752 B`) and `L=[8, 8]` (`58,848 B`) using `uint8` (`b_q=1`), `FP16` `y_min`/`scale` (`b_m=2`), `K=11` segments, linear interpolation, `oob=zero`. Evaluated in NumPy for accuracy, logit MAE, and persistent memory (`B_i` formula); C/MCU runtime latency was not benchmarked here.
- **Latency protocol separation (`AMD Ryzen 7 7700`, `batch_size = 1`, `50 warmup + 500 iters`, `1T` & `8T`):**
  1. **Model-only forward:** `torch.randn(1, 3, 128, 128)` (`latency_model_only`; Stage 3 also reports `batch_size=1` and `batch_size=64` on `CPU 1T/8T` and `RTX 3090`).
  2. **End-to-End JPEG-to-Decision (`latency_end_to_end_jpeg_resize`):** separates `1. PIL JPEG Decode` → `2. Resize(128×128)+Normalize` → `3. Model Forward+Softmax` across `500` frames (`128×128` prepared JPEGs vs raw COCO JPEGs: mean `561.98×490.54` across all `500` sampled frames and `539.84×498.98` logged on `raw_jpg_paths[:50]` in `metadata/hardware_and_benchmark.json`; both disk JPEG and in-memory `BytesIO` modes).

---

## 7. Independent Weight Re-Inference & Known CUDA TF32 vs. CPU FP32 Differences

Re-running inference from saved `.pt` weights on the `4,000` `independent_test` images (`scripts/verify_reproducibility.py --reinfer`) yields:

1. **On `RTX 3090 CUDA` (`cudnn.allow_tf32=True`, PyTorch Ampere default):**
   - **All 10 runs (`Baseline`, `H1`, `H2` s42/43/44, `H3` s42/43/44, `H1-MLP`, `H3-MLP`):** **`max |Δp| = 0.00e+00`** (`0` flips at both `0.5` and `t*`).
   - `H3 vs H3-MLP`: `@0.5` `b/c = (137, 153), p = 0.3784`; `@t*` `b/c = (133, 166), p = 0.0640`.
2. **On `CPU` or `CUDA --disable_tf32` (strict IEEE-754 FP32):**
   - Root cause: `torch.backends.cudnn.allow_tf32=True` on Ampere GPUs introduces `~5.3e-4` to `1.2e-3` probability drift in `Conv2d` vs strict IEEE-754 FP32 (verified by disabling TF32 on CUDA, which collapses `max |p_cuda_fp32 - p_cpu|` to `1.43e-6` on `H1` and `1.26e-6` on `H3` with `0` flips vs CPU).
   - **Two exact single-image boundary flips at threshold `0.500000` (`0` flips at `t*`):**
     - **`H1 (seed=42)` — COCO ID `356387`** (`person/COCO_val2014_000000356387.jpg`, `y_true=1`): `p_saved (CUDA TF32) = 0.5001626965` → `p_CPU = 0.4999519791` (`1665 TP / 85.775%` in `results/independent_test_stage3_metrics.json` vs `1664 TP / 85.750%` in `results/followup/exp3_h1_edge_deploy.json`).
     - **`H3 (seed=42)` — COCO ID `343792`** (`person/COCO_train2014_000000343792.jpg`, `y_true=1`): `p_saved (CUDA TF32) = 0.4999174988` → `p_CPU = 0.5000853064` (`1690 TP / 88.325%` vs `1691 TP / 88.350%`), which shifts `H3 vs H3-MLP @0.5` discordant counts from `(137, 153), p = 0.3784` to `(136, 153), p = 0.3466`. At `t*`, `(133, 166), p = 0.0640` is invariant.
   - `Baseline (seed=42)` (`max |Δp| = 6.44e-7`) and `H3-MLP (seed=42)` (`max |Δp| = 1.95e-3`) have **`0` flips** at both `0.5` and `t*`.
   - On `val` (`n = 4,830`), the same 1-image boundary shift between `allow_tf32=False`/CPU (`4,132/4,830` = `85.55%` in `training_logs/stage3_h1_train.txt` and `H1_seed42_history.json`) and `allow_tf32=True` CUDA (`4,133/4,830` = `85.57%` in `results/stage3_val_summary.json` and `predictions/val_predictions.csv`) appears for `H1 (seed=42)` at `@0.5`.

---

## 8. Reproduction & Verification Commands

Run all commands from the **repository root** after activating your environment:

```bash
# 1. Verify manifests and parity with IVANO-03 coco-test-candidate.json (add --check_disk if images are present)
python reproducibility/vww-kos-01/scripts/verify_manifests.py --check_disk

# 2. Recompute t* (val-only), metrics @0.5 & @t*, Wilson CIs, Paired Bootstrap (B=10,000, seed=42),
#    exact McNemar tests, multi-seed mean±std, and Markdown tables (no weights needed)
python reproducibility/vww-kos-01/scripts/recompute_tables_and_stats.py

# 3. Regenerate all 8 report figures from tracked CSV/JSON/history files (no weights needed)
python reproducibility/vww-kos-01/scripts/reproduce_figures.py --out_dir /tmp/vww_kos_01_figs

# 4. Run full automated audit (without weights; verifies SHA256SUMS, manifests, JSON parity, McNemar, edge CSV)
python reproducibility/vww-kos-01/scripts/verify_reproducibility.py

# 5. After unpacking vww-kos-01-weights.tar.gz into reproducibility/vww-kos-01/weights/:
#    Re-run live inference on 4,000 test images for Baseline, H1, H3, H3-MLP (seed=42)
python reproducibility/vww-kos-01/scripts/verify_reproducibility.py --check_weights --reinfer --device auto
#    (Optional: check all 10 runs with exact 0.0 RTX 3090 parity, or strict IEEE-754 FP32 on CPU / CUDA --disable_tf32)
python reproducibility/vww-kos-01/scripts/verify_reproducibility.py --check_weights --reinfer --all_runs --device cuda --strict_cuda
python reproducibility/vww-kos-01/scripts/verify_reproducibility.py --check_weights --reinfer --device cpu

# 6. Reproduce all 8 H1 edge variants live from deploy_fp32.pt + dataset (16 confusion matrices:
#    FP32, Dynamic INT8, Static INT8 x86/qnnpack, IVANO-04 LUT-KAN L=16/L=8 at @0.5 and @t*;
#    add --run_benchmarks to also run CPU 1T/8T model-only [4 variants] & E2E JPEG [RAM + Disk] latency)
python reproducibility/vww-kos-01/scripts/reproduce_edge_eval.py --live
```
