# Reproduction guide

## 1. Check the tables locally

Use this directory as the working directory. The numerical analysis was run with Python 3.12.16 on Linux x86-64. The short verification needs NumPy and SciPy. It uses no internet once dependencies are installed. The checks read the stored score arrays with pickle disabled, reconstruct per-image CSVs in a temporary directory, recompute the comparisons, check an independent scalar implementation, and test the decision identities. The per-image inputs are the newly computed probabilities in this branch.

```sh
python -m pip install -r requirements.txt
python verify.py
python verify.py --keep expanded
```

On Windows with the Python 3.12 launcher, double-click `verify.cmd` to install dependencies in a local virtual environment and run the short verification. The wrapper was reviewed only. For manual checks use `py -3.12` in place of `python`. Use a new folder name for each `--keep` run. Inspect `expanded/recalculated/pilot.csv` and `expanded/recalculated/metrics.csv` for one compact test of the four seed-42 FP32 checkpoints. The following cross-check uses only the Python standard library.

```sh
python checks/independent_check.py expanded/recalculated/pilot.csv expanded/recalculated/metrics.csv
```

The general SHA-256 check covers source files and outputs. The training-tree audit, the block screen and the comparison to external source scores require the respective inputs for live replay. Only file integrity is checked for those summaries by the short command. Timing statistics are reconstructed from the measured trace. The short command never trains a network.

## 2. Run the models again

Use a fresh Python 3.12 environment. The full pipeline uses PyTorch 2.9.1 CPU, torchvision 0.24.1 CPU and Pillow 13.0.0. The x86 backend and FX quantization APIs are version-sensitive. Commands below write only to `work`. Allow a few GB for imports, input downloads and features. COCO image downloads require external network access. No photographs are redistributed.

```sh
python -m pip install -r requirements-full.txt
python src/setup_inputs.py work
python src/training_ids.py work/manifests work
python src/training_pixels.py work/calibration.csv work/cal
python src/training_pixels.py work/manifests/val_manifest.csv work/val --split val
python src/prepare.py work/manifests/independent_test_manifest.csv work/test --download
```

For offline access to prior files, add `--snapshot PATH_TO_VWW_KOS_01` to the setup command. The directory must contain the two manifests and the original release tarball. For the last step use `--coco PATH_TO_COCO` if original `train2014` and `val2014` folders are local. Preexisting 128-pixel files in `work/cal`, `work/val`, and `work/test` are checked against the expected hashes. The corresponding class folders are `no_person` and `person`. On a transient download failure, rerun the affected image step after a pause. No row may be dropped or replaced. Original calibration and validation JPEGs also have pinned repository fallbacks. SHA-256 checks apply to prepared test/validation files. Training inputs use blob IDs verified against the two pinned Git trees.

### 2a. Re-evaluation of existing checkpoints

```sh
python src/infer.py work work/manifests
python src/bn_control.py work work/manifests
python src/analyze.py work/generated work/calculated
python src/diagnose.py work work/manifests
python src/mixed.py work work/manifests
python src/timing.py work work/manifests
```

Calibration is deterministic on 1,024 training images, 512 per class. Statistical analysis runs on the CPU outputs. Standard inference and calibration use batch size 64 with a shorter final batch where needed. A single batch of 64 must fit in memory. The timing program processes one request at a time on one thread. Keep other work off the machine for a timing study. Compare both probabilities and labels by ID. Numerical agreement can depend on CPU, kernels, thread count and batch size. Record any altered decisions separately. A CSV with freshly recomputed values is never a substitute for an archived file of a different vintage.

The extra check against the upstream loader requires the trusted snapshot, including its Python dependencies and pykan 0.2.8. The earlier CPU pilot is only needed for `source_check.py`. The URLs and versions are listed in the [audit](docs/technical_audit.md).

```sh
python checks/compare_loader.py work PATH_TO_VWW_KOS_01
python src/source_check.py work/generated PATH_TO_VWW_KOS_01 PATH_TO_OLD_PILOT/probabilities.csv work/ref.csv
```

### 2b. Independently trained classifiers

```sh
python src/features.py work work/manifests
python src/train_heads.py work
python src/probe_report.py work/probes work/calculated
python checks/checkpoint_replay.py work work/probes
```

The last command checks the regenerated state dictionaries against their own scores. To verify the supplied heads instead, use `python verify.py --keep expanded`, copy the three locally recomputed `features_*.npz` files from `work` to `expanded`, then run `python checks/checkpoint_replay.py expanded checkpoints`. Feature extraction needs the official torchvision MobileNetV3-Small checkpoint from download.pytorch.org. Its expected digest is embedded in the code. The labels and splits match the preceding benchmark. The trainable models in `checkpoints/` use a separate code path from H1 and H3.

Use `python src/scores.py pack work work/new_data` after both tracks to compact the new arrays. A raw array archive stores integer IDs, a field encoding twice the label plus an indicator of the original orientation being lexicographically first, and two float64 scores per image. The test/validation scores are from inference, not cross-validation. Only the twelve newly trained heads and their training-only feature projection are included in `checkpoints/`. The upstream detectors and MobileNet weights remain at their respective sources.
