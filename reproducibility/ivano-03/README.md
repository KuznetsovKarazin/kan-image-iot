# IVANO-03 — VWW LUT allocation protocol

Protocol for the IVANO-04 validation pilot. The `test/ivano-03` branch starts from [kan-image-iot commit `c2e17e97`](https://github.com/KuznetsovKarazin/kan-image-iot/tree/c2e17e97e87436c177e18c0d451f1da6beea88e5), the revision pinned in Giovanni Napolitano's archived experiment notebook.

## Research question

Using the same trained checkpoint and the same overall memory budget, does choosing a LUT size for each KAN layer preserve more person-class recall than using a uniform size?

A related approach is described by Yin et al., who vary the input and output bit widths of individual KAN functions to adjust LUT resolution and reduce FPGA resource use. This experiment varies LUT resolution by changing the number of samples per segment in each KAN layer, keeping the quantization format fixed, and compares person recall against a uniform allocation under the same memory budget.
[Yin et al., Sections III and V](https://arxiv.org/html/2508.17069v1)

## Checkpoint and scope

The candidate is Giovanni Napolitano's historical checkpoint from `KAN_Thesis_Code_FINAL.rar`, which Prof. Oleksandr Kuznetsov identified on Trello as the archive from 6 October 2026. We downloaded and extracted the archive locally after he granted us access on Google Drive. Access to the archive and its Drive link is restricted to the research group. [Archive provenance and access instructions](https://trello.com/c/RmHpgoIC) · [Sharing guidance](https://trello.com/c/jiCcKrlI)

The checkpoint is at `artifacts/checkpoint/kan_person_detector_best.pt` relative to the extracted archive. We verified its SHA-256 from that directory's root with the following command.

```powershell
Get-FileHash -Algorithm SHA256 -LiteralPath .\artifacts\checkpoint\kan_person_detector_best.pt
```

The computed SHA-256 matched the value recorded on Trello: `03b4132217626a7a4e3fc91813ad84ea9794152409e042569ec515c20c5d9ffc`. [Checkpoint provenance and expected hash](https://trello.com/c/RmHpgoIC)

The archive's `config/exp01_bs512_config.json` records the training batch size (512) and the KAN input and hidden widths (64 and [24, 16, 8]). The four layer dimensions in `artifacts/lut_L16/manifest.json` confirm the full head shape, including the final two outputs. `results/EXP01_FP32_official_results.json` records `best_epoch: 49`.

The CNN processes RGB images at 128 × 128 and produces 64 features. The initial scope is the KAN head, with widths `64 → 24 → 16 → 8 → 2`. Evaluate all variants on the same CNN features. Estimate the head separately from the image-to-CNN-to-KAN pipeline. Use ESP32-C3 for the later head-only measurements.

## Data and independence

The historical checkout provides 100,000 training images, 4,830 validation images and 4,000 test images. The validation has 2,415 images per class, consistent with the archived threshold analysis. All three methods found [4,000 test–validation pairs](results/overlap/historical-test-vs-val/coco-test-vs-val.json), covering every historical test image. The [train–validation SHA-256 report](results/overlap/historical-train-vs-val/train-val-full.json) contains zero matches.

To identify the historical validation set for LUT allocation, we traced the data-loading steps in `notebook/01_KAN_Thesis_Experiments_FINAL.ipynb` from the extracted archive. We first checked which version of `kan-image-iot` the notebook used. The `git checkout` command in cell 7 selects commit `c2e17e97`. We then followed the validation loader in cell 45, where Torchvision's `datasets.ImageFolder` reads `/content/kan-image-iot/data/processed/vww_subset/val`. Cell numbers count all cells from the beginning of the notebook.

Using that commit and repository-relative path, we located the validation directory in our local checkout and counted 2,415 images in each class. The class counts and the total of 4,830 match the archived `EXP01_validation_threshold_analysis.json`. On that basis, we propose this directory as the validation set for selecting the per-layer allocation. The exact list of images loaded by the historical run remains unverified because we did not locate a run-time manifest.

| Dataset check | COCO IDs in common | Flickr photo IDs in common | Exact SHA-256 pairs |
|---|---:|---:|---:|
| Historical train (100,000) vs. historical validation (4,830) | 0 | 0 | 0 |
| Historical test (4,000) vs. historical validation (4,830) | 4,000 | 4,000 | 4,000 |
| Candidate test (4,000) vs. historical train (100,000) | 0 | 0 | 0 |
| Candidate test (4,000) vs. historical validation (4,830) | 0 | 0 | 0 |
| Candidate test (4,000) vs. historical test (4,000) | 0 | 0 | 0 |

As a positive control, the same combined audit used for the candidate found all 4,000 historical test JPEGs in validation. Each pair matched by COCO ID, Flickr photo ID and SHA-256. A separate download-and-resize control reproduced the historical validation JPEG for COCO ID 831 byte for byte.

Historical COCO IDs come from JPEG filenames. The VWW annotation JSONs map those IDs to Flickr URLs, whose photo IDs are used for the second check. Candidate IDs are excluded during selection. SHA-256 detects byte-identical files after preprocessing. Copies published under different source IDs and transformed copies can evade these checks.

The proposed test is sampled from the annotated images in `instances_train.json`. Of its 118,287 images, 100,000 have COCO IDs already present in the historical splits. Excluding them leaves `118,287 − 100,000 = 18,287` images. The Flickr ID checks against the historical splits and within the remaining pool yielded no further exclusions.

These 18,287 images are the pool from which `select_coco_test.py` builds the proposed test manifest. The pool contains 6,618 `person` and 11,669 `no_person` images. The selector samples 2,000 per class with seed 42. The [COCO/VWW test manifest](results/coco-test-candidate.json) is frozen at commit `8978ffac` with SHA-256 `1ccb7b6d750ab2383a80e6c466bac50ed8084abb4fc7a5fe3f9a7ef95c0e4126`. This hash refers to the committed bytes with LF line endings. Use the frozen test set only after the evaluation code and configurations have been fixed.

To reproduce the historical checks, run from the repository root with Python 3.10 or later. Both scripts use only the Python standard library.

```powershell
python reproducibility/ivano-03/scripts/compare_images.py data/processed/vww_subset/train data/processed/vww_subset/val --output reproducibility/ivano-03/results/overlap/historical-train-vs-val/train-val-full.json
python reproducibility/ivano-03/scripts/check_coco_test_overlap.py data/processed/vww_subset/test data/processed/vww_subset data/raw/ivano-03/overlap-reports --split val --left-set test
```

The combined audit writes `historical-test-vs-val/coco-test-vs-val.json` inside a timestamped run directory. The published overlap reports are grouped by split pair under `results/overlap/`.

Run the following commands to reproduce the historical train–validation ID checks. The script uses only the Python standard library.

```powershell
python reproducibility/ivano-03/scripts/compare_image_ids.py data/processed/vww_subset/train data/processed/vww_subset/val --method coco_id --output reproducibility/ivano-03/results/overlap/historical-train-vs-val/train-val-coco_id.json
python reproducibility/ivano-03/scripts/compare_image_ids.py data/processed/vww_subset/train data/processed/vww_subset/val --method flickr_id --annotations data/processed/vww/annotations --output reproducibility/ivano-03/results/overlap/historical-train-vs-val/train-val-flickr_id.json
```

Single-method reports identify the method in the header and list each matching pair with repository-relative paths. The recorded train–validation checks are available for [COCO ID](results/overlap/historical-train-vs-val/train-val-coco_id.json) and [Flickr photo ID](results/overlap/historical-train-vs-val/train-val-flickr_id.json).

### Wake Vision overlap exploration

We explored Wake Vision as an alternative test source. This exploratory check covers only two pairs: one Wake Vision image compared with a known duplicate and with a visually distinct control. It downloads the JPEG from row 248 of the Wake Vision test viewer (zero-based), verifies the filename `9375591809_442dd52925_o.jpg`, applies the same 128 × 128 preprocessor, and compares it with two historical COCO training JPEGs already prepared at 128 × 128. COCO `177470` shows the same wheelchair tennis scene, with players on a blue court. The two prepared copies show the same scene at 128 × 128. The decoded RGB values differ at 15,961 of the 16,384 pixel positions. COCO `9` shows colorful food containers and serves as the distinct-photo control. [Wake Vision test viewer](https://huggingface.co/datasets/Harvard-Edge/Wake-Vision/viewer/default/test?row=248) · [Official Open Images test metadata](https://storage.googleapis.com/openimages/2018_04/test/test-images-with-rotation.csv)

From the repository root, install the dependencies if they are missing from your Python environment, then run the comparison.

```powershell
python -m pip install requests Pillow numpy ImageHash==4.3.2 pdqhash==0.2.9
python reproducibility/ivano-03/scripts/check_wake_vision_pair.py reproducibility/ivano-03/results/overlap/wake-vision-vs-historical-train/wake-vision-controls.json
```

| Method | Same photo (COCO 177470) | Different photo (COCO 9) |
|---|---|---|
| COCO ID | Wake Vision provides no COCO ID. | Wake Vision provides no COCO ID. |
| Flickr photo ID | Both point to `9375591809`. | `9375591809` vs. `4622125393`. |
| SHA-256 | Different hashes. | Different hashes. |
| Open Images–COCO CSV | Line **3030**, counting the header as line 1, links `coco_id=177470` to `open_images_id=391aabcdfa296b0f`. The official Open Images test metadata gives the same original filename as the Wake Vision record for that Open Images ID. | The CSV has no entry for COCO `9`. |
| pHash Hamming distance | 0 / 64 bits | 36 / 64 bits |
| PDQ Hamming distance | 6 / 256 bits | 126 / 256 bits |

The two copies of the tennis photo had different SHA-256 hashes after the same 128 × 128 preprocessing. The visual review, shared Flickr ID and official Open Images–COCO mapping confirmed the source photo. The perceptual distances were 0/64 (pHash) and 6/256 (PDQ) for those two copies, and 36/64 and 126/256 for the food-container control.

This exploratory result suggests using perceptual hashes alongside the existing checks. If a distance falls at or below a threshold established for that method, the audit could log a warning so the pair can be reviewed before making an exclusion decision. Setting the thresholds and assessing false positives and missed duplicates would require more known pairs, including visually similar but distinct photos. The frozen COCO/VWW manifest defines the independent test. [Official Open Images–COCO overlap CSV](https://storage.googleapis.com/openimages/v6/OID_COCO_overlaps.csv) · [Open Images audit](https://storage.googleapis.com/openimages/web/2022-06-21-overlaps-with-coco-and-flickr30k.html) · [JSON report](results/overlap/wake-vision-vs-historical-train/wake-vision-controls.json)

### Preprocessor provenance and reproduction check

1. The experiment notebook pins `kan-image-iot` at `c2e17e97`. That revision contains the prepared historical JPEGs. Its `scripts/download_dataset.py` downloads COCO and generates the VWW annotations, then creates the subset directories. The notebook's evaluation resize runs when loading images for inference. The code that originally wrote the historical JPEGs was not identified in that revision. [Historical checkout](https://github.com/KuznetsovKarazin/kan-image-iot/tree/c2e17e97e87436c177e18c0d451f1da6beea88e5)
2. VWW-01 points to Daniele Faggi's `scripts/prepare_dataset.py` on the upstream `v2b` branch. We pinned commit `330395f7a9406e73d8501a68c9b2daae2747b6af` and use its `copy_resize_images()` with size 128 × 128. The function opens the image with Pillow, converts it to RGB, resizes with LANCZOS and saves a JPEG. This source appeared in Git after the historical JPEGs, so we checked its output on a known example. [VWW-01](https://trello.com/c/CdIhyRq3) · [Pinned preparer](https://github.com/KuznetsovKarazin/kan-image-iot/blob/330395f7a9406e73d8501a68c9b2daae2747b6af/scripts/prepare_dataset.py)
3. An initial check used the Flickr copy and bilinear resize. Its SHA-256 differed, and that trial changed both the source JPEG and the resize filter. In the repeatable check, `check_coco_preprocessing.py` looks up COCO ID 831 in the VWW annotations, downloads the JPEG from its `coco_url` with the shared parallel downloader configured for one worker and runs the pinned preparer. The check expects a byte-for-byte match and exits with a nonzero status on mismatch. The resulting SHA-256 matches the historical validation JPEG exactly: `665f40a00542414029e49268302521629ab2f25d04924dd85b24f49a73412435`. This establishes byte-for-byte reproduction for ID 831.
4. We extracted only `copy_resize_images()` and its imports (`os` and `PIL.Image`) from the pinned upstream file into [scripts/prepare_dataset.py](scripts/prepare_dataset.py). The function is unchanged and keeps Daniele Faggi's attribution. The upstream README declares MIT for the project. [Upstream source and attribution](https://github.com/KuznetsovKarazin/kan-image-iot/blob/330395f7a9406e73d8501a68c9b2daae2747b6af/scripts/prepare_dataset.py) · [Upstream license declaration](https://github.com/KuznetsovKarazin/kan-image-iot/blob/330395f7a9406e73d8501a68c9b2daae2747b6af/README.md#license)

Both IVANO-03 commands import the included function directly. Our selector supplies the image records and COCO IDs. Our downloader stores the inputs under `<input_dir>/train2014/` and `<input_dir>/val2014/`, as indicated by each JPEG filename. The callers supply the output directory and `size=(128, 128)`. In the candidate pipeline, the outputs go under `data/raw/coco-pilot/images/person/` and `data/raw/coco-pilot/images/no_person/`.

The IVANO-03 scripts use `copy_resize_images()` from the included [preprocessing module](scripts/prepare_dataset.py). We copied the function and its required imports from Daniele Faggi's `prepare_dataset.py` at commit `330395f7`. [Original source at the pinned commit](https://github.com/KuznetsovKarazin/kan-image-iot/blob/330395f7a9406e73d8501a68c9b2daae2747b6af/scripts/prepare_dataset.py)

To check that this function reproduces the historical preprocessing for COCO ID `831`, run the command below from the repository root. The script downloads the original JPEG, resizes it to 128 × 128 and compares its SHA-256 with the historical validation JPEG. Install its dependencies if they are missing from your Python environment.

```powershell
python -m pip install requests Pillow
python reproducibility/ivano-03/scripts/check_coco_preprocessing.py --id 831
```

A more direct check for byte-identical originals would retrieve the source JPEGs for both sets and compare their SHA-256 hashes before resizing or re-encoding. For large datasets, this can require substantial download time and storage, and some historical source URLs may no longer be available. Source IDs and perceptual hashes can complement this check when different copies of the same photo already have different bytes.

## Prepare and check the candidate test set

Run from the repository root with the historical dataset available.

1. Use the included [candidate manifest](results/coco-test-candidate.json) to proceed directly to step 2. To regenerate the same selection, run the command below. The selector uses only the Python standard library and requires a new output path.

   ```powershell
   python reproducibility/ivano-03/scripts/select_coco_test.py data/processed reproducibility/ivano-03/results/coco-test-regenerated.json --per-class 2000 --seed 42
   ```

2. Download the selected images and prepare the 128 × 128 JPEGs. Raw and prepared images are stored under the ignored `data/raw/` directory. Reuse the same manifest and output directory to resume. Install the dependencies if they are missing from your Python environment.

   ```powershell
   python -m pip install requests Pillow
   python reproducibility/ivano-03/scripts/prepare_coco_test.py reproducibility/ivano-03/results/coco-test-candidate.json data/raw/coco-pilot
   ```

   The script downloads only the JPEGs listed in the manifest, with 16 workers by default. We chose this approach to reduce network transfer and local storage, since the [full COCO train2014 archive](https://github.com/cocodataset/cocodataset.github.io/blob/master/dataset/download.htm) alone is approximately 13 GB. Set `--workers` to change concurrency. It reuses existing JPEGs and resizes the selected files with the [pinned preprocessor](#preprocessor-provenance-and-reproduction-check).

   The standalone downloader `download_coco_pilot.py` uses the same `python -m pip install requests Pillow` command if those packages are missing. The shared `prepare_dataset.py` module requires Pillow (`python -m pip install Pillow`) and is imported by the preparation scripts.

   Download-only measurements on one connection with 16 workers: 100 new images took 25.63 s (15.98 MiB), and a run targeting 2,000 images took 291.89 s (296.81 MiB for 1,900 new images and 100 reused). Both runs finished with zero failures and retries. Times depend on network throughput, server response and cached files. Resize and overlap-check times are separate.

3. Check prepared JPEGs against the historical validation, training and test directories. The script uses only the Python standard library. Inspect the match counts in the JSON reports and investigate any matches before freezing the test set.

   ```powershell
   python reproducibility/ivano-03/scripts/check_coco_test_overlap.py data/raw/coco-pilot/images data/processed/vww_subset data/raw/ivano-03/overlap-reports
   ```

The candidate audit writes one folder per comparison (`candidate-vs-val`, `candidate-vs-train`, and `candidate-vs-test`) inside its timestamped run directory.

The prepared candidate set contains 4,000 JPEGs, with 2,000 per class. The combined audit covered all images for each method and found zero matching pairs by COCO ID, Flickr photo ID or SHA-256 against historical [validation](results/overlap/candidate-vs-val/coco-candidate-vs-val.json) (4,830 images, 5.65 s), [training](results/overlap/candidate-vs-train/coco-candidate-vs-train.json) (100,000 images, 73.63 s), and [test](results/overlap/candidate-vs-test/coco-candidate-vs-test.json) (4,000 images, 3.23 s). SHA-256 covers byte-identical copies after preprocessing.

With the command above, each run writes its reports under `data/raw/ivano-03/overlap-reports/<timestamp>/`, with one subdirectory per split comparison. The published reports are stored under `results/overlap/`. The report includes file counts and coverage per method. Each matching pair appears once, with the detecting methods listed in COCO, Flickr, SHA-256 order. Paths are relative to the repository root. The script warns about matches and incomplete ID coverage, then continues through all three splits. As a future extension, expand the exploratory perceptual checks using [pHash](https://github.com/aetilius/pHash) or [PDQ](https://github.com/meta/ThreatExchange/tree/main/pdq) to flag possible resized or recompressed copies. Validate the distance threshold on known duplicate and distinct pairs, then review flagged pairs before excluding them.

The overlap checks are separate from the model evaluation in IVANO-04.

## Experiment matrix

| Variant | Configuration | Role |
|---|---|---|
| Original FP32 | Original checkpoint and head computation | Reference recall |
| Uniform LUT | `[16, 16, 16, 16]` | Historical baseline and budget reference |
| Per-layer LUT | Choose the sample count L for each layer on validation | Compare recall under the same budget cap |

The archived `artifacts/lut_L16/manifest.json` records the uniform L=16 baseline and its conversion settings. Keep these settings across both LUT variants. Use spline-component tables, linear interpolation, asymmetric uint8 samples, FP16 scales and offsets, per-segment min/max, closed boundaries and a zero spline component outside the domain. Include the uniform tuple in the validation search. Select by person recall, breaking ties by higher person precision, then lower memory and lexicographic order. Report actual bytes and unused budget for each variant.

For all variants, apply softmax to the two output logits and use the probability of the `person` class (index 1). Predict `person` when `p_person >= 0.37709295749664307` and `no_person` otherwise. It was selected by maximizing F1 on historical validation (`EXP01_validation_threshold_analysis.json`). At that threshold, `EXP01_LUT8_frozen_threshold_test.json` records `L=16` and 1,664 true positives out of 2,000 positives for both FP32 and the uniform LUT. Historical person recall was therefore `1,664 / 2,000 = 83.2%` for both, with an observed loss of `83.2% − 83.2% = 0` percentage points. This historical test overlaps validation.

The objective is zero person-recall loss relative to FP32. Report observed recall differences in percentage points relative to both FP32 and the uniform LUT. Use validation for the initial IVANO-04 runs and for selecting the per-layer allocation. Once the evaluation code and configurations are fixed, evaluate all three variants on the frozen independent test set and report person recall, precision and F1.

Keep the historical checkpoint fixed for the primary comparison. The archived configuration `exp01_bs512_config.json` records KAN seed 42. The separate seed 42 in the candidate manifest determines which images are sampled. For the later ESP32-C3 phase, use 10 warm-up runs and 30 measured repetitions for the KAN head on precomputed features. Report the median and spread.

### Validation pilot plan

Use the same historical checkpoint, CNN features and fixed decision threshold for all validation runs. Start with FP32, the uniform `[16, 16, 16, 16]` LUT and the eight single-layer variations listed below. Each variation changes the samples per segment in one layer.

| Layer varied | L = 8 | L = 32 |
|---|---|---|
| 1 | `[8, 16, 16, 16]` | `[32, 16, 16, 16]` |
| 2 | `[16, 8, 16, 16]` | `[16, 32, 16, 16]` |
| 3 | `[16, 16, 8, 16]` | `[16, 16, 32, 16]` |
| 4 | `[16, 16, 16, 8]` | `[16, 16, 16, 32]` |

The first validation table includes the four above-budget L = 32 runs as diagnostics, with their negative margins. Eligibility for the shared-budget comparison requires at most 479,040 bytes.

Report person recall, person precision, actual persistent LUT bytes, remaining budget (`479,040 - actual bytes`), and recall differences versus FP32 and the uniform LUT in percentage points. Report the margin with its sign for every LUT configuration. A positive margin indicates spare capacity, zero indicates exact use of the cap, and a negative margin indicates excess storage. Use FP32 as the quality reference and mark its LUT storage and remaining LUT budget as not applicable. Share the commit and the first validation table on Trello. [Supervisor feedback](https://trello.com/c/JbWrkCvd)

To interpret the validation results, inspect the input activation distributions and the fraction outside the LUT domain for each layer. For selected connections, compare the original spline with its LUT approximations and inspect the absolute error where validation inputs occur.

### Compare eligible allocations on validation

After the first table, compare eligible per-layer allocations using the cap and the selection criteria above. Include the suggested equal-storage comparison between `[16, 16, 16, 16]` and `[14, 24, 16, 16]`, checking the actual bytes from both exports.

For LUT generation, use the layer loop in Alfredo's `c3-02/scripts/checkpoint_head.py` as a starting point. Pass the selected sample count for each layer to `build_lut_for_edges`. [Layer export loop](https://github.com/RodaRoller/esp32c3-kan-person-detection/blob/58af8bbbc9aea53aa4b2d6c34f3ac222566ec9f7/c3-02/scripts/checkpoint_head.py#L117-L129)

## Preliminary memory estimates

### Persistent LUT data for the KAN head

For each layer i, let:

- E_i = input width × output width, the number of connections.
- g = the number of intervals in the initial B-spline grid.
- d = the B-spline degree. Extending the grid adds d knots at each end.
- K = g + 2d, the number of segments in the extended grid. Its K + 1 knots are stored once per layer in this export.
- L_i = the number of samples per segment for every connection in layer i, including both endpoints. Adjacent segments store their shared endpoint separately.
- b_q, b_m, b_r and b_k = bytes per quantized sample, per quantization metadata value, per reconstruction coefficient and per knot, respectively.

The same checkpoint, grid and degree are used for both LUT variants. The allocation changes L_i across layers. All connections within a layer share that layer's L_i.

```text
Samples per connection = K × L_i
Sample bytes per layer = E_i × K × L_i × b_q
Quantization metadata bytes per layer = E_i × K × 2 × b_m
Reconstruction bytes per layer = E_i × 3 × b_r
Knot bytes per layer = (K + 1) × b_k

Layer bytes B_i = E_i × [K × (L_i × b_q + 2 × b_m) + 3 × b_r]
                  + (K + 1) × b_k
Head bytes B_head = Σ(i=1 to N) B_i, where N is the number of KAN layers
```

| Stored data | Scope | How inference uses it |
|---|---|---|
| Quantized samples (`q_table`) | One uint8 code per sampled input position, segment and connection | Each code represents a sampled output of the spline component. The kernel looks up the neighboring samples of the selected segment for linear interpolation. |
| Quantization metadata (`scale`, `y_min`) | One FP16 scale and one FP16 offset per segment and connection | The scale gives the value of one step between codes. The offset gives the value represented by code zero. Together they decode a code q as `y_min + scale × q`. |
| Reconstruction coefficients (`edge_base_scale`, `edge_spline_scale`, `edge_out_scale`) | Three FP32 coefficients per connection, shared by all its segments | They weight the base branch, the spline value recovered from the LUT, and the sum of both branches, respectively. |
| Extended grid knots (`knots`) | K + 1 FP32 input coordinates shared by the connections of each layer | They delimit the segments so the kernel can locate the input and apply the configured boundary policy. |

The contribution of a connection is `edge_out_scale × (edge_base_scale × base(x) + edge_spline_scale × spline_LUT(x))`. The formula counts the persistent runtime arrays in the C3-02 layout. Serialized artifact metadata and the compiled firmware are accounted for separately.

For the historical uniform baseline, g = 5 and d = 3 give K = 11 segments and 12 knots. L_i = 16 for all layers. Samples are uint8 (b_q = 1), scales and offsets are FP16 (b_m = 2), and reconstruction coefficients and knots are FP32 (b_r = b_k = 4).

```text
Samples per connection = 11 × 16 = 176
Bytes per connection = 11 × (16 × 1 + 2 × 2) + 3 × 4 = 232
Shared knot bytes per layer = 12 × 4 = 48
First layer = (64 × 24) × 232 + 48 = 356,400 bytes
```

| KAN layer | Connections | Persistent bytes at L=16 |
|---|---:|---:|
| 64 → 24 | 1,536 | 356,400 |
| 24 → 16 | 384 | 89,136 |
| 16 → 8 | 128 | 29,744 |
| 8 → 2 | 16 | 3,760 |
| **Total** | **2,064** | **479,040** |

Define **C_i**, the **byte cost of increasing L_i by one**, as `C_i = E_i × K × b_q`. The increment adds one sample to each of the K segments of each of the E_i connections, and each sample takes b_q bytes. The sizes of metadata, reconstruction coefficients and knots are fixed for this layout.

```text
Change in layer storage: ΔB_i = C_i × ΔL_i
Transfer factor from layer a to layer b: F_(a→b) = C_a / C_b
Maximum increase in layer b within the freed budget: ΔL_b = floor(r × F_(a→b))
```

Here r is the number of samples per segment removed from layer a. Round the increase down to a whole number of samples per segment (rounding up would exceed the freed budget). A fractional result leaves some bytes unused. Exact byte matching requires an integer result and a supported L in layer b. For example, the first layer costs 16,896 bytes per increment and the second costs 4,224. Reducing L by two in the first layer frees 33,792 bytes, enough to increase L by eight in the second. The allocations [16, 16, 16, 16] and [14, 24, 16, 16] therefore have the same estimated storage. The supervisor suggested this pair for a comparison at equal storage. Verify both exported sizes before the comparison.

The cap for the persistent LUT arrays and metadata of the KAN head is 479,040 bytes, the size of the historical uniform allocation. Confirm array sizes against each export and measure application Flash separately from the linker map and build report. [C3-02 memory accounting](https://trello.com/c/jiCcKrlI)

### Estimate and verify runtime RAM

Start with the KAN head on precomputed features, with one inference in flight. For each buffer, record its capacity, element size, allocation location and lifetime. Estimate peak working memory by counting the buffers and scratch space that must coexist at each stage. Count reserved capacity, including unused slots, and count reused memory once.

Use the two reusable FP32 buffers from Alfredo's C3-02 r2 contract (commit `17db9a9c`). Both hold 64 values so either buffer can serve as input or output with the same capacity. Each layer reads from one and writes to the other. Once a layer completes, its input buffer can be reused.

| Layer | Reads | Writes |
|---|---|---|
| 64 → 24 | A (64 values) | B (24 values) |
| 24 → 16 | B (24 values) | A (16 values) |
| 16 → 8 | A (16 values) | B (8 values) |
| 8 → 2 | B (8 values) | A (2 values) |

The initial activation reservation is `(64 + 64) × 4 = 512 B`. Buffer B holds at most 24 values in this schedule. If the kernel supports different buffer capacities, using `(64 + 24) × 4 = 352 B` is a possible optimization. [C3-02 contract](https://trello.com/c/jiCcKrlI)

Inspect the C++ kernel for scratch buffers and copies of LUT data. Use the build report and linker map to verify static RAM and where LUT arrays are placed. On ESP32-C3, measure minimum free heap and per-task stack headroom during startup and representative inference runs. Count the activation buffers once when accounting for static RAM, stack or heap. The initial estimate covers the KAN head on precomputed features. The full image-to-prediction pipeline would require a separate RAM estimate. [Espressif RAM measurement guide](https://docs.espressif.com/projects/esp-idf/en/stable/esp32c3/api-guides/performance/ram-usage.html)
