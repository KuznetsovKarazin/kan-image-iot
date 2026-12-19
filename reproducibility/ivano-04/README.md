# IVANO-04 validation pilot

Evaluate the historical checkpoint on the 4,830 validation images documented in the [IVANO-03 protocol](../ivano-03/README.md).

The [LUT allocation selection](../ivano-04-selection/README.md) continues IVANO-04 after the pilot.

From the repository root, install the project dependencies if needed. The checkpoint was built with PyKAN 0.2.8.

```powershell
python -m pip install -r requirements.txt "pykan==0.2.8"
```

This pilot uses Giovanni Napolitano's historical `KAN_Thesis_Code_FINAL.rar` archive. The IVANO-03 protocol documents how to obtain the archive and verify the checkpoint. Set `$archive` to the root of the extracted archive, which contains `artifacts/` and `SHA256SUMS.txt`, and run the evaluation. [IVANO-03 checkpoint and scope](../ivano-03/README.md#checkpoint-and-scope)

```powershell
$archive = 'C:/path/to/extracted/KAN_Thesis_Code_FINAL'
$checkpoint = Join-Path $archive 'artifacts/checkpoint/kan_person_detector_best.pt'
python reproducibility/ivano-04/scripts/evaluate_validation.py --checkpoint $checkpoint --validation data/processed/vww_subset/val --output reproducibility/ivano-04/results/fp32-validation.json
```

The script restores the model with a strict state-dict load and uses the resize and normalization defined in Giovanni Napolitano's archived notebook. It applies the fixed person-probability threshold of 0.37709295749664307. The JSON reports person recall, person precision and a confusion matrix with true classes as rows and predicted classes as columns in the order no_person, person.

The local FP32 validation run on all 4,830 images yielded 83.27% person recall and 80.57% person precision at the fixed threshold. The confusion matrix matched the `best_f1` result in the archived `results/EXP01_validation_threshold_analysis.json` at the same threshold. [FP32 validation report](results/fp32-validation.json)

## Historical uniform LUT artifacts

The extracted `KAN_Thesis_Code_FINAL` archive contains one uniform LUT file per KAN layer under `artifacts/lut_L16/`. The `manifest.json` in the same directory records the configuration and size of each layer. Each layer uses 16 samples per segment, asymmetric uint8 quantization and FP16 scales and offsets. The archive manifest reports 479,040 bytes for the persistent arrays. The four compressed NPZ files occupy 328,260 bytes on disk.

Before using these LUTs, we computed the SHA-256 of all four NPZ files and `manifest.json` and compared them with the entries in the archive's `SHA256SUMS.txt`. All five hashes matched. To repeat the check, use the `$archive` path defined above.

```powershell
$entries = @(Get-Content (Join-Path $archive 'SHA256SUMS.txt') | Where-Object { $_ -match '\s+artifacts/lut_L16/' })
if ($entries.Count -ne 5) { throw 'Expected four LUT entries and one manifest entry' }

foreach ($entry in $entries) {
    $expected, $relativePath = $entry -split '\s+', 2
    $relativePath = $relativePath.Trim()
    $actual = (Get-FileHash -Algorithm SHA256 -LiteralPath (Join-Path $archive $relativePath)).Hash
    if ($actual -ne $expected) { throw "SHA-256 mismatch for $relativePath" }
    "OK $relativePath"
}
```

## Uniform LUT validation

Use the LUT-KAN checkout at commit `004139787a0fa623386ec071383b3b4ae350334f`, as in Giovanni Napolitano's archived notebook. Install the Numba backend dependency if needed.

```powershell
python -m pip install "numba==0.68.1"
```

Set `$lutKan` to the local LUT-KAN checkout and use `$archive` and `$checkpoint` from the first section. The command evaluates FP32 and the archived uniform LUT on the same CNN feature vectors and writes a JSON report for each.

```powershell
$lutKan = 'C:/path/to/lut-kan'
$lutDir = Join-Path $archive 'artifacts/lut_L16'

python reproducibility/ivano-04/scripts/evaluate_validation.py --checkpoint $checkpoint --validation data/processed/vww_subset/val --output data/raw/ivano-04/fp32-validation.json --lut-kan $lutKan --lut-dir $lutDir --lut-output data/raw/ivano-04/lut-uniform-validation.json
```

The script imports the image classifier through `models.kan_model`, following Alfredo's checkpoint loader, and uses the `src` package for LUT-KAN. The LUT inference sequence follows cell 81 of the archived notebook. It uses `load_lut_npz`, `pack_dense_layer` and `forward_dense_numba` for the four archived layers. The LUT report counts persistent bytes from the loaded artifacts with `artifact_memory_bytes` and reports the margin against the 479,040-byte cap.

The archived uniform LUT and FP32 yielded the same confusion matrix on validation. [Archived uniform LUT validation report](results/lut-uniform-validation.json)

## Regenerate LUTs from the checkpoint

Use `--lut-samples` followed by four integers in layer order to build the LUTs in memory. Start with `16 16 16 16` to reproduce the archived uniform configuration. Each layer calls `build_lut_for_edges` with its own sample count and the historical conversion settings. [Layer loop in Alfredo's checkpoint_head.py](https://github.com/RodaRoller/esp32c3-kan-person-detection/blob/58af8bbbc9aea53aa4b2d6c34f3ac222566ec9f7/c3-02/scripts/checkpoint_head.py#L117-L129)

With `$checkpoint` and `$lutKan` set as above, run:

```powershell
python reproducibility/ivano-04/scripts/evaluate_validation.py --checkpoint $checkpoint --validation data/processed/vww_subset/val --output data/raw/ivano-04/fp32-validation-rebuilt.json --lut-kan $lutKan --lut-samples 16 16 16 16 --lut-output data/raw/ivano-04/lut-uniform-rebuilt.json
```

For a single-layer variation, change only its corresponding value and use different output paths. For example, `--lut-samples 8 16 16 16` changes the first layer. The report records the requested allocation, the conversion settings, actual persistent LUT bytes and the signed margin. Recall relative to FP32 is computed in the same run. Run the YAML pilot below to report recall differences against the uniform LUT in the same execution.

## Run the validation pilot

The [pilot plan](configs/validation-pilot.yaml) defines the shared validation settings in `base` and lists the FP32 baseline, uniform LUT, equal-budget allocation and eight single-layer variations under `runs`. Each LUT run specifies four sample counts in layer order. Install PyYAML if it is missing from the environment.

```powershell
python -m pip install PyYAML
```

With `$checkpoint` and `$lutKan` set as above, run:

```powershell
python reproducibility/ivano-04/scripts/evaluate_validation.py --checkpoint $checkpoint --lut-kan $lutKan --config reproducibility/ivano-04/configs/validation-pilot.yaml --output-dir data/raw/ivano-04/validation-pilot
```

The evaluator reads each batch once and reuses the CNN features across the FP32 head and all LUT runs. It writes one JSON report per run and `validation-results.csv` with recall differences in percentage points relative to both references. The CSV stores recall and precision as fractions from 0 to 1. Its memory margin is the LUT cap minus actual persistent bytes. A negative margin identifies an above-budget diagnostic run. The same layer and sample count reuse the same prepared LUT throughout the pilot.

### Equal-budget comparison

The `[14,24,16,16]` allocation shifts 33,792 B from the first layer to the second. Both allocations use exactly 479,040 B of persistent LUT data and have a budget margin of 0 B.

On the 4,830 validation images, both allocations achieved 83.271% person recall and 80.569% person precision. Their confusion matrices matched (1,930 true negatives, 485 false positives, 404 false negatives and 2,011 true positives), and every image kept the same predicted class. Redistributing samples changed the logits (MAE 0.000159 vs. the uniform LUT) while preserving the observed classification results at the same memory cost. [Uniform LUT report](results/validation-pilot/lut_uniform.json) · [Equal-budget report](results/validation-pilot/lut_equal_budget.json)

### Validation pilot results

All eleven runs used the same checkpoint, CNN features and fixed threshold on 4,830 validation images. Negative margins identify diagnostic runs above the 479,040 B cap. Recall differences are in percentage points (pp).

| Run | L per layer | Person recall | Person precision | Actual LUT bytes | Margin (B) | Recall vs. FP32 (pp) | Recall vs. uniform (pp) |
|---|---|---:|---:|---:|---:|---:|---:|
| [FP32](results/validation-pilot/fp32.json) | N/A | 83.271% | 80.569% | N/A | N/A | 0 | 0 |
| [Uniform LUT](results/validation-pilot/lut_uniform.json) | `[16, 16, 16, 16]` | 83.271% | 80.569% | 479,040 | 0 | 0 | 0 |
| [Equal-budget LUT](results/validation-pilot/lut_equal_budget.json) | `[14, 24, 16, 16]` | 83.271% | 80.569% | 479,040 | 0 | 0 | 0 |
| [Layer 1 L=8](results/validation-pilot/layer1_l8.json) | `[8, 16, 16, 16]` | 83.230% | 80.593% | 343,872 | +135,168 | -0.0414 | -0.0414 |
| [Layer 1 L=32](results/validation-pilot/layer1_l32.json) | `[32, 16, 16, 16]` | 83.271% | 80.569% | 749,376 | -270,336 | 0 | 0 |
| [Layer 2 L=8](results/validation-pilot/layer2_l8.json) | `[16, 8, 16, 16]` | 83.271% | 80.569% | 445,248 | +33,792 | 0 | 0 |
| [Layer 2 L=32](results/validation-pilot/layer2_l32.json) | `[16, 32, 16, 16]` | 83.271% | 80.569% | 546,624 | -67,584 | 0 | 0 |
| [Layer 3 L=8](results/validation-pilot/layer3_l8.json) | `[16, 16, 8, 16]` | 83.271% | 80.569% | 467,776 | +11,264 | 0 | 0 |
| [Layer 3 L=32](results/validation-pilot/layer3_l32.json) | `[16, 16, 32, 16]` | 83.271% | 80.569% | 501,568 | -22,528 | 0 | 0 |
| [Layer 4 L=8](results/validation-pilot/layer4_l8.json) | `[16, 16, 16, 8]` | 83.271% | 80.569% | 477,632 | +1,408 | 0 | 0 |
| [Layer 4 L=32](results/validation-pilot/layer4_l32.json) | `[16, 16, 16, 32]` | 83.271% | 80.569% | 481,856 | -2,816 | 0 | 0 |

[Validation results CSV](results/validation-pilot/validation-results.csv)

### Prediction checks

At the fixed threshold, all tested configurations except `[8,16,16,16]` matched the person recall of the uniform LUT. That variation reduced recall by 0.0414 percentage points. The precision difference, logit MAE and number of changed predictions distinguish changes in scores from changes in classification. Logit MAE is the mean absolute difference from the uniform LUT across both output scores and all images, before softmax. The eight single-layer variations and the equal-budget allocation changed the scores. `[8,16,16,16]` had the largest difference (MAE 0.000592) and was the only one to change predicted classes. [Prediction-check log](results/validation-pilot/prediction-checks.txt)

### Validation scope

For the uniform LUT, 8 of 4,830 validation images had a person probability within 0.001 of the fixed threshold. A larger independent evaluation set could provide a more precise estimate of small recall differences between configurations. The first independent test is planned on the frozen COCO/VWW manifest once the evaluation code and configurations are fixed. [Prediction-check log](results/validation-pilot/prediction-checks.txt)

### Recall and memory

`[16,8,16,16]` saved 33,792 B and preserved every prediction of the uniform LUT on validation. `[8,16,16,16]` saved 135,168 B. It produced one fewer false positive and one additional false negative, decreasing recall by 0.0414 percentage points and increasing precision by 0.0245 percentage points.

`[32,16,16,16]` used the most memory (749,376 B) because it adds samples to the first layer, which has 1,536 connections. Its predicted classes matched the uniform LUT on validation.
