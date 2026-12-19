# IVANO-04 LUT allocation selection

This stage extends the [validation pilot](../ivano-04/README.md) with a reproducible search for the number of LUT samples per segment in each of the four KAN layers. The [IVANO-03 protocol](../ivano-03/README.md) describes the checkpoint, validation data and memory accounting.

## Candidates and budget

Each layer can use 8, 16 or 32 samples per segment. Of the 81 possible allocations, 41 fit within 479,040 B, including the uniform allocation `[16, 16, 16, 16]`. The budget covers the persistent arrays of the KAN head, including LUT samples, knots, scales, offsets and reconstruction coefficients.

The comparison uses Giovanni Napolitano’s historical `kan_person_detector_best.pt` checkpoint, verified in the [IVANO-03 protocol](../ivano-03/README.md#checkpoint-and-scope). All runs use the pilot preprocessing, the same 4,830 validation images and the fixed decision rule `p(person) >= 0.37709295749664307`. FP32 is the quality reference. The allocation `[14, 24, 16, 16]` serves as an equal-storage control alongside the 41 ranked candidates.

## Selection rule

Rank eligible allocations by higher person recall, then higher person precision, then fewer bytes, then ascending lexicographic order of the four sample counts. Use the measured values at full precision for ranking.

## Configure the selection

The [selection plan](configs/selection.yaml) is based on the pilot plan. It defines the validation path, batch size, decision threshold, LUT budget and `sample_counts` under `base`. Its explicit runs set the references and the equal-storage control. The search grid covers the single-layer variations from the pilot. Pass `--config` to use another selection YAML with its own base settings.

- `reference` defaults to `false`. Set it to `true` to compare each run against that reference. The CSV adds `recall_delta_vs_<name>_pp` and `precision_delta_vs_<name>_pp` for differences in percentage points, `logit_mae_vs_<name>` for the mean absolute difference across both logits and all validation images, and `changed_predictions_vs_<name>` for the number of images whose predicted class differs at the fixed threshold.
- `ranked` defaults to `true`. Set it to `false` for runs that should appear with an empty rank. The uniform LUT participates in the ranking and supplies a reference. FP32 supplies a reference, while the equal-storage control appears as an unranked run.
- An explicit LUT run that fits the budget takes precedence over a generated run with the same allocation. An explicit allocation outside the grid is added if it fits the budget. The selector checks the cost before adding either kind of LUT run to the evaluation plan. Above-budget grid entries appear in the candidate CSV with `eligible: false`.

## Run the selection

Run the commands from the repository root with the dependencies described in the [pilot README](../ivano-04/README.md).

The selector creates a new subdirectory under `--output-dir` using the Unix timestamp in milliseconds and prints its path. This applies to both the dry run and the full evaluation.

Both modes validate the YAML, threshold, budgets, candidate and reference rules, and validation paths before creating a run folder. The selector and evaluator share the same validation rules for the plan, runs and input paths. The selector checks any supplied checkpoint and LUT-KAN paths. The dry run only needs Python and PyYAML and can omit those two paths. It writes the 81 search candidates and the equal-storage control to CSV before evaluating any images. Its `eligible` column indicates whether a row fits the memory budget.

```powershell
python reproducibility/ivano-04-selection/scripts/select_allocation.py --dry-run --output-dir data/raw/ivano-04-selection/dry-run
```

Replace the example paths below with the location of your extracted archive and your local LUT-KAN checkout. See the [checkpoint provenance](../ivano-03/README.md#checkpoint-and-scope) and the [LUT-KAN revision used in the pilot](../ivano-04/README.md#uniform-lut-validation).

```powershell
$archive = 'C:/path/to/extracted/KAN_Thesis_Code_FINAL'
$checkpoint = Join-Path $archive 'artifacts/checkpoint/kan_person_detector_best.pt'
$lutKan = 'C:/path/to/lut-kan'
```

Evaluate the 41 eligible candidates and FP32 and the equal-storage control in a shared pass over the validation images.

```powershell
python reproducibility/ivano-04-selection/scripts/select_allocation.py --checkpoint $checkpoint --lut-kan $lutKan --output-dir data/raw/ivano-04-selection/run
```

- `validation-candidates.csv` lists the estimated persistent bytes, budget margin and eligibility for each allocation. The selector and evaluator use the same [layer dimensions](../ivano-04/scripts/validation_plan.py). The estimate uses 11 segments per connection, one byte per sample, two FP16 quantization values per segment, three FP32 reconstruction coefficients per connection and 12 FP32 knots per layer. [Memory formula](../ivano-03/README.md#persistent-lut-data-for-the-kan-head)
- `validation-plan.yaml` contains the configurations passed to the pilot evaluator with the same validation settings.
- `evaluation/` contains the evaluator's CSV, per-run JSON reports and prediction checks. The selector checks the measured persistent bytes against the estimate. The prediction log records the images that change class and their scores for each configured reference.
- `validation-selection.csv` contains the 41 ranked candidates, followed by FP32 and the equal-storage control with an empty rank. It includes recall, precision, measured bytes, signed budget margin and the configured recall, precision and image-level comparisons.
- `selected-allocation.json` contains the evaluation metrics and configured comparisons for rank 1.

Use the frozen independent test set after the code and configurations have been fixed and the test stage has been agreed.

## Validation result

The selector ranked `[8, 8, 16, 16]` first on the 4,830 validation images. It used 310,080 B, leaving 168,960 B of the 479,040 B budget. Person recall was 83.271%, matching FP32 and the uniform LUT, with a difference of 0 percentage points in both comparisons.

Person precision was 80.601%, compared with 80.569% for both references. The selected allocation removed one false positive relative to the uniform LUT and preserved all 2,011 true positives. Four candidates tied on recall and precision, and the selected allocation used the fewest bytes among them.

[Full ranking CSV](results/validation-selection.csv) · [Selected allocation report](results/selected-allocation.json)

## Validation artifacts

The saved reports come from the same validation run as the ranking.

- [Executed YAML plan](results/validation-plan.yaml) records the exact validation settings and the 43 evaluated runs.
- [Per-run JSON reports](results/evaluation/) record the confusion matrix and quality metrics for each run. The LUT reports also include the measured bytes for each layer and the memory margin.
- [Prediction checks](results/evaluation/prediction-checks.txt) lists the images whose predicted class changed and their scores against FP32 and the uniform LUT. It is the generated `prediction-checks.log` stored with a `.txt` extension, following the [pilot example](../ivano-04/results/validation-pilot/prediction-checks.txt).