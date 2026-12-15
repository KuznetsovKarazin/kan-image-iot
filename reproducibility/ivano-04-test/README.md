# IVANO-04 independent test

The [test plan](configs/independent-test.yaml) evaluates FP32, uniform LUTs at `L=16` and `L=8`, and the allocation `[8, 8, 16, 16]` selected on [validation](../ivano-04-selection/README.md). It uses the same checkpoint, preprocessing and decision threshold as the pilot. Commit the evaluation code and plan before running the independent test. Report the results for all four runs and keep the validation-selected allocation fixed.

## Prepare the frozen test set

Use the [IVANO-03 manifest](../ivano-03/results/coco-test-candidate.json), frozen at commit `8978ffac`. It lists 4,000 images with 2,000 per class. Its SHA-256 with LF line endings is `1ccb7b6d750ab2383a80e6c466bac50ed8084abb4fc7a5fe3f9a7ef95c0e4126`. Use the prepared files under `data/raw/coco-pilot/images`. The [IVANO-03 preparation instructions](../ivano-03/README.md#prepare-and-check-the-candidate-test-set) show how to prepare and verify those files from the manifest.

## Run the evaluation

From the repository root, use the same dependencies as for the pilot and follow its instructions to [set the checkpoint path](../ivano-04/README.md#ivano-04-validation-pilot) and [set the LUT-KAN checkout path](../ivano-04/README.md#uniform-lut-validation). Use a dedicated test output directory.

```powershell
python reproducibility/ivano-04/scripts/evaluate_validation.py --checkpoint $checkpoint --lut-kan $lutKan --config reproducibility/ivano-04-test/configs/independent-test.yaml --output-dir data/raw/ivano-04-test --prediction-references fp32 lut_uniform_l16
```

- `test-results.csv` reports person recall, precision and F1, persistent LUT bytes, budget margin and recall differences against FP32 and the uniform `L=16` LUT in percentage points. It also reports logit MAE and changed predictions against both references.
- The four JSON reports record each run's metrics and confusion matrix. Matrix rows are true classes and columns are predicted classes, both ordered `no_person`, `person`.
- `prediction-checks.log` records which images change class relative to the references, using the test loader's image order.

Keep the test artifacts separate from the validation tables.

## Independent test results

The four runs were evaluated on the frozen 4,000-image test set using the [evaluation code and plan fixed before the run](https://github.com/ivano777/kan-image-iot/commit/c1a3955fe562f4c56ff36d26fef313c6d2259a19). The decision threshold was `0.37709295749664307`. The allocation `[8, 8, 16, 16]` was selected on validation. See the [selection report](../ivano-04-selection/README.md), under **Validation result**.

| Configuration | Person recall | Person precision | Person F1 | LUT bytes | Remaining budget (B) | Recall vs. FP32 (pp) | Recall vs. uniform L=16 (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|
| [FP32](results/fp32.json) | 83.50% | 79.752% | 81.583% | N/A | N/A | 0.00 | -0.05 |
| [Uniform LUT `[16, 16, 16, 16]`](results/lut_uniform_l16.json) | 83.55% | 79.761% | 81.612% | 479,040 | 0 | +0.05 | 0.00 |
| [Uniform LUT `[8, 8, 8, 8]`](results/lut_uniform_l8.json) | 83.50% | 79.752% | 81.583% | 297,408 | 181,632 | 0.00 | -0.05 |
| [Selected LUT `[8, 8, 16, 16]`](results/lut_selected.json) | 83.50% | 79.790% | 81.603% | 310,080 | 168,960 | 0.00 | -0.05 |

Memory values count the persistent arrays of the LUT head. The confusion matrices are shown below as counts, with `person` as the positive class.

| Configuration | True negatives | False positives | False negatives | True positives |
|---|---:|---:|---:|---:|
| FP32 | 1,576 | 424 | 330 | 1,670 |
| Uniform LUT `[16, 16, 16, 16]` | 1,576 | 424 | 329 | 1,671 |
| Uniform LUT `[8, 8, 8, 8]` | 1,576 | 424 | 330 | 1,670 |
| Selected LUT `[8, 8, 16, 16]` | 1,577 | 423 | 330 | 1,670 |

The selected allocation matched the recall of FP32 and the uniform `L=8` LUT. Compared with `L=8`, it removed one false positive and used 12,672 B more. Compared with the uniform `L=16` LUT, it saved 168,960 B (35.27%) and identified one fewer person, a recall difference of −0.05 percentage points. The uniform `L=16` LUT had the highest F1 on this test. The allocation chosen on validation remains `[8, 8, 16, 16]`.

The [generated CSV](results/test-results.csv) contains the full metrics and comparisons.

### Prediction changes

The [prediction log](results/prediction-checks.txt) is the generated log saved with a `.txt` extension. It compares each run against FP32 and the uniform `L=16` LUT. For each changed decision, it records the true class, the two predicted classes and the corresponding `person` probabilities. Image indices start at 1 and follow the order in which the evaluation loader reads the test set. The table maps those indices to COCO IDs and summarizes the changes relative to FP32.

| Log index | COCO ID | True class | Change relative to FP32 |
|---:|---:|---|---|
| 168 | 70910 | `no_person` | The selected LUT changes `person` to `no_person`, correcting a false positive. |
| 2716 | 311092 | `person` | The uniform `L=8` LUT and the selected LUT change `person` to `no_person`, creating a false negative. |
| 3892 | 497032 | `person` | All three LUTs change `no_person` to `person`, correcting a false negative. |

The selected LUT gains one true positive and loses one relative to FP32, leaving recall unchanged. The additional correction of one false positive raises precision.
