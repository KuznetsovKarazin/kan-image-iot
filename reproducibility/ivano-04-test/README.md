# IVANO-04 independent test

The [test plan](configs/independent-test.yaml) evaluates FP32, uniform LUTs at `L=16` and `L=8`, and the allocation `[8, 8, 16, 16]` selected on [validation](../ivano-04-selection/README.md). It uses the same checkpoint, preprocessing and decision threshold as the pilot. Commit the evaluation code and plan before running the independent test. Report the results for all four runs and keep the validation-selected allocation fixed.

## Prepare the frozen test set

Use the [IVANO-03 manifest](../ivano-03/results/coco-test-candidate.json), frozen at commit `8978ffac`. It lists 4,000 images with 2,000 per class. Its SHA-256 with LF line endings is `1ccb7b6d750ab2383a80e6c466bac50ed8084abb4fc7a5fe3f9a7ef95c0e4126`. Use the prepared files under `data/raw/coco-pilot/images`. The [IVANO-03 preparation instructions](../ivano-03/README.md#prepare-and-check-the-candidate-test-set) show how to prepare and verify those files from the manifest.

## Run the evaluation

From the repository root, use the same dependencies as for the pilot and follow its instructions to [set the checkpoint path](../ivano-04/README.md#ivano-04-validation-pilot) and [set the LUT-KAN checkout path](../ivano-04/README.md#uniform-lut-validation). Use a dedicated test output directory.

```powershell
python reproducibility/ivano-04/scripts/evaluate_validation.py --checkpoint $checkpoint --lut-kan $lutKan --config reproducibility/ivano-04-test/configs/independent-test.yaml --output-dir data/raw/ivano-04-test --prediction-references fp32 lut_uniform_l16
```

- `test-results.csv` reports person recall, precision, F1 and false positives, persistent LUT bytes, budget margin and recall differences against FP32 and the uniform `L=16` LUT in percentage points. It also reports logit MAE and changed predictions against both references.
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

### Quality and memory figures

The square marks the uniform `L=16` reference, the diamond marks the selected allocation, and the blue circle marks the uniform `L=8` configuration. The dashed FP32 line gives the reference metric. The horizontal axis shows persistent LUT data in decimal kB (1 kB = 1,000 B). The vertical axes are zoomed to show the observed differences.

- [Person recall vs. memory](figures/person_recall-vs-memory.png)
- [Person precision vs. memory](figures/person_precision-vs-memory.png)
- [Person F1 vs. memory](figures/person_f1-vs-memory.png)
- [False positives vs. memory](figures/false_positives-vs-memory.png)

The figures use the independent test on 4,000 images. From the repository root, regenerate the four PNGs with Matplotlib using the saved evaluation CSV.

```powershell
python reproducibility/ivano-04-test/scripts/plot_quality_memory.py `
  --csv reproducibility/ivano-04-test/results/test-results.csv `
  --output-dir reproducibility/ivano-04-test/figures `
  --highlight lut_uniform_l8 o 75 '#4681B5' `
  --highlight lut_uniform_l16 s 120 '#915015' `
  --highlight lut_selected D 120 '#087A62'
```

- `--csv` selects the evaluation table and `--output-dir` sets where the figures are written. The CSV supplies recall, precision, F1, false positives and LUT bytes.
- Repeat `--highlight RUN [MARKER] [SIZE] [COLOR]` to highlight runs by their CSV names. The example uses a circle (`o`), a square (`s`) and a diamond (`D`). Size is in points squared. [Matplotlib markers](https://matplotlib.org/stable/api/markers_api.html)
- Add `--pdf` to also write vector PDF copies.

The same command works with other evaluation CSVs produced by the updated pipeline. Update the CSV path, choose a separate output directory, and use run names from the new CSV for any highlights.

The same script also generated validation plots for [recall](../ivano-04-selection/figures/person_recall-vs-memory.png), [precision](../ivano-04-selection/figures/person_precision-vs-memory.png), [F1](../ivano-04-selection/figures/person_f1-vs-memory.png) and [false positives](../ivano-04-selection/figures/false_positives-vs-memory.png). The [selection CSV](../ivano-04-selection/results/validation-selection.csv) includes all 41 ranked LUT allocations, the equal-storage control and FP32.

### Prediction changes

The [prediction log](results/prediction-checks.txt) is the generated log saved with a `.txt` extension. It compares each run against FP32 and the uniform `L=16` LUT. For each changed decision, it records the true class, the two predicted classes and the corresponding `person` probabilities. Image indices start at 1 and follow the order in which the evaluation loader reads the test set. The table maps those indices to COCO IDs and summarizes the changes relative to FP32.

| Log index | COCO ID | True class | Change relative to FP32 |
|---:|---:|---|---|
| 168 | 70910 | `no_person` | The selected LUT changes `person` to `no_person`, correcting a false positive. |
| 2716 | 311092 | `person` | The uniform `L=8` LUT and the selected LUT change `person` to `no_person`, creating a false negative. |
| 3892 | 497032 | `person` | All three LUTs change `no_person` to `person`, correcting a false negative. |

The selected LUT gains one true positive and loses one relative to FP32, leaving recall unchanged. The additional correction of one false positive raises precision.

### Statistical uncertainty

The selected LUT detected 1,670 of the 2,000 `person` images, giving a recall of 83.50% and a 95% Wilson confidence interval of [81.81%, 85.06%]. The interval describes sampling uncertainty in the recall of this configuration for comparable images, under the assumption of independent observations. [Wilson interval, NIST](https://itl.nist.gov/div898/handbook/prc/section2/prc241.htm)

The paired comparison counts the images on which the selected LUT and each reference disagree. A gain is a `person` image detected only by the selected LUT. A loss is a `person` image detected only by the reference. All runs used the same images and threshold. The comparison with `L=8` was reconstructed by matching both sets of changes relative to FP32 by image index. [Prediction log](results/prediction-checks.txt)

The paired 95% bootstrap intervals use 10,000 resamples of the 2,000 paired `person` outcomes, with seed `20261107`. Each resample preserves the pairing between predictions. The reported endpoints are the 2.5th and 97.5th percentiles of the resampled recall differences. [Upstream bootstrap implementation](https://github.com/KuznetsovKarazin/kan-image-iot/blob/588a398fbd39e8521dbaa9b94e474140a4409495/experiments/micro_fidelity/run_images.py)

| Reference | Person detections gained | Person detections lost | Recall difference (pp) | Paired 95% bootstrap interval (pp) | False-positive difference |
|---|---:|---:|---:|---:|---:|
| FP32 | 1 | 1 | 0.00 | [-0.15, 0.15] | -1 |
| Uniform LUT `L=16` | 0 | 1 | -0.05 | [-0.15, 0.00] | -1 |
| Uniform LUT `L=8` | 0 | 0 | 0.00 | [0.00, 0.00] | -1 |

To reproduce the intervals, run [`bootstrap_recall.py`](scripts/bootstrap_recall.py) from the repository root with NumPy installed. Pass the gains and losses from the table. The script resamples the paired outcomes as three counts (loss, agreement, gain) using NumPy's multinomial sampler. The optional flag `--seed` sets the nonnegative integer passed to `numpy.random.default_rng()`. It defaults to `20261107`, the seed used for the table. The commands below print the intervals against FP32, `L=16` and `L=8`, in that order.

```powershell
python reproducibility/ivano-04-test/scripts/bootstrap_recall.py --gained 1 --lost 1
python reproducibility/ivano-04-test/scripts/bootstrap_recall.py --gained 0 --lost 1
python reproducibility/ivano-04-test/scripts/bootstrap_recall.py --gained 0 --lost 0
```

The intervals reflect the differences observed in this test set. Resampling cannot generate a type of disagreement that was absent from the sample. In particular, the interval against `L=8` collapses to zero because both LUTs detected exactly the same `person` images. Evidence for equivalence on new data remains limited.

The selected allocation saved 168,960 B of persistent LUT storage relative to the uniform `L=16` LUT, with one fewer person detected on this test. Relative to the uniform `L=8` LUT, it corrected one false positive at a cost of 12,672 additional bytes.
