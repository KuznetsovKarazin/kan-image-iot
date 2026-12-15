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
