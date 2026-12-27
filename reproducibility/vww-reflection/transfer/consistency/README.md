# Single-pass consistency controls

[Transfer protocol](../PROTOCOL.md) · [Paired counts](results/metrics.csv) · [Method means](results/summary.csv) · [Contrasts](results/contrasts.csv) · [Fit diagnostics](scores/fit.json)

This experiment asks whether a training penalty can reduce sensitivity to reflection without a second inference pass. Both members of each comparison see exactly the same images and reflections during adaptation. This isolates the incremental effect of a squared logit penalty over paired supervised augmentation. The baseline uses paired augmentation as well. The comparison does not reconstruct the original training procedure or directly implement a feature-alignment method from the literature.

## Training interventions

All source networks come from Vitalii Kosolapov's [VWW-KOS-01 checkpoints](https://github.com/LATVIK/kan-image-iot/releases/tag/vww-kos-01-weights). No original or adapted checkpoint files are redistributed in this directory. The private fit directory is needed only for a new pixel replay. We used the same two disjoint COCO training subsets A and B as in the paired training experiment. Their union has 2,048 images, 1,024 of each class. Each contributed its original view and horizontal reflection. No adaptation used validation images, test images or Wake Vision data. The source networks were trained on the earlier COCO training partition and were selected using COCO validation.

Let z and zR be the binary logits for an image and its reflection. For a two-class output, the binary logit equals the person logit minus the other logit. Both training interventions minimize the average binary cross-entropy over 2N views plus λ times the mean of (z − zR)² over N image pairs.

* **Frozen features.** For each of the six source checkpoints, freeze the extractor including its projection in evaluation mode and replace the entire classifier by a binary logistic model. The projected vector has 32 components for H1 and 64 for H3. A model identifier such as H3_KAN identifies the source of the features only. The new readout is linear in all six cases. Add 0.0005 times the squared Euclidean norm of the coefficients, leaving the intercept unpenalized. Optimize in float64 using BFGS from zero. The gradient infinity norm must be below 10⁻⁷. The 24 fits comprise six sources and λ in {0, 0.01, 0.1, 1}. The two sensitivity penalties do not select an operating point.
* **End-to-end fine-tuning.** Start both runs at the same archived H3–MLP seed 42. Update all 98,563 parameters, including BatchNorm affine weights, with dropout disabled and BatchNorm running statistics fixed. Use both views of each of 32 images per batch, three epochs, shuffle seed 42, AdamW with constant learning rate 0.0001 and weight decay 0.00001, and gradient norm clipping at one. Use the final epoch for λ = 0 and λ = 0.1. The log checks initial tensor values, frozen buffers, per-epoch image order and final weights. The epoch values of BCE and MSE are averages during training. Evaluation rows marked train use the final model in evaluation mode.

We applied the original preprocessing and PyTorch CPU FP32 networks, with channels-last memory layout and evaluation batches of 64. COCO evaluation and fine-tuning used two threads, and Wake Vision evaluation used one. Binary logits were converted to probabilities in float64. The COCO manifests are checked against the earlier inputs. The external adapter verifies the manifest and each RGB digest. The [screening analysis](../SAMPLE.md) defines a second external subset that excludes flagged source overlaps and duplicate candidates. Source networks may have encountered overlapping photographs during their original training.

## Interpretation

The prespecified single-pass contrast compares λ = 0.1 with λ = 0 at threshold 0.5. We also compare single-pass λ = 0.1 with selective λ = 0. That comparison changes both training and inference. For each fitted model we also use the F1 threshold selected from 4,830 COCO validation originals, breaking ties in favor of the largest threshold. For either threshold the gate width is the lower empirical 10th percentile of the absolute validation margin. A queried input uses the mean probability of the two views. The gate and the full two-view control are replayed from both predictions per image.

* `metrics.csv` gives counts per model, including correct originals and reflections, false positives and negatives on originals, inconsistent pairs D, and extra calls Q over 2N possible inputs. Each score file has axes (image, orientation, penalty). Original comes first. Penalties follow the orders listed above. Filename suffixes denote zero-based starting indices. The corresponding split IDs and labels are stored once per split.
* `summary.csv` averages the six source-specific logistic models with equal weights, or reports the single adapted H3–MLP. Accuracy uses originals, pooled accuracy uses both directions. D is divided by N, the repeat rate by 2N. Original-score ROC AUC with half-credit ties and the RMS logit difference divided by the population standard deviation of logits over both orientations are additional exploratory diagnostics. For a gated policy the final probability is used. The normalized difference is invariant under a common positive affine rescaling of the final logits. A smaller mean probability difference alone can reflect a contracted score range.
* `contrasts.csv` uses λ = 0.1 single minus the stated λ = 0 reference in percentage points. Negative differences in D indicate greater consistency. The percentile intervals come from 20,000 paired class-stratified image bootstrap draws with seed 20261227. Each image contributes its aggregate over matched models and views, preserving within-image dependence. They condition on these checkpoints, adaptations and thresholds. They do not measure variation across training seeds.
* `test` is the previously studied IVANO-03 set. `confirm` is the 2,000-image COCO sample already examined in the earlier study. Both are retrospective for this question. `external` is the 6,971-image Wake Vision sample. `screened` contains 6,927 of those same images. Training and validation rows are descriptive only.

## Results on Wake Vision

All rows below use 6,971 images at a common threshold of 0.5. The first four rows average over the six frozen source representations. The last four use H3–MLP seed 42 with end-to-end updates. The unpenalized and penalized models have separate margins fitted only from COCO validation.

| Adaptation | λ | Inference | Accuracy on originals (%) | Inconsistent pairs (%) | Extra calls (%) |
|---|---:|---|---:|---:|---:|
| Linear probes | 0 | Single | 83.173 | 7.134 | 0 |
| Linear probes | 0.1 | Single | 83.082 | 6.919 | 0 |
| Linear probes | 0 | Selective | 83.527 | 1.451 | 9.996 |
| Linear probes | 0.1 | Selective | 83.496 | 1.241 | 10.130 |
| Full fine-tuning | 0 | Single | 84.378 | 6.226 | 0 |
| Full fine-tuning | 0.1 | Single | 84.321 | 6.039 | 0 |
| Full fine-tuning | 0 | Selective | 84.837 | 0.975 | 9.618 |
| Full fine-tuning | 0.1 | Selective | 84.694 | 0.932 | 9.568 |

The penalty reduced disagreement in all six logistic probes. The mean paired difference was −0.215 percentage points (95% interval −0.356 to −0.072). Mean accuracy changed by −0.091 points (−0.201 to +0.019). The strongest sensitivity penalty, λ = 1, reduced the mean absolute probability difference from 0.0727 to 0.0438. The standardized logit difference declined more modestly from 0.295 to 0.275, and accuracy decreased to 82.815%.

For full fine-tuning, the penalty reduced inconsistent pairs from 434 to 421 in the single-pass setting. The paired change was −0.186 percentage points (−0.531 to +0.158). Correct originals went from 5,882 to 5,878, a change of −0.057 points (−0.316 to +0.186). Under the unpenalized selective rule, 68 pairs disagreed and 5,914 originals were correct. The penalized one-pass model therefore had 36 fewer correct originals (−0.516 points, −0.918 to −0.115) and used 1,341 fewer passes across 13,942 directions. The difference remained 36 correct originals in the screened subset. The model without the penalty also benefits from fine-tuning. These matched comparisons condition on one starting checkpoint and one intervention schedule.

## Reproduction

Run from the root of `reproducibility/vww-reflection`. The two offline checks use the short requirements. The scalar implementation recomputes validation thresholds and integer decision counts independently.

```sh
python transfer/consistency/recount.py --check
python transfer/consistency/scalar_check.py
```

For full training, first prepare the source weights, validation, previous test, calibration A and B, and COCO confirmation images following [the parent instructions](../../followup/README.md). Prepare Wake Vision in `work/wake` as described in the [external data guide](../external/README.md). Use a new local directory. BLAS thread count is fixed to one for the optimizer in the original run.

```sh
export OPENBLAS_NUM_THREADS=1
python transfer/consistency/train_consistency.py work work/cal_b work/manifests work/holdout work/control_private work/control_scores
python transfer/consistency/train_consistency.py work work/cal_b work/manifests work/holdout work/control_private work/control_scores --external work/wake/images.npy --manifest work/wake/manifest.csv
python transfer/consistency/recount.py --scores work/control_scores --out work/control_tables
python transfer/consistency/scalar_check.py --scores work/control_scores --results work/control_tables
```

Numerical equality across processors or BLAS and PyTorch builds is not guaranteed. Compare the raw counts and fitted thresholds as well as training checksums. No conclusions about hardware energy, representation-level losses or full-scale retraining follow from this limited paired intervention.
