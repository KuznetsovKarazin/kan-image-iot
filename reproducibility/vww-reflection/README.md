# Reflection consistency in Visual Wake Words detectors

**27 December 2026 · Reproducible CPU experiments**  
[Reproduction guide](REPRODUCE.md) · [Decision identities and prior work](docs/analysis_note.md) · [Source audit](docs/technical_audit.md) · [Tables](outputs) · [Checksums](SHA256SUMS.txt)

[Wake Vision transfer study](transfer/README.md) · 6,971 external images, matched training controls, per-format thresholds and latency traces.

[Follow-up study](followup/README.md) · 2,000 new COCO images, six additional H3 fits, calibration sensitivity and independent recounts.

How often does a binary person detector change its decision when the same image is reflected horizontally? When does the cost of a second view buy a correct decision? We measure both outcomes per image and examine how post-training quantization changes them.

## Two sources of evidence

1. **New inference on existing checkpoints.** Vitalii Kosolapov ([@LATVIK](https://github.com/LATVIK)) contributed the original detector implementations, training runs, weights and supporting records in [PR 6](https://github.com/KuznetsovKarazin/kan-image-iot/pull/6), [snapshot 968c91ec](https://github.com/LATVIK/kan-image-iot/tree/968c91ecb0dc17670c297cd0e2ffdc2302be140e/reproducibility/vww-kos-01) and the [weights release](https://github.com/LATVIK/kan-image-iot/releases/tag/vww-kos-01-weights). A separate [PyTorch implementation](src/network.py) loads six of those checkpoints. H1 and H3 use seed 42 for both heads, with two more H3–KAN runs at seeds 43 and 44. We recomputed scores, thresholds, quantization variants and controls. Training protocol differences limit causal comparisons between those heads.
2. **Twelve newly trained classifiers.** A frozen torchvision ImageNet MobileNetV3-Small extractor supplies features for matched spline KAN and SiLU MLP heads. A whitened 64-component projection is fitted on 1,024 training originals and followed by tanh. The two heads have 9,377 and 9,373 trainable parameters, respectively. Seeds 42–44 cross two augmentation settings (no flips or 50% flips), using common image schedules. Minimum validation BCE selects an epoch from 30. [Training records](data/training.json) and [state dictionaries](checkpoints) support replay. This series tests classifiers on fixed features. It does not retrain the full H3 detectors.

The [ID audit](outputs/split_audit.json) covers 100,000 training records, 4,830 validation images and the [IVANO-03](../ivano-03) candidate test of 4,000 images (2,000 per class). These sets share zero COCO IDs. A fixed, balanced 1,024-image training subset serves for calibration and the small classifier experiment. Both evaluations reuse a previously inspected test sample. Treat the results as exploratory. Reserve fresh images for confirmation.

## Reflection experiment

For an incoming image with person probability p, request a reflected view only when the distance from p to the threshold is within a validation-fitted band. If requested, average both probabilities before thresholding. Apply the rule separately to each possible incoming orientation. Each first decision uses only that view. The 10% setting targets the lower 0.10 quantile of absolute margins on validation originals. Realized test rates vary.

The table uses FP32, seed 42, and a threshold maximizing validation F1 on each model's newly computed original-view probabilities. D counts **images with different decisions**, out of 4,000. Repeat rates pool 8,000 possible incoming directions. Accuracy uses only the 4,000 original inputs. The last two columns divide resolved disagreements by the correctness of the resulting shared label.

| Detector | D before → after | Repeat rate | Accuracy before → after | Both correct, new | Both wrong, new |
|---|---:|---:|---:|---:|---:|
| H1–KAN | 327 → 82 | 9.650% | 85.650 → 86.400% | 150 | 95 |
| H1–MLP | 334 → 67 | 10.500% | 85.325 → 85.825% | 155 | 112 |
| H3–KAN | 251 → 36 | 9.775% | 88.525 → 88.650% | 122 | 93 |
| H3–MLP | 233 → 37 | 9.850% | 87.725 → 88.225% | 118 | 78 |

For H3–MLP, a single pass gave 3,509 correct original and 3,508 correct reflected decisions. The near-equal totals hide 117 losses and 116 gains. Selective repetition corrected 58 original decisions and introduced 38 errors. It differed from full averaging on 37 of 8,000 directions. Full averaging gave 3,535 correct originals. [Exact early stopping](outputs/controls.csv) preserved these full-average labels with 71.975% repeats. A different one-pass baseline, [canonical orientation](outputs/canonical.csv), also forces D to zero. The two deterministic orderings yielded 3,518 and 3,499 correct decisions. Agreement by itself gives no guarantee of correctness.

The earlier H3–MLP calculation used the archived validation threshold 0.4585481751 and gave 232 disagreements. Fitting the threshold again on the current CPU scores gives 0.4588448750 and 233 disagreements. Both analyses have 37 left after selective repetition. The [reference comparisons](outputs/reference_check.csv) separate historical inputs from current computations. For the four seed-42 FP32 models, the earlier CPU pilot and this implementation agreed on 32,000 directional labels at the historical thresholds. Some comparisons against the original archive differ at 0.5.

## Quantization sensitivity

We quantized the convolutional extractor and projection using static x86 FX quantization with FP32 heads. The table shows correct originals and D at threshold 0.5, without repeats. After observing the first large drop, we [screened](outputs/ptq_screen.csv) a baseline and nine single-exclusion variants on 806 validation images. Keeping `stages.2` in FP32 minimized mean absolute probability error against FP32 for H3–KAN seed 42. The same choice was then evaluated on the other weights.

| H3 checkpoint | Correct, FP32 / INT8 / mixed | D, FP32 / INT8 / mixed |
|---|---:|---:|
| KAN 42 | 3534 / 3133 / 3492 | 241 / 427 / 275 |
| KAN 43 | 3534 / 3481 / 3482 | 229 / 321 / 292 |
| KAN 44 | 3513 / 3475 / 3463 | 228 / 278 / 264 |
| MLP 42 | 3517 / 3479 / 3485 | 224 / 310 / 304 |

For KAN 42, retaining the block recovered 359 correct decisions, reducing false alarms from 696 to 154 while increasing misses from 171 to 354. FP32 had 157 false alarms and 309 misses. The other changes in correct counts were +1, −12 and +6. A layer exemption warrants further investigation on new runs. Its benefit depends on the checkpoint and error cost. See [paired precision changes](outputs/precision.csv) and [mixed precision](outputs/mixed.csv).

## Independent classifier experiment and runtime

At threshold 0.5 with flip augmentation, the [three-seed means](outputs/probe_summary.csv) for MLP and KAN were 79.908% and 77.908% original accuracy. Their disagreement rates fell from 6.633% to 1.008% and from 9.075% to 2.383% under the 10% rule. [Paired image bootstrap intervals](outputs/probe_contrasts.csv) condition on those three fitted seeds. The KAN minus MLP accuracy difference was −2.00 percentage points (95% interval −2.83 to −1.18). Improvements in accuracy from repetition were small with intervals spanning zero. These results concern this particular small-data protocol.

[CPU timing](outputs/timing_summary.csv) used 256 original images, three passes through the sample, one thread and batch size one. Median H3–MLP FP32 times were 3.00, 3.03 and 6.08 ms for single, selective and full inference, with 95th percentiles 4.63, 6.26 and 9.03 ms. JPEG decoding, energy and embedded deployment are outside this measurement. Some INT8 decisions differed from the main batched configuration. See the [request trace](data/timing_raw.csv.gz) before inferring portability.

## Check the evidence

Run `python -m pip install -r requirements.txt` and `python verify.py` from this folder. The [guide](REPRODUCE.md) distinguishes offline table reconstruction, model replay and fresh training. The 36 compressed score sets contain 635,760 directional probabilities on the same validation and test images across configurations. The checks regenerate 14 tables. The split audit, validation screen and external comparison summaries require the source inputs for a live rerun.

- [Main metrics](outputs/metrics.csv), [paired comparisons](outputs/pairs.csv), [repeat budgets](outputs/repeat_budget.csv) and [alternative rules](outputs/all_policies.csv) report realized rates, false positives and misses. Frozen settings reuse FP32 parameters. Refitted settings use the corresponding validation predictions.
- [Probe metrics](outputs/probe_metrics.csv) and [canonical baselines](outputs/probe_canonical.csv) cover the new small classifiers. Interval estimates are exploratory. Each resampling unit is an image with its paired views.
- For citation, identify both the exact revision of this analysis and the upstream training snapshot and release when using H1/H3. The new evaluation is conditional on those trained weights.
