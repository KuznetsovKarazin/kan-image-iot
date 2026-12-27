# External transfer of the two-view decision rule

[Design recorded before inference](https://github.com/KuznetsovKarazin/kan-image-iot/commit/834499085d0883bef74471f75bde0d1061be64ce) · [Manifest digest](https://github.com/KuznetsovKarazin/kan-image-iot/commit/77ebacd00d5e6beac01acac1cee523c8ed068855) · [Image source and audit](external/README.md) · [COCO reanalysis](retrospective/README.md) · [Training controls](consistency/README.md) · [Results](results)

The original implementations, training runs and six archived detector checkpoints are contributions from Vitalii Kosolapov's [VWW-KOS-01 project](https://github.com/KuznetsovKarazin/kan-image-iot/pull/6). The new study runs those checkpoints on other images, fits additional models and reanalyzes the previous COCO comparisons. This is a working repository protocol, not an external preregistration. The original weights and fine-tuned derivatives are not mirrored in this folder. See the [source release](https://github.com/LATVIK/kan-image-iot/releases/tag/vww-kos-01-weights) and [original project](https://github.com/KuznetsovKarazin/kan-image-iot/blob/6cefe6211157227da189a5d3582bf93e7aa7d8cb/README.md). Both the source repository and the fork describe the project as MIT in their README files. The release has no separate terms for weights in its description. This directory makes no separate grant for third-party weights, photographs or annotations.

## What transferred

All thresholds and band widths were fixed using COCO validation, with no fitting on Wake Vision. The Wake Vision sample contains four systematic shards of a 32-shard test split. Its person labels differ in scope from the COCO labels. It is not a full benchmark submission.

| Evaluation | N | H3–MLP 42 original accuracy gain, pp | Six-model mean, pp (95% interval) | Primary inconsistent pairs before → after | Primary repeats across directions |
|---|---:|---:|---:|---:|---:|
| IVANO-03, COCO | 4000 | +0.50 | +0.48 [0.27, 0.70] | 233 → 37 | 9.85% |
| Additional COCO | 2000 | +1.35 | +0.41 [0.12, 0.70] | 123 → 20 | 9.55% |
| Wake Vision | 6971 | +0.53 | +0.56 [0.39, 0.73] | 445 → 75 | 10.03% |
| Wake Vision, screened | 6927 | +0.53 | +0.55 [0.38, 0.72] | 443 → 75 | 10.03% |

The screened row is a subset. Its outcomes are not independent additional evidence. The six-model mean uses paired image resampling conditional on the trained checkpoints. The primary detector remained at t = 0.45884487499287313 and w = 0.12818091694697703. The larger gain in the 2000-image COCO evaluation was unusual. With a fixed decision threshold of 0.5 and refitted band, H3–MLP gained 0.65 pp there and 0.23 pp on Wake Vision.

* [External policies](results/policies.csv), [paired intervals](results/primary_intervals.csv) and [individual decisions](results/primary_images.csv). On 6971 originals, 115 decisions improved and 78 deteriorated. Correct originals were 5873, 5910 and 5907 for single, selective and full inference. The difference between selective and full was +0.043 pp [−0.100, +0.186]. This does not establish equivalence. The orientation-averaged repeat fraction is 1399/13942. Original inputs alone used 701/6971 repeats. Residual disagreements and directional departures from full averaging are algebraically linked for this policy.
* [Source sensitivity](results/sensitivity.csv). The 44 screened observations include eight known training photo IDs. All 37 net additional correct originals remain after screening. Re-encoding the external inputs as JPEG changes the primary gain to +0.43 pp. The four shard counts, additional JPEG run and exploratory depiction subgroups are reported separately. An alternative label rule on COCO affected only four of 61 changed decisions, cancelling exactly. Neither the published VWW label audit nor the alternative rules directly measure label noise on our samples.
* [Equal offline quotas](results/rankings.csv) and [paired contrasts](results/ranking_effects.csv). With single-view COCO validation FPR capped at 5%, threshold distance left 363 disagreements across the 41,826 model-image pairs and entropy left 1633. The distance rule had 178 fewer correct predictions across 83,652 directions (−0.213 pp [−0.318, −0.120]). It avoided 378 false alarms but introduced 556 more misses. The two directions and six predictions are dependent. Offline ranking fixes the number of repeats per model, while a deployed band has variable cost.
* [Which pairs were resolved?](results/resolution.csv) This exploratory analysis followed inspection of the Wake Vision results. At the same false-alarm operating points and quotas, only the distance policy resolved 1,371 initially discordant pairs (631 correct and 740 wrong), only entropy resolved 101 (85 correct and 16 wrong), both resolved 913, and neither resolved 262. The difference in correct decisions is (631 − 740) − (85 − 16) = −178. The corresponding COCO counts are (196 − 194) − (28 − 6) = −20. Each row partitions initially discordant pairs by the mean label's outcome. In the 'neither' group the mean is hypothetical. The grouping concerns changed decisions, not which views were requested. Run 'python transfer/resolution.py --check' from the study root.
* [Format-specific thresholds](results/precision.csv), [effects](results/precision_effects.csv) and [ROC comparisons](results/roc.csv). On H3–KAN 42, after COCO-only threshold refitting the mixed detector reduced false positives by 75 and false negatives by 406 versus INT8. This checkpoint was selected for investigation following a large earlier PTQ failure. Its AUC difference was +0.0546, but the empirical ROC envelopes crossed on Wake Vision. The cost break-even ratio computed at a common threshold of 0.5 is not a property of the two models.
* [One-pass training](consistency/README.md). Matched fine-tuning of H3–MLP with a logit consistency penalty left 421 disagreements, versus 434 without the penalty, with four fewer correct originals at 0.5. The corresponding selective control without the penalty left 68 disagreements, using 9.62% extra calls. The six linear probe comparisons use the same frozen extractors on each side.

## Verification from saved results

Use the parent directory `reproducibility/vww-reflection` for all commands. Preserve LF endings. The short verification requires the numerical packages only and does not download data or deserialize torch weights.

```sh
python -m pip install -r requirements.txt
python transfer/verify.py
```

This checks all stored files against the root checksum list, then rebuilds the retrospective COCO tables, the external comparisons and the training-control tables. Independent scalar code verifies decisions and selected statistical summaries. The full script reproduces the quota bootstrap, while the independent implementation verifies the point contrasts. Timings are recomputed from recorded request traces. The old study and its first follow-up have additional checks in [the earlier guide](../followup/README.md).

## Replay from images

1. Prepare the COCO inputs and checkpoint archive as in [REPRODUCE.md](../REPRODUCE.md) and [the follow-up](../followup/README.md). The revised IVANO-03 loader handles JPEG and PNG content, retries official mirrors and requires the original prepared hash. COCO 320612 was served as PNG at a .jpg URL. This source is absent from the repository's original test folder. With the full dependencies, run `python transfer/test_prepare.py` for a synthetic regression check.
2. Follow [the external guide](external/README.md) to obtain the four source shards and write work/wake/images.npy and work/wake/manifest.csv. Use Python 3.12. Run the following in a fresh output directory.

```sh
python transfer/infer_wake.py work work/wake work/wake_scores
python transfer/analysis.py --scores work/wake_scores --dest work/wake_results
python transfer/external/check_predictions.py --scores work/wake_scores --results work/wake_results
```

3. Refit the 24 probes and the two complete networks as described in [consistency](consistency/README.md). Those controls use the 2048 training records and require the A and B subsets. Keep private checkpoints outside the published tree.

## Timing scope

The exploratory [new trace](timing/requests.csv.gz) uses 1024 original Wake Vision inputs sampled without replacement, seed 20261227, three repetitions with randomized input and method order, 32 two-view warmups, FP32 H3–MLP, AMD EPYC 9V74, one PyTorch thread and batch size one. Timing starts at a normalized tensor and includes the gate, any flip and final threshold. The [summary](timing/summary.csv) reports host wall time. It cannot establish microcontroller latency or energy consumption. Compare timing within this session only. To acquire a new trace use a fresh destination.

```sh
python transfer/latency.py --run work work/wake/images.npy --dest work/wake_timing
```

No image bytes or trained checkpoint binaries are required for an offline recount. For a full replay, source access, platform versions, observer settings and pixel preparation matter. Numerical equality across systems is not assumed.
