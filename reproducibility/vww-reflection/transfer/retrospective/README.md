# Retrospective checks on the two COCO samples

These analyses were designed after viewing the original COCO results. They use stored probabilities from the [parent study](../../README.md) and its [follow-up](../../followup/README.md). They do not constitute a second prospective test. For the later transfer to Wake Vision see the [separate protocol](../PROTOCOL.md).

Run from `reproducibility/vww-reflection` with the dependencies in [requirements.txt](../../requirements.txt).

```sh
python transfer/retrospective/recount.py --check
```

Omit `--check` to regenerate the eight CSV files locally. The script checks IDs, labels, score bounds and pair alignment, and verifies the overlapping rows against the earlier reports. It requires no network, images or PyTorch. The two evaluation samples are `confirm` (2,000 new COCO images) and `test` (4,000 IVANO-03 images). Scores and labels are matched by stored image order. The six archived detectors originate from [Vitalii Kosolapov's VWW-KOS-01](https://github.com/KuznetsovKarazin/kan-image-iot/pull/6).

## Operating point and labels

[Gates](results/gates.csv) gives the change in original-first accuracy at a nominal 10% repeat rate. Each threshold uses its own lower empirical 10th percentile of the absolute validation margin. For each of the six detectors the computation uses 4,830 FP32 validation originals. The F1 threshold is the highest observed maximizing score. The accuracy threshold is the lowest observed maximizing score. All comparisons use greater than or equal to the threshold. Width comparisons are inclusive. Separate columns give actual repeat counts for original (x) and reflected (R) views.

| Original-first accuracy gain | COCO confirmation, percentage points | IVANO-03, percentage points |
|---|---:|---:|
| H3–MLP 42 at maximum validation F1 | 1.350 | 0.500 |
| Six-model mean at maximum validation F1 | 0.408 | 0.483 |
| H3–MLP 42 at 0.5 | 0.650 | 0.250 |
| Six-model mean at 0.5 | 0.267 | 0.454 |

[Threshold sensitivity](results/threshold.csv) varies the threshold and band width separately for H3–MLP 42. The center always follows the operating threshold. The column `gain_pp` measures selective minus single-view accuracy at that threshold. The final three columns compare this gain with the F1 threshold and F1-derived width on the same images. Raising the threshold to 0.5 while retaining the original width gives +0.60 points on the confirmation sample, compared with +0.65 after recalculating the width. The two changes also affect the realized repeat rate.

[Label sensitivity](results/labels.csv) changes only the evaluation labels. Of 55 bounding-box relabelings, four affect changed original decisions, two corrections and two newly introduced errors. Excluding crowd annotations instead changes 16 labels, none among the 61 changed original decisions. Both alternatives give the same net gain at the primary setting. These alternative definitions do not measure the unknown ground-truth error rate.

## Precision and calibration

[Precision](results/precision.csv) reports original-view AUC and operating points for four H3 checkpoints across FP32, INT8 and mixed precision, using calibration A in the quantized cases. Fit accuracy thresholds independently on the corresponding format's validation probabilities. A sweep groups tied scores. The table retains every observed maximizing score in increasing order, with `ascending_optimum=1` used for the accuracy comparison. These thresholds do not enumerate all real-valued cutoffs between adjacent scores. The fixed comparison uses 0.5 in all formats.

[Paired precision effects](results/precision_effects.csv) subtract the second format from the first. On COCO confirmation, the H3–KAN 42 mixed versus INT8 comparison changes from 290 fewer false alarms and 82 additional misses at 0.5 to 15 fewer false alarms and 129 fewer misses after threshold refitting. The fixed-threshold trade-off therefore describes those operating points only.

[ROC contrasts](results/roc.csv) use half credit for tied scores and paired 95% normal intervals for the AUC difference using [DeLong et al.](https://pubmed.ncbi.nlm.nih.gov/3203132/) placement values. For each integer false-positive budget from zero through the negative count, a second sweep finds the minimum false negatives reachable by an ordinary threshold, with all ties kept together. An independent order-statistic check verifies the complete envelope. The first format has fewer, equal or more misses than the second at the reported numbers of budgets. This is a descriptive use of test labels. It supplies no operational threshold. Mixed H3–KAN 42 has no worse envelope at all 1,001 confirmation budgets. On IVANO-03 it incurs one extra miss at 31 of 2,001 budgets. The other checkpoints also show crossing envelopes.

## Equal ranking quotas

[Ranking counts](results/rankings.csv) compare selecting the 400 smallest absolute margins from 4,000 directions per detector with the 400 smallest distances to 0.5 (highest binary entropy). Ties use the numeric COCO ID and then orientation, original first. The false-positive ceiling applies to validation single-view predictions. The columns `correct_both_views_total`, `FP_total` and `FN_total` sum the original and reflected **directional decisions**. Each pair can contribute twice. In contrast, D counts inconsistent image pairs once.

[Ranking effects](results/ranking_effects.csv) subtract entropy from margin. With the validation false-positive ceiling, the distance ranking makes 113 fewer false alarms and 133 more misses across all six models. At this operating point a much smaller D (95 versus 451 of 12,000 model-image pairs) coexists with 20 fewer correct decisions out of 24,000. At the F1 operating points D totals 164 for both rankings. This batch comparison does not estimate the cost of a fixed, online gate.

## Statistical scope

Bootstrap intervals are descriptive 95% percentile intervals from 20,000 draws within each reference class, seed 20261227. For fixed gates and format differences the code resamples the histogram of paired image contributions. For the six-model mean it first sums contributions across the six detectors for each image. The `all_six` counts are totals across model-image pairs. Resampling keeps the image as the statistical unit. For offline quotas, each bootstrap sample shares image multiplicities across both directions, all models and both rankings. We reapply the exact quota to each sample, handling tied duplicate copies by their multiplicities. Intervals condition on these fitted weights, selected operating points and class counts. They omit uncertainty from model selection, training seeds, validation fitting and related scenes, and have no multiplicity correction.

CSV numbers are printed to 12 significant digits. Recompute the thresholds from the original probabilities before making decisions near a boundary.
