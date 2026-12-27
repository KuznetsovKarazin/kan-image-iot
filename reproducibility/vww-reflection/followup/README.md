# Reflection consistency on previously unused COCO images

[Protocol committed before scoring](https://github.com/KuznetsovKarazin/kan-image-iot/commit/8af2d86bb5d71befa7e9bf9097d7ca0179d9b824) · [Frozen sample](https://github.com/KuznetsovKarazin/kan-image-iot/commit/8851ce004af81033247ab227199d0195d02994ee) · [Labels and duplicate screening](holdout/README.md) · [Prior work](related/README.md) · [Calibration and execution controls](ptq/README.md)

The original six detector checkpoints are from Vitalii Kosolapov's [VWW-KOS-01 work](https://github.com/KuznetsovKarazin/kan-image-iot/pull/6) and [release](https://github.com/LATVIK/kan-image-iot/releases/tag/vww-kos-01-weights). The confirmation study reuses those learned parameters. Its new image selection, inference, analysis and six additional training runs are documented here. No historical training accuracy is presented as an independent replication.

## Main comparison

One fixed test uses the archived H3–MLP seed 42. The F1 threshold and band half-width are 0.45884487499287313 and 0.12818091694697703. Request the other view if the first probability is within the band and then threshold the mean of the two probabilities. At the single-view operating point there were 123 inconsistent decisions across 2,000 image pairs. After selective inference 20 remained. Of 103 resolved pairs, 74 ended correct in both orientations and 29 wrong in both.

| Rule | Second calls per 4,000 directions | Inconsistent pairs | Correct originals / 2,000 | FP | FN | Differences from full averaging / 4,000 |
|---|---:|---:|---:|---:|---:|---:|
| Single | 0 | 123 | 1,765 | 92 | 143 | 123 |
| Entropy band | 370 | 21 | 1,791 | 73 | 136 | 21 |
| Threshold band | 382 | 20 | 1,792 | 76 | 132 | 20 |
| Exact early exit | 2,895 | 0 | 1,799 | 74 | 127 | 0 |
| Full average | 4,000 | 0 | 1,799 | 74 | 127 | 0 |
| Smaller canonical image | 0 | 0 | 1,777 | 85 | 138 | 124 |
| Larger canonical image | 0 | 0 | 1,766 | 96 | 138 | 122 |

The band used 205 extra calls for originals and 177 for reflected images. The 9.55% average assumes equally frequent input orientations. Among originals 44 predictions improved and 17 deteriorated, a net +1.35 percentage points (95% class-stratified image bootstrap +0.60 to +2.10). The gap of 0.50% against full averaging is a label discrepancy, not an error rate against annotations. The gap interval is 0.30–0.725%. Each resample preserves pairs. [Per-image evidence](results/primary_images.csv) and [intervals](results/primary_ci.csv) support direct inspection.

For a fixed binary threshold, the full average label agrees with at least one of the two labels. Both orientations either keep their own decision or switch to the full label. For this class of policies the number of remaining inconsistent pairs equals the number of directional departures from full averaging. Every resolved pair changes exactly one direction. Agreement alone is insufficient. The canonical rules always agree and may still differ from the average on both directions. The archived H3–KAN 42 reduced inconsistencies from 133 to 15 at its own F1 threshold, resolving 59 pairs correctly and 59 incorrectly, with seven fewer correct originals.

## Secondary evidence and scope

* [Policy results](results/decisions.csv) include thresholds learned on validation, the fixed 0.5 rule, errors by direction, realized repeat fractions and precision controls. [Offline equal-count rankings](results/offline_quota.csv) compare margins and entropy at 5%, 10% and 20%. A batch quota is distinct from a deployable fixed band. The 5% false-alarm constraint refers to single-view validation only. [Alternative labels](results/alternate_labels.csv) leave the selection and thresholds unchanged.
* The 2,000 balanced confirmation images are disjoint by ID, Flickr photo and prepared JPEG from 108,830 historical records. Thirteen candidates were excluded, including three byte matches. The old training set contains 11 repeated-file groups, none in the new training subsets. See [byte audit](holdout/duplicates.json). Neither near-duplicate screening nor a new sample within COCO proves independence of scenes or cross-domain generalization.
* Six new H3 networks were trained end to end on 2,048 images for 16 epochs. At threshold 0.5, mean original accuracy over three seeds was 60.80% for KAN and 60.00% for MLP. The conditional paired difference was +0.80 percentage points (95% image interval −0.80 to +2.38). The interval conditions on these seeds. High training accuracy (1,925–2,018 correct of 2,048) points to severe overfitting. F1-selected thresholds were very low. See [paired comparisons](results/matched_heads.csv) and [replay](results/training_replay.csv). Initial body, epoch order, flips and dropout stream were matched. The models differ in size (91,232 versus 98,563 trainable parameters). These runs do not reproduce the historical 100,000-image regime or establish a preferred head.
* In the new sample, restoring one block to FP32 improved the archived H3–KAN 42 over full-body INT8 by 208 correct originals at 0.5. False alarms fell by 290 while misses rose by 82. The effect varies by checkpoint. [Two calibrations and phase controls](ptq/README.md) were run on IVANO-03, separately from confirmation. Network-call counts are not measurements of energy or end-to-end latency.

## Offline verification

Run all commands from the parent directory `reproducibility/vww-reflection` with LF line endings and the pinned Python dependencies. Use a fresh directory for new scores.

```sh
python -m pip install -r requirements.txt
python followup/verify.py
python verify.py
```

The first check verifies SHA-256 digests, paired schedules, six regenerated CSVs, a separate scalar recount and the PTQ tables. It needs no model execution. The second checks the parent study. Training accuracy requires image replay to regenerate. The default tests check the digest and recorded validation replay diagnostics only.

## Replay from images

Follow [the setup in section 2](../REPRODUCE.md) through preparation of work/test, including full dependencies, archived weights, training IDs, calibration A and validation. Then run the following. For mirrors and screening details see the [image guide](holdout/README.md).

```sh
python followup/ptq/select_calibration.py work work/manifests work/cal_b
python src/training_pixels.py work/cal_b/calibration.csv work/cal_b/cal
python followup/holdout/pixels.py work/holdout
python followup/paired/score.py work work/manifests work/holdout followup/checkpoints work/followup_scores --mode archived
python followup/paired/score.py work work/manifests work/holdout followup/checkpoints work/followup_scores --mode quantized
python followup/paired/score.py work work/manifests work/holdout followup/checkpoints work/followup_scores --mode training --threads 1
python followup/paired/report.py work/followup_scores work/followup_results
python followup/paired/audit.py --scores work/followup_scores --results work/followup_results
python followup/paired/check_fit.py work work/cal_b work/manifests work/replay.csv
```

To retrain, run the three commands below. Repeat the scoring commands with work/paired as the weights argument and a fresh destination for all three modes. The check_fit script explicitly uses the distributed checkpoints and compares both views of 256 validation images per fit with saved scores.

```sh
python followup/paired/fit.py work work/cal_b work/paired --seed 42
python followup/paired/fit.py work work/cal_b work/paired --seed 43
python followup/paired/fit.py work work/cal_b work/paired --seed 44
```

The [scores](scores) files contain class probabilities, identity keys and label/order records. The 20 detector configurations cover six archived FP32 models, eight variants of four archived H3 detectors and six fresh fits. The older validation and IVANO-03 probabilities for archived models reside in the parent study. The PTQ diagnostic data have their own [reproduction procedure](ptq/README.md). Numerical equality across hardware and software versions is not assumed.
