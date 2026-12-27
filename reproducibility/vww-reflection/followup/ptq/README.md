# Sensitivity of x86 post-training quantization

All experiments here use existing H3 checkpoints from [Vitalii Kosolapov's PR 6](https://github.com/KuznetsovKarazin/kan-image-iot/pull/6) and only the previously studied IVANO-03 test set. See the [parent study](../../README.md) for provenance, limitations and the FP32 baseline. The experiments below are exploratory. Each threshold comparison uses >=. PyTorch 2.9.1 CPU, x86 quantization engine, AVX512 CPU capability, one inter-op thread. The two classification heads stay in FP32.

## Design

1. **Calibration images.** Compare two disjoint, class-balanced training subsets of 1,024 images each, called A and B. Use the same ordered 16 calibration batches of 64 within each subset across models and quantization modes. [A](results/calibration_A.csv) is the parent subset. [B](results/calibration.csv) is drawn from the remaining pinned training entries in the same class order with NumPy seed 20261227. Each image is verified against its training-tree blob. Compare 37 quantized convolution or linear modules with the prior mixed exception (32 quantized modules, block `stages.2` in FP32). Use all 4,000 original images and all reflections at fixed threshold 0.5. Hold calibration at three threads, inference at one thread and batch size at 64. Use both views to count D and only originals for correct counts, FP and FN. Report all four old H3 checkpoints. The choice of block was motivated by the original KAN seed 42 failure.
2. **Execution controls.** Use the exact balanced 256-image timing sample from the [parent trace](../../data/timing_raw.csv.gz). Evaluate each view once per condition. For each of the two H3 seed 42 checkpoints, use calibration A with one or three threads and preserve the converted state within each run. Evaluate all combinations of batch size one or 64 and one or three intra-op inference threads. Test a threshold chosen by validation F1 and a 10% margin policy using the earlier FP32 validation parameters. Compare all one-factor contrasts. In the score files `c3_b64_t1` denotes three calibration threads, batch 64 and one inference thread. A change of batch size also changes batch composition. Record exact probability differences separately from changed outcomes. The 256-image sample does not estimate behavior across other hardware.
3. **Observation vs conversion.** This additional diagnostic followed the execution contrasts. Copy a single prepared FX graph per model, feed the same 1,024 training images through the floating-point graph and its activation observers with one or three threads, then convert each observed graph independently under one and three threads. Use identical one-thread, batch-64 evaluation. Record the observed and quantized state fingerprints, and the per-module observer state fingerprints and activation extrema. Each fingerprint is a SHA-256 digest of ordered state keys and tensor representations, including quantization parameters. The test localizes a phase of execution, without isolating individual floating-point operators or establishing a specific underlying kernel cause.

## Observations

### Calibration sample

For H3–KAN 42, original-view accuracy rose from 78.325% to 87.300% under the mixed exception with A and from 77.700% to 87.725% with B. This is +359 and +401 correct decisions respectively. Under B the change corrected 587 errors and created 186. False alarms fell from 721 to 167 while missed detections rose from 171 to 324. This is a within-checkpoint sensitivity check using the same images for both calibrations. Remaining checkpoints assess transfer of the fixed block exception.


| Detector | Calibration | Correct originals, INT8 → mixed | Change | D, INT8 → mixed | False alarms, INT8 → mixed | Misses, INT8 → mixed |
|---|---|---:|---:|---:|---:|---:|
| H3–KAN 42 | A | 3133 → 3492 | +359 | 427 → 275 | 696 → 154 | 171 → 354 |
| H3–KAN 42 | B | 3108 → 3509 | +401 | 416 → 261 | 721 → 167 | 171 → 324 |
| H3–KAN 43 | A | 3481 → 3482 | +1 | 321 → 292 | 254 → 247 | 265 → 271 |
| H3–KAN 43 | B | 3493 → 3494 | +1 | 314 → 310 | 197 → 190 | 310 → 316 |
| H3–KAN 44 | A | 3475 → 3463 | -12 | 278 → 264 | 192 → 170 | 333 → 367 |
| H3–KAN 44 | B | 3449 → 3463 | +14 | 293 → 286 | 203 → 191 | 348 → 346 |
| H3–MLP 42 | A | 3479 → 3485 | +6 | 310 → 304 | 183 → 190 | 338 → 325 |
| H3–MLP 42 | B | 3467 → 3480 | +13 | 272 → 285 | 199 → 191 | 334 → 329 |

All 64,000 directional probabilities for A were reproduced exactly on changing inference from three threads to one with the original ID order. Regrouping the 256-image timing subset into separate batches caused some smaller floating-point differences in MLP probabilities, with no change in labels at 0.5.

For the other three checkpoints the effect on correct counts was much smaller. In H3–MLP 42 under B, the mixed exception gave 13 additional correct originals while increasing D by 13 pairs. An intervention can move average accuracy and reflection consistency in opposite directions.

An additional [selective replay](results/selective.csv) holds the parent FP32 10% margin width fixed at threshold 0.5 for each model and uses the paired scores without refitting. On H3–KAN 42 with B, mixed precision reduced disagreement from 261 to 52 pairs at 9.30% repeats. INT8 with the same gate reduced disagreement from 416 to 96 at 12.375% repeats. This post hoc diagnostic uses different realized budgets. A fixed operating point in FP32 need not deliver its original workload after quantization.

### Execution settings

In the two seed-42 controls, changing only inference threads preserved all 512 probabilities per detector and condition. Changing batch size gave a maximum absolute probability change of 7.04 × 10⁻⁸ or less and no changed labels or selective queries. Changing only the thread count used during calibration changed the observed model. Repeating the observation independently isolated the effect to the calibration forward pass. Conversion under either thread count gave identical converted-state fingerprints and predictions for a fixed observed graph. The original timing decisions, repeat actions and differences from the parent batched results were recovered for all 6,144 INT8 trace records.

| Detector | Observer states changed / 72 | Different extrema | Maximum change in probability | Original / reflected labels changed | Queries changed | Selective labels changed |
|---|---:|---:|---:|---:|---:|---:|
| H3–KAN 42 | 24 | 0 | 0.21358 | 4 / 3 | 11 / 12 | 5 / 3 |
| H3–MLP 42 | 22 | 2 | 0.03441 | 0 / 0 | 1 / 1 | 1 / 1 |

The last three columns use the same order, original / reflected, on 256 paired images at batch 64 and one inference thread. Observed states include histogram bins and extrema. For KAN, checking only minima and maxima would have missed the discrepancy. [Changed IDs](results/observer_changes.csv) and [phase isolation](results/isolation.csv) make these contrasts inspectable. For reproducibility, record the calibration thread count and the converted module state along with weights and execution settings. The observations concern two floating-point calibration graphs and their quantized descendants on this CPU. They do not establish that an arbitrary change in thread count has the same effect.

## Reproduce

Run from the root of `reproducibility/vww-reflection`. The table check requires Python and NumPy only. A second implementation recomputes single-view and selective counts with a scalar loop over 64,000 paired cases from the 16 precision/calibration runs. It also checks the historical timing records against replayed decisions. It does not evaluate the neural networks.

```sh
python followup/ptq/recount.py --check
python followup/ptq/recount_scalar.py
```

For full CPU evaluation first follow [input setup](../../REPRODUCE.md) through preparation of the calibration and test images. Keep the two pinned training-tree JSON files in `work` and A in `work/cal` with its manifest at `work/calibration.csv`. The following commands create B in a separate directory and use a new output directory. Set OMP_NUM_THREADS, OPENBLAS_NUM_THREADS and MKL_NUM_THREADS to 1 before running. The scripts explicitly set the PyTorch thread count for each condition.

```sh
python followup/ptq/select_calibration.py work work/manifests work/alt
python src/training_pixels.py work/alt/calibration.csv work/alt/cal
python followup/ptq/execute.py work work/manifests work/alt work/ptq --tasks execution
python followup/ptq/execute.py work work/manifests work/alt work/ptq --tasks calibration
python followup/ptq/isolate.py work work/manifests work/ptq
python followup/ptq/replay.py work work/manifests work/ptq
python followup/ptq/recount.py work/ptq
python followup/ptq/recount_scalar.py work/ptq
```

The calibration task includes a 256-image replay of A before scoring B. It stops on a label difference at 0.5 or an absolute probability difference over 1e-6 from the parent version on that subset. Investigate any such mismatch. The separate replay task scores A on all 4,000 pairs at exactly the same inference settings as B. The checks compare both ID order and labels. Do not mix outputs from incompatible configurations.

## Output map

- [Calibration summary](results/calibration_summary.csv), [paired changes](results/effects.csv) and [full A replay](results/calibration_replay.csv). The entries `gained` and `lost` count corrected and newly wrong originals. For example B_minus_A is the change on switching A to B while the precision mode is fixed. `new_D` and `removed_D` count changed agreement states by image. Each `*_A.npz` and `*_B.npz` stores IDs, true labels and paired probabilities as original and reflected columns in that order. The B file also includes the 256-image A spot check. [Exploratory 95% intervals](results/intervals.csv) describe paired image-level changes in percentage points, conditioning on these weights and calibration sets. We resampled images within class, jointly across both views and contrast arms, using 20,000 percentile-bootstrap draws. An equivalent multinomial draw over the counts of −1, 0 and +1 paired differences avoids rebuilding image arrays. These intervals exclude training and calibration variability and have no multiplicity correction.
- [Execution contrasts](results/execution.csv) report changed actions or labels for originals (x) and reflected inputs (Rx). `gate` is the action of acquiring another view. `mean` is a full two-view decision. [Trace comparison](results/trace_replay.csv) distinguishes 256 distinct images from three repeated requests per image. The execution NPZ files hold all eight paired score arrays.
- [Phase isolation](results/isolation.csv) compares the four observer/converter combinations to observation 3 and conversion 3. [Observer states](results/histograms.csv) cover the histogram modules. Each isolation NPZ contains four paired scores and the observed and converted state digests. These are diagnostics for the tested backend only.
