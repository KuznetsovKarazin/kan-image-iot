# Visual Wake Words reproducibility audit

27 December 2026 · Code inspection and recomputation from saved scores

## Provenance and scope

Vitalii Kosolapov ([@LATVIK](https://github.com/LATVIK)) contributed the archived architectures, training runs, checkpoints, logs and prediction tables used as source material. The [VWW-KOS-01 snapshot][archive] records which files were reconstructed. The [weights release][weights] has SHA-256 `cb1bd8c77a9fa5d8974a6ad019e4ed305ecb5d422d7753f2fe3ba2637d73f065`. The [IVANO-03 audit][ivano] documents the test sample. A separate analysis of these checkpoints remains conditional on their original training.

| Upstream work | Reviewed commit | Scope |
|---|---|---|
| [PR 3](https://github.com/KuznetsovKarazin/kan-image-iot/pull/3) | `9608eb477e624aa68e78411d9107c2aadb8edbc8` | Training and evaluation interfaces |
| [PR 4](https://github.com/KuznetsovKarazin/kan-image-iot/pull/4) | `5b3c0cbd21b879156686d412299607bb2e570f15` | Architecture, export and inference |
| [PR 6](https://github.com/KuznetsovKarazin/kan-image-iot/pull/6) | `968c91ecb0dc17670c297cd0e2ffdc2302be140e` | Original and reconstructed evidence |

All three were open against base `6cefe6211157227da189a5d3582bf93e7aa7d8cb` at review. This memo discusses those revisions. The checks below use code, saved manifests, configurations and per-image scores. They do not establish that a fresh training run would reproduce the original weights.

## Conditions that matter for comparing heads

**Training objective.** The [H3 configuration][h3cfg] sets `activation_l1=1e-5` and `enable_kan_regularization=false`. In the [historical forward pass][legacykan], the latter selects the standard KAN path. The code still collects the input features during training. The [FP32 loss][legacyloss] adds the model's activation penalty, which in this path is `1e-5 * mean(abs(z))` for preprocessor output `z`. The [MLP wrapper][mlp] has no corresponding hook. The magnitude of any resulting accuracy difference is unknown. A matched comparison should explicitly set the coefficient to zero or apply the same term to both feature tensors. Log the loss components separately.

**EMA and BatchNorm.** For H1 and H3 at seed 42, [historical KAN validation][legacyema] used exponentially averaged weights without refreshing BatchNorm statistics. [MLP at seed 42 and H3 KAN at seeds 43 and 44][archive] used the refresh. [PR 4][sync] puts the whole network in training mode during the refresh and [reuses the training loader][pass]. This enables random transformations and [dropout before the projection BatchNorm][drop]. The extra pass can consume randomness that affects subsequent epochs. For a new paired experiment, freeze one policy for both heads. A reproducible choice is a separate, fixed-order loader over training images with deterministic preprocessing and only BatchNorm modules in training mode during the refresh. Store the calibration image IDs and batch boundaries. Treat that policy as a new protocol.

**Randomness and output isolation.** In [PR 3][seed], the CLI seed initializes random number generators, while model construction reads `KAN_CONFIG['seed']`. The [experiment name][paths] omits the seed. [The archived multi-seed driver][multi] already sets both dataset and KAN seeds and isolates run directories for seeds 43 and 44. This limits the scope of the CLI concern. The [MLP code][mlp] reseeds after head initialization, and [the KAN loader][loader] has no dedicated generator. Equal recorded seeds alone cannot establish equal sample order. In each new pair, load a shared initial backbone, store its tensor digest, isolate sampler and augmentation generators, and compare per-epoch image order and augmentation traces. Give every configuration, head, seed and replicate a distinct output directory.

**Parameter budgets.** The archived [H3 KAN][kanparams] and [H3 MLP][mlpparams] have 98,600 and 98,563 total parameters, respectively. Their trainable counts are 95,456 and 98,563. Describe these as matched approximately on total parameter count. Report measured resource use separately. MLP hidden widths are 203 for H1 and 267 for H3 according to the [loader][mlploader]. The [MLP parameter report][mlp] mirrors its count into a compatibility field named `kan`. Count the head only once.

## Data and decision checks

- **Split identity.** The historical 4,000-image test is contained in historical validation. The separate [IVANO-03 candidate set][ivano] has zero recorded COCO ID, Flickr ID and exact digest matches against the historical splits. On the archived files, all 4,000 candidate records match the VWW-KOS-01 manifest by labeled filename, COCO ID and Flickr ID. The 4,830 validation and 4,000 candidate records share zero COCO IDs and zero recorded JPEG SHA-256 digests. Both prediction tables agree with their manifests by filename, COCO ID and label. The [manifest check][manifest] covers validation and candidate test. In this study we also [checked the pinned training trees](../src/training_ids.py). All 100,000 training IDs were unique and [disjoint](../outputs/split_audit.json) from validation and the candidate test. This checks IDs in the source dataset. Exact historical loader order and perceptual near-duplicates remain unverified. Reserve a new confirmation sample before further policy selection.
- **Split labels.** [PR 3][split3] and [PR 4][split4] return the supplied split name for an explicit evaluation directory, even if it resolves to validation or the legacy test. Reject inconsistent arguments, resolve aliases, verify manifest identity and fail on an absent requested holdout. This interface risk does not invalidate the checked candidate manifest.
- **Decision thresholds.** Recomputing [maximum validation F1][threshold] from the archived CSV gave a unique maximizing score for each of the ten runs. Compared with the archived run metadata, the binary decisions differed for validation COCO ID 151338 in H2 seed 44 and ID 342377 in H3 seed 43. There were zero changed decisions on the 4,000 original test inputs for each model. H3 seed 42 gives 0.488963273584 from the CSV and 0.488963201851 from metadata. Preserve both sources. Record the full precision value used for each experiment and apply the same comparison convention to both orientations.
- **Export and numerical equivalence.** [PR 4 export][export] can store a fallback as an optimized threshold, and batch export derives a common output path for inputs in one folder. Test missing and genuine optimized thresholds separately, including a default of 0.37, and reject output collisions before writing. The [edge checker][edge] has an absolute tolerance of 1e-12 and compares confusion matrices. For cross-platform replay, retain the strict comparison and report the maximum score deviation, changed decisions and their IDs at each threshold. Matching aggregate counts can conceal different individual decisions.
- **Paths and restarts.** [Both archived training drivers][driver] infer the repository root using `parents[2]` in their historical layout. Inside `scripts/snapshots` that resolves to the evidence package. Resolve the code root explicitly and record the actual imported module paths. In PR 4 the [checkpoint][checkpoint] can contain averaged weights alongside optimizer state from the live model. The [restart path][restart] initializes a new run. Exact continuation would also require the live weights, EMA shadow, optimizer, scheduler, epoch, sampler and random states.

## Interpretation for reflection experiments

For each model and image, preserve the two scores and apply the repeat policy independently to each incoming orientation. Each direction may use only its own first score to trigger a second pass. Report newly consistent correct and newly consistent incorrect pairs separately, alongside false positives, misses and realized repeat rates. A lower disagreement rate can coexist with more consistently wrong pairs.

The archived H1 edge table supports comparisons on original images. The [new precision comparisons](../outputs/precision.csv) include both orientations for the same IDs. The [block exclusion study](../outputs/mixed.csv) is exploratory. The [timing sample](../outputs/timing_summary.csv) measures CPU model calls. No energy or embedded hardware measurements were made.

For new H3 comparisons, train both heads under the same protocol at seeds 42, 43 and 44. Report paired per-seed estimates and resample image IDs jointly across all model outputs. The historical pilot can motivate the comparison. A new series and a held-out evaluation are needed to attribute an effect to the classifier family.

[archive]: https://github.com/LATVIK/kan-image-iot/blob/968c91ecb0dc17670c297cd0e2ffdc2302be140e/reproducibility/vww-kos-01/README.md#L56-L75
[weights]: https://github.com/LATVIK/kan-image-iot/releases/tag/vww-kos-01-weights
[ivano]: https://github.com/KuznetsovKarazin/kan-image-iot/blob/6cefe6211157227da189a5d3582bf93e7aa7d8cb/reproducibility/ivano-03/README.md#L30-L42
[h3cfg]: https://github.com/LATVIK/kan-image-iot/blob/968c91ecb0dc17670c297cd0e2ffdc2302be140e/reproducibility/vww-kos-01/configs/h3_seed42_resolved_config.json#L72-L82
[legacykan]: https://github.com/LATVIK/kan-image-iot/blob/968c91ecb0dc17670c297cd0e2ffdc2302be140e/reproducibility/vww-kos-01/scripts/snapshots/kan_model_stage3_9512a4aec.py#L451-L487
[legacyloss]: https://github.com/LATVIK/kan-image-iot/blob/968c91ecb0dc17670c297cd0e2ffdc2302be140e/reproducibility/vww-kos-01/scripts/snapshots/train_stage3_9512a4aec.py#L626-L641
[mlp]: https://github.com/LATVIK/kan-image-iot/blob/968c91ecb0dc17670c297cd0e2ffdc2302be140e/reproducibility/vww-kos-01/scripts/snapshots/exp1_cnn_mlp.py#L98-L164
[legacyema]: https://github.com/LATVIK/kan-image-iot/blob/968c91ecb0dc17670c297cd0e2ffdc2302be140e/reproducibility/vww-kos-01/scripts/snapshots/train_stage3_9512a4aec.py#L672-L681
[sync]: https://github.com/LATVIK/kan-image-iot/blob/5b3c0cbd21b879156686d412299607bb2e570f15/src/train.py#L241-L267
[pass]: https://github.com/LATVIK/kan-image-iot/blob/5b3c0cbd21b879156686d412299607bb2e570f15/src/train.py#L725-L730
[drop]: https://github.com/LATVIK/kan-image-iot/blob/5b3c0cbd21b879156686d412299607bb2e570f15/src/models/kan_model.py#L153-L160
[seed]: https://github.com/LATVIK/kan-image-iot/blob/9608eb477e624aa68e78411d9107c2aadb8edbc8/src/train.py#L877-L942
[paths]: https://github.com/LATVIK/kan-image-iot/blob/9608eb477e624aa68e78411d9107c2aadb8edbc8/config.py#L158-L183
[multi]: https://github.com/LATVIK/kan-image-iot/blob/968c91ecb0dc17670c297cd0e2ffdc2302be140e/reproducibility/vww-kos-01/scripts/snapshots/exp2_multiseed.py#L115-L147
[loader]: https://github.com/LATVIK/kan-image-iot/blob/5b3c0cbd21b879156686d412299607bb2e570f15/src/train.py#L1030-L1038
[kanparams]: https://github.com/LATVIK/kan-image-iot/blob/968c91ecb0dc17670c297cd0e2ffdc2302be140e/reproducibility/vww-kos-01/results/stage3_val_summary.json#L473-L485
[mlpparams]: https://github.com/LATVIK/kan-image-iot/blob/968c91ecb0dc17670c297cd0e2ffdc2302be140e/reproducibility/vww-kos-01/results/followup/exp1_h3_mlp.json#L1-L14
[mlploader]: https://github.com/LATVIK/kan-image-iot/blob/968c91ecb0dc17670c297cd0e2ffdc2302be140e/reproducibility/vww-kos-01/scripts/model_zoo.py#L169-L177
[manifest]: https://github.com/LATVIK/kan-image-iot/blob/968c91ecb0dc17670c297cd0e2ffdc2302be140e/reproducibility/vww-kos-01/scripts/verify_manifests.py#L31-L73
[split3]: https://github.com/LATVIK/kan-image-iot/blob/9608eb477e624aa68e78411d9107c2aadb8edbc8/src/analyze.py#L311-L336
[split4]: https://github.com/LATVIK/kan-image-iot/blob/5b3c0cbd21b879156686d412299607bb2e570f15/src/analyze.py#L243-L268
[threshold]: https://github.com/LATVIK/kan-image-iot/blob/968c91ecb0dc17670c297cd0e2ffdc2302be140e/reproducibility/vww-kos-01/scripts/recompute_tables_and_stats.py#L69-L73
[export]: https://github.com/LATVIK/kan-image-iot/blob/5b3c0cbd21b879156686d412299607bb2e570f15/src/export_deploy.py#L164-L224
[edge]: https://github.com/LATVIK/kan-image-iot/blob/968c91ecb0dc17670c297cd0e2ffdc2302be140e/reproducibility/vww-kos-01/scripts/reproduce_edge_eval.py#L292-L305
[driver]: https://github.com/LATVIK/kan-image-iot/blob/968c91ecb0dc17670c297cd0e2ffdc2302be140e/reproducibility/vww-kos-01/scripts/snapshots/exp1_cnn_mlp.py#L39-L52
[checkpoint]: https://github.com/LATVIK/kan-image-iot/blob/5b3c0cbd21b879156686d412299607bb2e570f15/src/train.py#L752-L795
[restart]: https://github.com/LATVIK/kan-image-iot/blob/5b3c0cbd21b879156686d412299607bb2e570f15/src/train.py#L1062-L1074
