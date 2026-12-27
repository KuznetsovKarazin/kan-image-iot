# External transfer sample

[Study protocol](../PROTOCOL.md) · [Frozen sample](../SAMPLE.md) · [Source checksums](shards.json) · [Prepared checksums](sample.json)

## Scope and labels

The source is the [Harvard-Edge Wake Vision test split](https://huggingface.co/datasets/Harvard-Edge/Wake-Vision/tree/bfa4325b0f695248c5c360ed6f83b0c9a133f093/data), revision `bfa4325b0f695248c5c360ed6f83b0c9a133f093`. We took every eighth physical shard starting with zero, retaining all records in those shards. They contain 6,971 of the 55,763 test records. This is a fixed systematic sample. It has no guarantee of representing the entire benchmark, other cameras or their class frequencies. No Wake Vision training or validation examples were used to set operating points.

| Zero-based shard | Label 1 | Label 0 | All records | Removed in sensitivity analysis |
|---:|---:|---:|---:|---:|
| 0 | 867 | 876 | 1,743 | 12 |
| 8 | 854 | 889 | 1,743 | 12 |
| 16 | 871 | 872 | 1,743 | 9 |
| 24 | 868 | 874 | 1,742 | 11 |
| Total | 3,460 | 3,511 | 6,971 | 44 |

The unmodified `person` field defines presence (1) or absence (0). [Banbury et al.](https://arxiv.org/html/2405.00892v5), Sections 3.1–3.2 and Table 2, describe the Open Images source, bounding-box filters, treatment of depictions and manual relabeling of validation and test images. The default Wake Vision generation rule for distant persons uses 5% of image area. The COCO/VWW experiments use a 0.5% cutoff on the annotation area. Transferring a fixed classifier therefore changes both the source and the interpretation of a positive example. The published 7.8% VWW and 2.2% Wake Vision validation/test label-error estimates came from separate small audits. Neither is an estimate on these particular images.

An exploratory check after selecting the shards reads two mutually exclusive fields. In [depictions.csv.gz](depictions.csv.gz), `person_depiction` copies the source field, and `other_depiction` copies `non-person_depiction`. The two flags sum to the source `depiction` value on every row. All 140 person depictions and 133 other depictions have label 0. The other 3,238 negatives have neither flag. No flag changes the binary target, model or thresholds.

## Identity and preparation

[manifest.csv.gz](manifest.csv.gz) records ASCII-sorted decimal Flickr photo IDs extracted from source filenames, official labels, filenames, zero-based shard and row indices, and SHA-256 digests of the prepared RGB arrays. Read IDs as strings or 64-bit integers. All 6,971 filenames separately matched the original URL basenames in the [Open Images test metadata](https://storage.googleapis.com/openimages/2018_04/test/test-images-with-rotation.csv). All IDs and all prepared RGB digests are distinct. The source filename extension is JPG, but all 6,971 embedded Parquet image payloads decoded as RGB PNG. We used the payload bytes directly, with no EXIF rotation, crop or JPEG re-encoding. Pillow 13.0.0 resized each decoded RGB image to 128 by 128 with LANCZOS. The resulting array has uint8 dtype, NHWC order and shape (6971, 128, 128, 3). The per-row digest covers its 49,152 contiguous bytes. The sample digest covers the entire NPY file, including its header.

## Overlap and sensitivity

We compared all 123,287 COCO 2014 train and validation Flickr IDs to the selected IDs. Twelve matched. Eight matched the historical 100,000-image training list and four correspond to COCO images outside the study. Seven of the eight training overlaps have the same supplied binary label. The remaining training overlap has different labels. None matched the validation, IVANO-03 or COCO confirmation lists by Flickr ID.

We separately checked the prepared pixels against 110,830 reference files, covering 100,000 training images, 4,830 validation images, 4,000 IVANO-03 images and 2,000 COCO confirmation images. Each reference was checked against its Git blob or manifest SHA-256 digest. No prepared RGB image matched exactly. For a perceptual screen, each 128-pixel view was converted to grayscale and resized to 9 by 8 using LANCZOS. We compared each column to its left neighbor using strict greater-than. We repeated this comparison on the reversed thumbnail and took the minimum Hamming distance across both orientations of both photos. A distance at most four marks a candidate. The screen can miss related scenes and flag unrelated images. A candidate is not proof of duplication.

The [sensitivity mask](exclusions.csv.gz) follows manifest order. The primary analysis includes all images. The sensitivity analysis keeps `exclude == 0` only. We excluded the union of previously used Flickr IDs, perceptual matches against the 110,830 references, and perceptual matches to previously retained Wake images in ASCII ID order. There were 44 reference dHash flags, including all eight training ID matches. One image also matched an earlier retained Wake image. That image was already flagged against COCO. The union contains 44 images, leaving 6,927 (3,438 positive and 3,489 negative). An unused COCO photo ID alone is not an exclusion. The mask records each component, exact RGB matching, the minimum reference distance and the minimum distance to earlier retained Wake images when available. [matches.csv](matches.csv) reports all 48 audit records, including the four unused COCO photo IDs.

## Reproduction

Run from `reproducibility/vww-reflection`. The offline check uses the Python standard library. It checks consistency across the frozen files and recomputes mask logic from reported distances. The pixel-level check below is needed to reproduce the distances.

```sh
python transfer/external/audit.py
```

For the external images use Python 3.12 with the following dependencies. The four pinned files total 1,976,171,274 bytes. The scripts cache shards as `0.parquet`, `8.parquet`, `16.parquet` and `24.parquet` under the specified working directory. Existing files are accepted only after SHA-256 and length checks. The output files include `images.npy`, `manifest.csv`, `sample.json` and `depictions.csv`. A failed decode, manifest mismatch or missing record stops reconstruction.

```sh
python -m pip install numpy==2.3.5 Pillow==13.0.0 pyarrow==25.0.1
python transfer/external/wake.py work/wake
python transfer/external/depictions.py work/wake
```

To rerun the sensitivity screen, prepare the original training index, validation and IVANO-03 files as in section 2 of [REPRODUCE.md](../../REPRODUCE.md). Prepare the 2,000 additional COCO files as in the [holdout guide](../../followup/holdout/README.md). The last command additionally verifies filenames against Open Images. Omit `--open-images work/oi_test.csv` only to skip that separate metadata check.

```sh
python -m pip install ijson==3.6.0 httpx==0.28.1
python followup/holdout/pixels.py work/holdout
curl -fL https://s3.amazonaws.com/images.cocodataset.org/annotations/annotations_trainval2014.zip -o work/instances.zip
curl -fL https://codeload.github.com/KuznetsovKarazin/kan-image-iot/zip/6cefe6211157227da189a5d3582bf93e7aa7d8cb -o work/base.zip
curl -fL https://storage.googleapis.com/openimages/2018_04/test/test-images-with-rotation.csv -o work/oi_test.csv
python transfer/external/screen.py work/instances.zip work/base.zip work/manifests work work/holdout work/wake --open-images work/oi_test.csv
```

## Source credits and use

The [Wake Vision dataset card](https://huggingface.co/datasets/Harvard-Edge/Wake-Vision/blob/bfa4325b0f695248c5c360ed6f83b0c9a133f093/README.md) credits the underlying [Open Images](https://storage.googleapis.com/openimages/web/download_v7.html) annotations to Google LLC under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The Wake Vision release by Colby Banbury and colleagues also lists CC BY 4.0. The changes here are subset selection, sorting, extraction of photo IDs, renaming of a tag, pixel digest generation and overlap flags. The [COCO Consortium](https://cocodataset.org/dataset/termsofuse.htm) supplies COCO annotations under CC BY 4.0. The Wake Vision card reports CC BY 2.0 for the underlying photographs with a qualification about checking rights for individual images. This directory redistributes no photographs. Original photographs and model weights have separate sources and conditions.
