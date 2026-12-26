"""Read-only validation error anatomy for Stage 3.0 scouting.

STRICT LEAKAGE GUARD:
- Reads ONLY val_filenames, val_y_true, val_logits, val_p_person from
  experiment_data/baseline_predictions.npz.
- Cross-references ONLY data/processed/vww/annotations/instances_val.json and
  images under data/processed/vww_subset/val/{person,no_person}.
- Never reads independent_test_* keys or data/raw/coco-pilot.
"""

import json
import os
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path("/home/dev/projects/StudyProjects/kan-image-iot")
NPZ_PATH = REPO / "experiment_data" / "baseline_predictions.npz"
VAL_ANN_PATH = REPO / "data" / "processed" / "vww" / "annotations" / "instances_val.json"
VAL_IMG_DIR = REPO / "data" / "processed" / "vww_subset" / "val"
OUT_JSON = REPO / "experiment_data" / "stage3_research" / "scout_val_errors.json"

ALLOWED_KEYS = ("val_filenames", "val_y_true", "val_logits", "val_p_person")


def confusion(y_true, p, thr):
    y_pred = (p >= thr).astype(np.int64)
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    acc = (tp + tn) / len(y_true)
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    spec = tn / (tn + fp) if (tn + fp) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return dict(threshold=thr, tn=tn, fp=fp, fn=fn, tp=tp, acc=acc, precision=prec, recall=rec, specificity=spec, f1=f1)


def roc_auc_score_np(y_true, scores):
    # Exact rank-based Mann-Whitney U AUC (no sklearn needed)
    pos = scores[y_true == 1]
    neg = scores[y_true == 0]
    order = np.argsort(scores)
    ranks = np.empty_like(order, dtype=np.float64)
    s_sorted = scores[order]
    n = len(scores)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and s_sorted[j + 1] == s_sorted[i]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = avg_rank
        i = j + 1
    n_pos = len(pos)
    n_neg = len(neg)
    sum_ranks_pos = ranks[y_true == 1].sum()
    return float((sum_ranks_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def main():
    with np.load(NPZ_PATH, allow_pickle=False) as d:
        fns = d["val_filenames"].astype(str)
        y = d["val_y_true"].astype(np.int64)
        logits = d["val_logits"].astype(np.float64)
        p = d["val_p_person"].astype(np.float64)

    assert len(fns) == 4830
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    print(f"Loaded val: N={len(fns)}, person={n_pos}, no_person={n_neg}")
    print(f"p_person range: [{p.min():.6f}, {p.max():.6f}], mean={p.mean():.4f}")
    auc = roc_auc_score_np(y, p)
    brier = float(np.mean((p - y) ** 2))
    print(f"val ROC-AUC={auc:.6f}, Brier={brier:.6f}")

    # Check softmax consistency with logits
    lg_shift = logits - logits.max(axis=1, keepdims=True)
    sm = np.exp(lg_shift) / np.exp(lg_shift).sum(axis=1, keepdims=True)
    max_p_diff = float(np.max(np.abs(sm[:, 1] - p)))
    print(f"max |softmax(val_logits)[:,1] - val_p_person| = {max_p_diff:.2e}")

    # Confusion matrices
    cm_05 = confusion(y, p, 0.5)
    cm_opt = confusion(y, p, 0.378548)
    print("CM @ 0.5:", cm_05)
    print("CM @ 0.378548:", cm_opt)

    # Calibration / ECE (10 equal-width bins)
    ece_bins = []
    ece = 0.0
    for b in range(10):
        lo, hi = b * 0.1, (b + 1) * 0.1
        m = (p >= lo) & (p < hi if b < 9 else p <= hi)
        cnt = int(m.sum())
        if cnt:
            mp = float(p[m].mean())
            my = float(y[m].mean())
            ece += (cnt / len(y)) * abs(mp - my)
            ece_bins.append(dict(bin=f"[{lo:.1f},{hi:.1f}]", n=cnt, mean_p=round(mp, 4), pos_rate=round(my, 4)))
    print(f"ECE(10 bins)={ece:.4f}")

    # Confidence breakdown
    pos_m = y == 1
    neg_m = y == 0
    pos_buckets = [
        ("confident_miss (<0.15)", p < 0.15),
        ("moderate_miss [0.15,0.30)", (p >= 0.15) & (p < 0.30)),
        ("borderline_miss [0.30,0.50)", (p >= 0.30) & (p < 0.50)),
        ("borderline_hit [0.50,0.55]", (p >= 0.50) & (p <= 0.55)),
        ("moderate_hit (0.55,0.85]", (p > 0.55) & (p <= 0.85)),
        ("confident_hit (>0.85)", p > 0.85),
    ]
    neg_buckets = [
        ("confident_tn (<0.15)", p < 0.15),
        ("moderate_tn [0.15,0.30)", (p >= 0.15) & (p < 0.30)),
        ("borderline_region [0.30,0.55]", (p >= 0.30) & (p <= 0.55)),
        ("moderate_fp (0.55,0.85]", (p > 0.55) & (p <= 0.85)),
        ("confident_fp (>0.85)", p > 0.85),
    ]
    print("\n--- Confidence Breakdown: person (y=1) ---")
    pos_conf_out = {}
    for name, m in pos_buckets:
        c = int((pos_m & m).sum())
        pct = 100.0 * c / n_pos
        pos_conf_out[name] = dict(count=c, pct=round(pct, 2))
        print(f"  {name:32s}: {c:4d} ({pct:5.2f}%)")

    print("\n--- Confidence Breakdown: no_person (y=0) ---")
    neg_conf_out = {}
    for name, m in neg_buckets:
        c = int((neg_m & m).sum())
        pct = 100.0 * c / n_neg
        neg_conf_out[name] = dict(count=c, pct=round(pct, 2))
        print(f"  {name:32s}: {c:4d} ({pct:5.2f}%)")

    # Cross-reference with instances_val.json
    with open(VAL_ANN_PATH) as f:
        coco = json.load(f)
    img_by_name = {img["file_name"]: img for img in coco["images"]}
    ann_by_id = {ann["image_id"]: ann["category_id"] for ann in coco["annotations"]}
    ann_keys = sorted({k for ann in coco["annotations"] for k in ann.keys()})

    widths = np.zeros(len(fns), dtype=np.int64)
    heights = np.zeros(len(fns), dtype=np.int64)
    matched = 0
    label_mismatch = 0
    for i, rel in enumerate(fns):
        base = os.path.basename(rel)
        rec = img_by_name.get(base)
        if rec is None:
            continue
        matched += 1
        widths[i] = rec["width"]
        heights[i] = rec["height"]
        if ann_by_id.get(rec["id"]) != int(y[i]):
            label_mismatch += 1
    print(f"\nMatched to instances_val.json: {matched}/{len(fns)}, label_mismatches={label_mismatch}")
    print(f"Annotation keys in instances_val.json: {ann_keys}")

    # Check actual aspect ratio and resolution distributions
    ar_wh = widths / heights
    ar_dist = np.maximum(widths / heights, heights / widths)  # distortion factor >= 1.0
    area_orig = widths * heights

    def bucket_table(title, mask_list):
        print(f"\n--- {title} ---")
        rows = []
        for label, m in mask_list:
            np_ = int((m & pos_m).sum())
            nn_ = int((m & neg_m).sum())
            if np_ + nn_ == 0:
                continue
            r05 = float((p[m & pos_m] >= 0.5).mean()) if np_ else float("nan")
            r38 = float((p[m & pos_m] >= 0.378548).mean()) if np_ else float("nan")
            fpr05 = float((p[m & neg_m] >= 0.5).mean()) if nn_ else float("nan")
            fpr38 = float((p[m & neg_m] >= 0.378548).mean()) if nn_ else float("nan")
            mp_pos = float(p[m & pos_m].mean()) if np_ else float("nan")
            mp_neg = float(p[m & neg_m].mean()) if nn_ else float("nan")
            print(
                f"  {label:24s} | pos={np_:4d} neg={nn_:4d} | Rec@0.5={r05*100:5.1f}% Rec@0.38={r38*100:5.1f}% mp1={mp_pos:.3f} | FPR@0.5={fpr05*100:4.1f}% FPR@0.38={fpr38*100:4.1f}% mp0={mp_neg:.3f}"
            )
            rows.append(dict(
                bucket=label, n_pos=np_, n_neg=nn_,
                recall_05=round(r05, 4), recall_03785=round(r38, 4), mean_p_pos=round(mp_pos, 4),
                fpr_05=round(fpr05, 4), fpr_03785=round(fpr38, 4), mean_p_neg=round(mp_neg, 4),
            ))
        return rows

    ar_buckets = bucket_table(
        "Aspect Ratio Distortion max(W/H, H/W) under square Resize(128,128)",
        [
            ("[1.00, 1.25) near-sq", (ar_dist >= 1.00) & (ar_dist < 1.25)),
            ("[1.25, 1.38) ~4:3", (ar_dist >= 1.25) & (ar_dist < 1.38)),
            ("[1.38, 1.60) ~3:2", (ar_dist >= 1.38) & (ar_dist < 1.60)),
            ("[1.60, 2.00) ~16:9", (ar_dist >= 1.60) & (ar_dist < 2.00)),
            (">= 2.00 extreme", ar_dist >= 2.00),
        ],
    )

    orient_buckets = bucket_table(
        "Orientation (W vs H)",
        [
            ("landscape (W/H > 1.1)", ar_wh > 1.1),
            ("near-sq (0.9..1.1)", (ar_wh >= 0.9) & (ar_wh <= 1.1)),
            ("portrait (W/H < 0.9)", ar_wh < 0.9),
        ],
    )

    res_buckets = bucket_table(
        "Original COCO pixel area (W*H)",
        [
            ("< 200k px", area_orig < 200_000),
            ("200k–260k px", (area_orig >= 200_000) & (area_orig < 260_000)),
            ("260k–300k px", (area_orig >= 260_000) & (area_orig < 300_000)),
            (">= 300k px (e.g.640x480)", area_orig >= 300_000),
        ],
    )

    # Image-level pixel proxies on actual val subset (brightness, contrast, JPEG bytes, grayscale check)
    mean_lum = np.zeros(len(fns), dtype=np.float64)
    std_lum = np.zeros(len(fns), dtype=np.float64)
    sat_mean = np.zeros(len(fns), dtype=np.float64)
    fsize = np.zeros(len(fns), dtype=np.int64)
    is_gray = np.zeros(len(fns), dtype=bool)
    for i, rel in enumerate(fns):
        fp_img = VAL_IMG_DIR / rel
        fsize[i] = fp_img.stat().st_size
        arr = np.asarray(Image.open(fp_img).convert("RGB"), dtype=np.float32) / 255.0
        lum = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
        mean_lum[i] = lum.mean()
        std_lum[i] = lum.std()
        cmax = arr.max(axis=-1)
        cmin = arr.min(axis=-1)
        sat = np.where(cmax > 1e-6, (cmax - cmin) / np.maximum(cmax, 1e-6), 0.0)
        sat_mean[i] = sat.mean()
        is_gray[i] = (cmax - cmin).max() < 0.04

    lum_buckets = bucket_table(
        "Mean Brightness (luminance 0..1)",
        [
            ("< 0.25 dark", mean_lum < 0.25),
            ("[0.25, 0.40)", (mean_lum >= 0.25) & (mean_lum < 0.40)),
            ("[0.40, 0.55)", (mean_lum >= 0.40) & (mean_lum < 0.55)),
            ("[0.55, 0.70)", (mean_lum >= 0.55) & (mean_lum < 0.70)),
            (">= 0.70 bright", mean_lum >= 0.70),
        ],
    )

    contrast_buckets = bucket_table(
        "Image Contrast (luminance std)",
        [
            ("< 0.16 low", std_lum < 0.16),
            ("[0.16, 0.22)", (std_lum >= 0.16) & (std_lum < 0.22)),
            ("[0.22, 0.28)", (std_lum >= 0.22) & (std_lum < 0.28)),
            (">= 0.28 high", std_lum >= 0.28),
        ],
    )

    gray_buckets = bucket_table(
        "Color vs near-grayscale (max RGB diff < 0.04)",
        [
            ("near-grayscale", is_gray),
            ("color", ~is_gray),
        ],
    )

    # JPEG size quartiles as clutter/entropy proxy
    q25, q50, q75 = np.quantile(fsize, [0.25, 0.50, 0.75])
    j_buckets = bucket_table(
        f"JPEG bytes (128x128 clutter proxy; Q25={int(q25)}, Q50={int(q50)}, Q75={int(q75)})",
        [
            ("Q1 simplest (<Q25)", fsize < q25),
            ("Q2 [Q25,Q50)", (fsize >= q25) & (fsize < q50)),
            ("Q3 [Q50,Q75)", (fsize >= q50) & (fsize < q75)),
            ("Q4 busiest (>=Q75)", fsize >= q75),
        ],
    )

    # Summary stats: TP vs FN vs TN vs FP
    print("\n--- Mean Image & Metadata Proxies by Outcome (@0.5) ---")
    pred05 = (p >= 0.5).astype(np.int64)
    outcome_stats = {}
    for name, m in [
        ("TN", (y == 0) & (pred05 == 0)),
        ("FP", (y == 0) & (pred05 == 1)),
        ("FN", (y == 1) & (pred05 == 0)),
        ("TP", (y == 1) & (pred05 == 1)),
    ]:
        s = dict(
            n=int(m.sum()),
            mean_p=round(float(p[m].mean()), 4),
            mean_ar_dist=round(float(ar_dist[m].mean()), 3),
            pct_extreme_ar=round(float((ar_dist[m] >= 1.6).mean() * 100), 1),
            mean_lum=round(float(mean_lum[m].mean()), 3),
            mean_contrast=round(float(std_lum[m].mean()), 3),
            mean_sat=round(float(sat_mean[m].mean()), 3),
            mean_jpeg_bytes=round(float(fsize[m].mean()), 0),
            mean_orig_area=round(float(area_orig[m].mean()), 0),
        )
        outcome_stats[name] = s
        print(f"  {name}: {s}")

    # Extreme aspect-ratio examples check (just counts)
    print(f"\nOriginal WxH unique top 8:")
    vals, cnts = np.unique([f"{w}x{h}" for w, h in zip(widths, heights)], return_counts=True)
    for v, c in sorted(zip(vals, cnts), key=lambda x: -x[1])[:8]:
        print(f"  {v}: {c}")

    # Saturation / max p stats
    print(f"\np_person quantiles (pos): {np.round(np.quantile(p[pos_m], [0.05,0.1,0.25,0.5,0.75,0.9,0.95]), 4)}")
    print(f"p_person quantiles (neg): {np.round(np.quantile(p[neg_m], [0.05,0.1,0.25,0.5,0.75,0.9,0.95]), 4)}")

    # Check logit distribution & bias
    ldiff = logits[:, 1] - logits[:, 0]
    print(f"logit_diff mean(all)={ldiff.mean():.4f}, median(all)={np.median(ldiff):.4f}, std={ldiff.std():.4f}")
    print(f"logit_diff mean(pos)={ldiff[pos_m].mean():.4f}, mean(neg)={ldiff[neg_m].mean():.4f}")
    print(f"logit_diff min={ldiff.min():.4f}, max={ldiff.max():.4f}")

    # Threshold sweep for accuracy & F1 on val
    best_acc = (0.0, 0.5)
    for t in np.linspace(0.05, 0.95, 181):
        a = ((p >= t).astype(np.int64) == y).mean()
        if a > best_acc[0]:
            best_acc = (float(a), float(t))
    print(f"Best val accuracy: {best_acc[0]*100:.2f}% at thr={best_acc[1]:.4f}")

    out = dict(
        n=len(fns), n_pos=n_pos, n_neg=n_neg,
        roc_auc=round(auc, 6), brier=round(brier, 6), ece_10=round(ece, 4),
        max_softmax_diff=max_p_diff,
        cm_05=cm_05, cm_0378548=cm_opt, best_acc_val=best_acc,
        ece_bins=ece_bins,
        pos_confidence=pos_conf_out, neg_confidence=neg_conf_out,
        matched_instances_val=matched, label_mismatches=label_mismatch,
        instances_val_ann_keys=ann_keys,
        aspect_ratio_distortion=ar_buckets,
        orientation=orient_buckets,
        orig_pixel_area=res_buckets,
        brightness=lum_buckets,
        contrast=contrast_buckets,
        color_vs_gray=gray_buckets,
        jpeg_clutter=j_buckets,
        outcome_stats_05=outcome_stats,
        logit_diff_stats=dict(
            mean_all=round(float(ldiff.mean()), 4),
            median_all=round(float(np.median(ldiff)), 4),
            std_all=round(float(ldiff.std()), 4),
            mean_pos=round(float(ldiff[pos_m].mean()), 4),
            mean_neg=round(float(ldiff[neg_m].mean()), 4),
            min=round(float(ldiff.min()), 4),
            max=round(float(ldiff.max()), 4),
        ),
    )
    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(f"\nSaved {OUT_JSON}")


if __name__ == "__main__":
    main()
