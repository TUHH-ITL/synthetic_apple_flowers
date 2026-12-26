"""Compare image appearance of real and rendered fruitlet datasets.

Per image: mean luminance (Rec.601 Y, 0-255), fraction of pixels with any
channel >= 250 (clipping), and inside the fruitlet masks the median
hue/saturation/value plus mean G-R and B-R. Reads YOLO-seg splits
(images/<split>, labels/<split>, polygons normalised).

Output: one JSON with per-dataset summaries and per-image rows, and a short
table on stdout. Used to pick exposure offset / HDRI pool for fruitlet
renders before spending GPU time.

    python scripts/fruitlet_appearance_stats.py --out results/fruitlet/appearance_stats.json \
        fem=data/processed/yolo/fruitlet_fem:val close=data/processed/yolo/fruitlet_close_s61:train
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def mask_from_label(lbl_path, h, w):
    m = np.zeros((h, w), np.uint8)
    if not lbl_path.exists():
        return m
    for line in lbl_path.read_text().splitlines():
        v = line.split()
        if len(v) < 7:
            continue
        pts = np.array(v[1:], np.float32).reshape(-1, 2) * [w, h]
        cv2.fillPoly(m, [pts.round().astype(np.int32)], 1)
    return m


def image_stats(img_path, lbl_path):
    bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    if bgr is None:
        return None
    h, w = bgr.shape[:2]
    f = bgr.astype(np.float32)
    y = 0.114 * f[..., 0] + 0.587 * f[..., 1] + 0.299 * f[..., 2]
    row = {
        "image": img_path.name,
        "lum_mean": float(y.mean()),
        "lum_p95": float(np.percentile(y, 95)),
        "clip_frac": float((bgr.max(axis=2) >= 250).mean()),
        "sat_mean": float(cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)[..., 1].mean()),
    }
    m = mask_from_label(lbl_path, h, w).astype(bool)
    row["mask_frac"] = float(m.mean())
    if m.sum() >= 50:
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)[m]
        px = f[m]
        row.update(
            fr_hue=float(np.median(hsv[:, 0])) * 2.0,  # degrees
            fr_sat=float(np.median(hsv[:, 1])),
            fr_val=float(np.median(hsv[:, 2])),
            fr_g_minus_r=float((px[:, 1] - px[:, 2]).mean()),
            fr_b_minus_r=float((px[:, 0] - px[:, 2]).mean()),
            fr_clip=float((bgr[m].max(axis=1) >= 250).mean()),
            fr_over_bg_lum=float(y[m].mean() / max(y[~m].mean(), 1e-3)),
        )
    return row


def summarise(rows):
    keys = sorted({k for r in rows for k in r if k != "image"})
    out = {"n": len(rows)}
    for k in keys:
        v = np.array([r[k] for r in rows if k in r], np.float64)
        if len(v):
            out[k] = {"median": float(np.median(v)), "p10": float(np.percentile(v, 10)),
                      "p90": float(np.percentile(v, 90))}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("datasets", nargs="+", help="name=yolo_root:split")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-images", type=int, default=200)
    a = ap.parse_args()
    res = {}
    for spec in a.datasets:
        name, rest = spec.split("=", 1)
        root, split = rest.rsplit(":", 1)
        root = Path(root)
        imgs = sorted((root / "images" / split).iterdir())[: a.max_images]
        rows = []
        for p in imgs:
            r = image_stats(p, root / "labels" / split / (p.stem + ".txt"))
            if r:
                rows.append(r)
        res[name] = {"summary": summarise(rows), "rows": rows}
    Path(a.out).write_text(json.dumps(res, indent=1))
    cols = ["lum_mean", "clip_frac", "sat_mean", "fr_hue", "fr_sat", "fr_val",
            "fr_g_minus_r", "fr_b_minus_r", "fr_clip", "fr_over_bg_lum"]
    print("dataset".ljust(12) + "".join(c.rjust(15) for c in cols))
    for name, d in res.items():
        s = d["summary"]
        print(name.ljust(12) + "".join(
            (f"{s[c]['median']:.3f}" if c in s else "-").rjust(15) for c in cols))


if __name__ == "__main__":
    main()
