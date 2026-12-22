"""Sharpness and noise of a tile set, to calibrate the camera model against the
real Basler tiles.

edge   10-90 % rise width (px) of the luminance profile across flower mask
       boundaries: median over instances, and the IQR across instances (depth of
       field spreads it).
detail variance of a difference of Gaussians (sigma 0.7 vs 1.5): fine texture.
noise  median absolute deviation of the 3x3-median residual in flat regions
       (local gradient in the lowest 20 %), 8-bit units.

    python scripts/analysis/camera_sharpness.py \
        real=data/processed/basler_batch/annotations/real_test_interior.json:data/processed/basler_batch/real_test \
        render=results/tree_ab/ds_sapling_chunks/p00/coco_annotations.json:results/tree_ab/ds_sapling_chunks/p00
"""
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from pycocotools import mask as mask_util
from scipy.ndimage import binary_erosion, gaussian_filter, map_coordinates


def edge_widths(gray, anns, rng):
    H, W = gray.shape
    out = []
    t = np.linspace(-8, 8, 65)
    for a in anns:
        seg = a["segmentation"]
        if isinstance(seg, list):
            seg = mask_util.merge(mask_util.frPyObjects(seg, H, W))
        elif isinstance(seg["counts"], list):
            seg = mask_util.frPyObjects(seg, H, W)
        m = mask_util.decode(seg).astype(bool)
        if m.sum() < 300:
            continue
        sm = gaussian_filter(m.astype(np.float32), 2.0)
        gy, gx = np.gradient(sm)
        ys, xs = np.nonzero(m & ~binary_erosion(m))
        if len(ys) < 20:
            continue
        ws = []
        for i in rng.choice(len(ys), min(80, len(ys)), replace=False):
            y, x = ys[i], xs[i]
            n = np.array([gy[y, x], gx[y, x]])
            nn = np.linalg.norm(n)
            if nn < 1e-3:
                continue
            n /= nn
            prof = map_coordinates(gray, [y + t * n[0], x + t * n[1]], order=1, mode="nearest")
            lo, hi = prof[:8].mean(), prof[-8:].mean()
            if abs(hi - lo) < 25:
                continue
            p = np.maximum.accumulate((prof - lo) / (hi - lo))
            t10, t90 = t[np.argmax(p >= 0.1)], t[np.argmax(p >= 0.9)]
            if t90 > t10:
                ws.append(t90 - t10)
        if len(ws) >= 5:
            out.append(float(np.median(ws)))
    return out


def noise_mad(gray):
    g8 = gray.astype(np.uint8)
    res = gray - cv2.medianBlur(g8, 3).astype(np.float32)
    grad = cv2.GaussianBlur(np.hypot(*np.gradient(gaussian_filter(gray, 1.5))), (0, 0), 3)
    flat = grad <= np.percentile(grad, 20)
    return float(np.median(np.abs(res[flat])) * 1.4826)


def measure(ann_path, image_root, n_images=60, seed=0):
    coco = json.loads(Path(ann_path).read_text())
    by = {}
    for a in coco["annotations"]:
        by.setdefault(a["image_id"], []).append(a)
    images = [im for im in coco["images"] if im["id"] in by]
    random.Random(seed).shuffle(images)
    rng = np.random.default_rng(seed)
    widths, detail, noise = [], [], []
    for im in images[:n_images]:
        gray = np.asarray(Image.open(Path(image_root) / im["file_name"]).convert("L"), dtype=np.float32)
        widths += edge_widths(gray, by[im["id"]], rng)
        detail.append(float(np.var(gaussian_filter(gray, 0.7) - gaussian_filter(gray, 1.5))))
        noise.append(noise_mad(gray))
    w = np.array(widths)
    return dict(instances=len(w), edge=float(np.median(w)), edge_q25=float(np.percentile(w, 25)),
                edge_q75=float(np.percentile(w, 75)), detail=float(np.median(detail)), noise=float(np.median(noise)))


def main():
    for spec in sys.argv[1:]:
        name, paths = spec.split("=", 1)
        ann, root = paths.split(":", 1)
        r = measure(ann, root)
        print(f"{name:28s} n={r['instances']:4d}  edge {r['edge']:.2f} px (IQR {r['edge_q25']:.2f}-{r['edge_q75']:.2f})"
              f"  detail {r['detail']:5.1f}  noise {r['noise']:.2f}", flush=True)


if __name__ == "__main__":
    main()
