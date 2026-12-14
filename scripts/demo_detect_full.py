"""Detect flowers on full-resolution frames for presentation overlays.

The detectors train on 640 px tiles cut on a 512 px stride (s2_tile.py), so a
full frame is cut the same way, each tile predicted, and duplicates from the
128 px overlaps merged: a lower-scoring instance whose mask overlaps a kept one
by more than --dup of its own area is dropped.

Writes per image: <stem>.jpg (overlay, masks filled + outlined) and
<stem>.json (count, scores, boxes), and optionally the raw image downscaled.

    python scripts/demo_detect_full.py --weights results/real_kfold/fold0_mix4_train_all/train/model_final.pth \
        --out results/demo_2026-12-16/basler IMG [IMG ...]
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from detectron2 import model_zoo
from detectron2.config import get_cfg
from detectron2.engine import DefaultPredictor

TILE, STRIDE = 640, 512
COLOR = (255, 0, 255)  # BGR magenta: stands out against white petals and green leaves


def predictor(weights, thr, device):
    cfg = get_cfg()
    cfg.merge_from_file(model_zoo.get_config_file("COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml"))
    cfg.MODEL.ROI_HEADS.NUM_CLASSES = 1
    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = thr
    cfg.MODEL.WEIGHTS = str(weights)
    cfg.MODEL.DEVICE = device
    cfg.INPUT.MIN_SIZE_TEST = TILE
    cfg.INPUT.MAX_SIZE_TEST = TILE
    return DefaultPredictor(cfg)


def detect(pred, img, dup):
    h, w = img.shape[:2]
    ph = max(TILE, int(np.ceil((h - TILE) / STRIDE)) * STRIDE + TILE)
    pw = max(TILE, int(np.ceil((w - TILE) / STRIDE)) * STRIDE + TILE)
    pad = np.zeros((ph, pw, 3), img.dtype)
    pad[:h, :w] = img
    found = []  # (score, x0, y0, tile-local mask)
    for y in range(0, ph - TILE + 1, STRIDE):
        for x in range(0, pw - TILE + 1, STRIDE):
            inst = pred(pad[y:y + TILE, x:x + TILE])["instances"].to("cpu")
            for m, s in zip(inst.pred_masks.numpy(), inst.scores.numpy()):
                if m.any():
                    found.append((float(s), x, y, m))
    found.sort(key=lambda t: -t[0])
    cover = np.zeros((ph, pw), np.int32)  # id of the kept instance owning each pixel (0 = none)
    kept = []
    for s, x, y, m in found:
        region = cover[y:y + TILE, x:x + TILE]
        if (region[m] > 0).mean() > dup:
            continue
        kept.append((s, x, y, m))
        region[m & (region == 0)] = len(kept)
    return kept, cover[:h, :w]


def draw(img, cover, alpha=0.45):
    out = img.copy()
    fg = cover > 0
    out[fg] = (out[fg] * (1 - alpha) + np.array(COLOR) * alpha).astype(np.uint8)
    edge = (cv2.dilate((cover > 0).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & ~fg
    # outline between instances as well: pixels where the owner changes
    diff = np.zeros_like(fg)
    diff[:, 1:] |= cover[:, 1:] != cover[:, :-1]
    diff[1:, :] |= cover[1:, :] != cover[:-1, :]
    t = max(1, img.shape[1] // 1500)
    edge = cv2.dilate((edge | (diff & fg)).astype(np.uint8), np.ones((t, t), np.uint8)) > 0
    out[edge] = COLOR
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images", nargs="+", type=Path)
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--thr", type=float, default=0.5)
    ap.add_argument("--dup", type=float, default=0.5)
    ap.add_argument("--max-side", type=int, default=3840, help="downscale written images to this long side")
    ap.add_argument("--scale", type=float, default=1.0, help="resize input before tiling (match training pixel size)")
    ap.add_argument("--save-raw", action="store_true")
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    pred = predictor(a.weights, a.thr, a.device)
    a.out.mkdir(parents=True, exist_ok=True)
    for p in a.images:
        img = cv2.imread(str(p))
        if a.scale != 1.0:
            img = cv2.resize(img, None, fx=a.scale, fy=a.scale, interpolation=cv2.INTER_CUBIC if a.scale > 1 else cv2.INTER_AREA)
        kept, cover = detect(pred, img, a.dup)
        over = draw(img, cover)
        f = min(1.0, a.max_side / max(img.shape[:2]))
        small = lambda im: cv2.resize(im, None, fx=f, fy=f, interpolation=cv2.INTER_AREA) if f < 1 else im
        cv2.imwrite(str(a.out / f"{p.stem}.jpg"), small(over), [cv2.IMWRITE_JPEG_QUALITY, 92])
        if a.save_raw:
            cv2.imwrite(str(a.out / f"{p.stem}_raw.jpg"), small(img), [cv2.IMWRITE_JPEG_QUALITY, 92])
        json.dump({"image": str(p), "weights": str(a.weights), "thr": a.thr, "count": len(kept),
                   "scores": [round(s, 3) for s, *_ in kept]}, open(a.out / f"{p.stem}.json", "w"))
        print(f"{p.name}: {len(kept)} flowers", flush=True)


if __name__ == "__main__":
    main()
