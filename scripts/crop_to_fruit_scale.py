"""Crop rendered YOLO-seg images so fruitlets match a target size relative to the image.

Wrist renders show fruitlets at a median 1.1 % of the image width; FEM (RealSense
640x480) shows them at 5.9 %. Each crop is centred (with jitter) on a random
fruitlet of at least --min-px pixels and sized so that fruitlet spans a width
fraction drawn from --target (lo hi), at the output aspect ratio; crops are
resized to --out-size. Instance masks are rasterised from the YOLO polygons,
cropped and re-traced, so instances cut by the crop edge keep their visible part.

    python scripts/crop_to_fruit_scale.py data/processed/yolo/fruitlet_look_s61 \
        data/processed/yolo/fruitlet_look_crop_s61 --crops 4
"""
import argparse
import random
from pathlib import Path

import cv2
import numpy as np


def load_polys(lbl, w, h):
    out = []
    if not lbl.exists():
        return out
    for line in lbl.read_text().splitlines():
        v = line.split()
        if len(v) < 7:
            continue
        p = np.array(v[1:], np.float32).reshape(-1, 2) * [w, h]
        out.append((int(v[0]), p))
    return out


def crop_split(src, dst, split, a, rng):
    (dst / "images" / split).mkdir(parents=True, exist_ok=True)
    (dst / "labels" / split).mkdir(parents=True, exist_ok=True)
    ow, oh = a.out_size
    n_img = n_inst = 0
    for ip in sorted((src / "images" / split).iterdir()):
        img = cv2.imread(str(ip))
        if img is None:
            continue
        h, w = img.shape[:2]
        polys = load_polys(src / "labels" / split / (ip.stem + ".txt"), w, h)
        big = [p for _, p in polys if np.ptp(p[:, 0]) >= a.min_px]
        if not big:
            continue
        for k in range(a.crops):
            p = rng.choice(big)
            fw = max(np.ptp(p[:, 0]), np.ptp(p[:, 1]))
            cw = fw / rng.uniform(*a.target)
            cw = float(np.clip(cw, a.min_crop, min(w, h * ow / oh)))
            ch = cw * oh / ow
            cx, cy = p.mean(0) + rng.uniform(-0.3, 0.3, 2) * [cw, ch]
            x0 = int(np.clip(cx - cw / 2, 0, w - cw))
            y0 = int(np.clip(cy - ch / 2, 0, h - ch))
            x1, y1 = x0 + int(cw), y0 + int(ch)
            crop = cv2.resize(img[y0:y1, x0:x1], (ow, oh), interpolation=cv2.INTER_AREA)
            if a.desat:
                hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV).astype(np.float32)
                hsv[..., 1] *= rng.uniform(*a.desat)
                crop = cv2.cvtColor(hsv.clip(0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR)
            sx, sy = ow / (x1 - x0), oh / (y1 - y0)
            lines = []
            for cls, q in polys:
                if q[:, 0].max() < x0 or q[:, 0].min() > x1 or q[:, 1].max() < y0 or q[:, 1].min() > y1:
                    continue
                qq = (q - [x0, y0]) * [sx, sy]
                m = np.zeros((oh, ow), np.uint8)
                cv2.fillPoly(m, [qq.round().astype(np.int32)], 1)
                if m.sum() < a.min_area:
                    continue
                cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                c = max(cs, key=cv2.contourArea).reshape(-1, 2)
                if len(c) < 3 or max(np.ptp(c[:, 0]), np.ptp(c[:, 1])) < a.min_width:
                    continue
                c = c.astype(np.float32) / [ow, oh]
                lines.append(f"{cls} " + " ".join(f"{x:.5f} {y:.5f}" for x, y in c))
            if not lines:
                continue
            name = f"{ip.stem}_c{k}"
            cv2.imwrite(str(dst / "images" / split / f"{name}.jpg"), crop, [cv2.IMWRITE_JPEG_QUALITY, 92])
            (dst / "labels" / split / f"{name}.txt").write_text("\n".join(lines) + "\n")
            n_img += 1
            n_inst += len(lines)
    print(f"{split}: {n_img} crops, {n_inst} instances")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path)
    ap.add_argument("dst", type=Path)
    ap.add_argument("--crops", type=int, default=4, help="crops per image")
    ap.add_argument("--target", type=float, nargs=2, default=(0.03, 0.10),
                    help="width fraction of the centred fruitlet (FEM p10-p90: 0.031-0.102)")
    ap.add_argument("--out-size", type=int, nargs=2, default=(640, 480))
    ap.add_argument("--min-px", type=float, default=12.0, help="centre only on fruitlets this wide (px)")
    ap.add_argument("--min-crop", type=float, default=160.0)
    ap.add_argument("--min-area", type=int, default=20, help="drop cut instances below this many px")
    ap.add_argument("--desat", type=float, nargs=2, default=None,
                    help="whole-crop HSV saturation multiplier range (FEM images: mean sat 46 vs renders 81-91)")
    ap.add_argument("--min-width", type=float, default=0.0,
                    help="drop instances narrower than this (output px); FEM labels: 2 %% below 15 px, "
                         "renders 29 %% (far background fruitlets nobody labels in FEM)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    nrng = np.random.default_rng(a.seed)

    class R:  # random.choice for lists, numpy uniform for vectors
        choice = staticmethod(rng.choice)

        @staticmethod
        def uniform(lo, hi, n=None):
            return nrng.uniform(lo, hi, n) if n else float(nrng.uniform(lo, hi))

    for split in ("train", "val"):
        if (a.src / "images" / split).exists():
            crop_split(a.src, a.dst, split, a, R)


if __name__ == "__main__":
    main()
