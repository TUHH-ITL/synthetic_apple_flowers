"""Composite transparent-sky renders over flower-free real Basler backgrounds.

The error analysis (scripts/analysis/error_analysis.py) found the synthetic-only
model's main failure on real tiles is false detections on bark, branch forks,
shade and blown-out sky: it never saw real non-flower texture. This puts real
texture behind every render.

  backgrounds: for each k-fold training tile of fold k (train_all only, so the
    fold's test frames never leak in), cut out every labelled flower and every
    white/pink pixel blob (only the nearest row is labelled, so unlabelled
    flowers are everywhere), dilate, and inpaint. Tiles that would be mostly
    inpainted are dropped.
  composite: for each tile of a --transparent-bg render, alpha-blend it over a
    random background of the fold (random flip, crop-and-rescale, mild
    brightness jitter) and write a copy of the dataset that build_ab_batch.py
    can take as it is.

    python scripts/real_backgrounds.py backgrounds --fold K --out DIR
    python scripts/real_backgrounds.py composite --render DS --backgrounds DIR --out DS_K [--seed S]
"""
import argparse
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
from pycocotools import mask as M

ROOT = Path(__file__).resolve().parents[1]
KF = ROOT / "data/processed/basler_kfold"
MAX_INPAINTED = 0.35  # drop a tile whose cut-out exceeds this share


def flower_like(img):
    """White or pink pixels bright enough to be petals, but not clipped sky."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0].astype(int), hsv[..., 1].astype(int), hsv[..., 2].astype(int)
    petal = (v > 150) & ((s < 45) | (h >= 140) | (h <= 8))
    sky = ((v > 235) & (s < 25)) | ((h >= 85) & (h <= 135) & (s >= 8))  # clipped or blue
    m = (petal & ~sky).astype(np.uint8)
    # Keep blobs the size of a flower, bud or cluster: not single glints, and
    # not the large pale areas an overcast sky or a cloud makes.
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    keep = np.zeros(n, bool)
    keep[1:] = (st[1:, cv2.CC_STAT_AREA] >= 30) & (st[1:, cv2.CC_STAT_AREA] <= 12000)
    return keep[lab]


def backgrounds(fold, out):
    out.mkdir(parents=True, exist_ok=True)
    gt = json.load(open(KF / f"fold{fold}/annotations/train_all.json"))
    by_img = {}
    for a in gt["annotations"]:
        by_img.setdefault(a["image_id"], []).append(a)
    kept = dropped = 0
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    for im in gt["images"]:
        img = cv2.imread(str(KF / "tiles" / im["file_name"]))
        h, w = img.shape[:2]
        cut = flower_like(img)
        for a in by_img.get(im["id"], []):
            seg = a["segmentation"]
            if isinstance(seg, list) or isinstance(seg.get("counts"), list):
                seg = M.frPyObjects(seg, h, w)
                seg = M.merge(seg) if isinstance(seg, list) else seg
            cut |= M.decode(seg).astype(bool)
        cut = cv2.dilate(cut.astype(np.uint8), k)
        if cut.mean() > MAX_INPAINTED:
            dropped += 1
            continue
        bg = cv2.inpaint(img, cut, 9, cv2.INPAINT_TELEA)
        cv2.imwrite(str(out / im["file_name"]), bg, [cv2.IMWRITE_JPEG_QUALITY, 95])
        kept += 1
    print(f"fold {fold}: {kept} backgrounds, {dropped} tiles dropped (> {MAX_INPAINTED:.0%} cut out)")


def random_background(files, size, rng):
    bg = cv2.imread(str(files[rng.integers(len(files))]))
    # Tiles at the frame edge carry black padding; keep only the image part.
    lit = bg.max(2) >= 8
    rows, cols = np.flatnonzero(lit.any(1)), np.flatnonzero(lit.any(0))
    bg = bg[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]
    if rng.random() < 0.5:
        bg = bg[:, ::-1]
    s = rng.uniform(0.6, 1.0)
    ch, cw = int(bg.shape[0] * s), int(bg.shape[1] * s)
    y, x = rng.integers(0, bg.shape[0] - ch + 1), rng.integers(0, bg.shape[1] - cw + 1)
    bg = cv2.resize(bg[y:y + ch, x:x + cw], size, interpolation=cv2.INTER_LINEAR)
    return np.clip(bg.astype(np.float32) * rng.uniform(0.8, 1.2), 0, 255)


def composite(render, bg_dir, out, seed):
    files = sorted(bg_dir.glob("*.jpg"))
    if not files:
        raise SystemExit(f"no backgrounds in {bg_dir}")
    out.mkdir(parents=True, exist_ok=True)
    for p in render.iterdir():  # everything but the images is shared as it is
        if p.name != "images" and not (out / p.name).exists():
            (out / p.name).symlink_to(p.resolve())
    (out / "images").mkdir(exist_ok=True)
    rng = np.random.default_rng(seed)
    n = no_alpha = 0
    for f in sorted((render / "images").glob("*.png")):
        img = cv2.imread(str(f), cv2.IMREAD_UNCHANGED)
        if img.ndim == 3 and img.shape[2] == 4:
            a = img[..., 3:].astype(np.float32) / 255.0
            bg = random_background(files, (img.shape[1], img.shape[0]), rng)
            img = (img[..., :3].astype(np.float32) * a + bg * (1 - a)).round().astype(np.uint8)
        else:
            no_alpha += 1
        cv2.imwrite(str(out / "images" / f.name), img)
        n += 1
    print(f"{out}: {n} tiles composited over {len(files)} backgrounds" + (f", {no_alpha} without alpha" if no_alpha else ""))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("backgrounds")
    b.add_argument("--fold", type=int, required=True)
    b.add_argument("--out", type=Path, required=True)
    c = sub.add_parser("composite")
    c.add_argument("--render", type=Path, required=True)
    c.add_argument("--backgrounds", type=Path, required=True)
    c.add_argument("--out", type=Path, required=True)
    c.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.cmd == "backgrounds":
        backgrounds(a.fold, a.out)
    else:
        composite(a.render, a.backgrounds, a.out, a.seed)


if __name__ == "__main__":
    main()
