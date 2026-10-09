"""Show mask candidates on occluded canopy instances, at real pixel size.

The isolated-blossom sheet cannot settle the choice: with nothing in front of
the flower there are no holes to fill and no crescents to rejoin, so every
candidate draws the same outline. The interesting instances are the ones a
leaf cuts in half. This pulls those out of a --raw-masks render and puts the
candidates side by side on them.

    python scripts/analysis/canopy_mask_sheet.py --ds <dir> --out sheet.png
"""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mask_candidates import reshape, _hull  # noqa: E402

CELL = 150
BG = np.array([60, 70, 60], float)


def largest(mask):
    labels, count = ndimage.label(mask)
    if count <= 1:
        return mask
    sizes = ndimage.sum(mask, labels, range(1, count + 1))
    return labels == (1 + int(np.argmax(sizes)))


def one_piece(mask, frac, limits):
    return ndimage.binary_fill_holes(largest(reshape(mask, frac, limits, 0.15)))


def hull_bridge(mask, frac, cap):
    """Bridge the instance's own pieces without reaching past the flower."""
    from mask_candidates import disk
    area = int(mask.sum())
    radius = int(np.clip(round(frac * np.sqrt(area)), 1, cap))
    grown = ndimage.binary_closing(mask, disk(radius), border_value=0)
    return ndimage.binary_fill_holes((grown & _hull(mask)) | mask)


def hull_in(mask, frac):
    """Convex hull pulled back in. Never drops an original pixel."""
    from mask_candidates import disk
    hull = _hull(mask)
    radius = int(round(frac * np.sqrt(max(int(mask.sum()), 1))))
    if radius < 1:
        return hull
    return ndimage.binary_erosion(hull, disk(radius)) | mask


CANDIDATES = [
    ("raw", "pixel-exact", lambda m: m),
    ("tight+fill", "close 0.04, fill holes, keep all (0% lost)",
     lambda m: ndimage.binary_fill_holes(reshape(m, 0.04, (0, 2), 0.0))),
    ("hullbridge", "close 0.30 confined to hull (0% lost)",
     lambda m: hull_bridge(m, 0.30, 10)),
    ("hull-in", "hull eroded 0.06*sqrt(A) (0% lost)",
     lambda m: hull_in(m, 0.06)),
    ("shipped", "close 0.30 cap 10, keep 0.15 (14.1% lost)",
     lambda m: ndimage.binary_fill_holes(reshape(m, 0.30, (2, 10), 0.15))),
]


def decode(ann, image):
    from pycocotools import mask as mu
    seg = ann["segmentation"]
    if isinstance(seg, list):
        rle = mu.merge(mu.frPyObjects(seg, image["height"], image["width"]))
    elif isinstance(seg["counts"], list):
        rle = mu.frPyObjects(seg, image["height"], image["width"])
    else:
        rle = seg
    out = mu.decode(rle).astype(bool)
    return out.any(-1) if out.ndim == 3 else out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ds", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--count", type=int, default=5)
    args = parser.parse_args()

    root = Path(args.ds)
    data = json.load(open(root / "coco_annotations.json"))
    images = {i["id"]: i for i in data["images"]}

    # Pick the instances the choice actually turns on: near the real median
    # size, and broken into the most pieces. A candidate that looks fine on an
    # unbroken flower tells us nothing.
    picks = []
    for ann in data["annotations"]:
        image = images[ann["image_id"]]
        mask = decode(ann, image)
        area = int(mask.sum())
        if not (300 <= area <= 1800):
            continue
        labels, count = ndimage.label(mask)
        sizes = ndimage.sum(mask, labels, range(1, count + 1))
        pieces = int((sizes >= 4).sum())
        if pieces < 2:
            continue
        picks.append((pieces, area, ann, image))
    picks.sort(key=lambda p: -p[0])
    picks = picks[: args.count]
    print(f"{len(picks)} fragmented instances picked")

    rows = []
    for name, note, fn in CANDIDATES:
        cells = []
        for pieces, area, ann, image in picks:
            mask = decode(ann, image)
            out = fn(mask)
            ys, xs = np.nonzero(mask)
            pad = 6
            y0, y1 = max(0, ys.min() - pad), min(mask.shape[0], ys.max() + pad + 1)
            x0, x1 = max(0, xs.min() - pad), min(mask.shape[1], xs.max() + pad + 1)
            rgb = np.asarray(
                Image.open(root / "images" / Path(image["file_name"]).name).convert("RGB")
            ).astype(float)[y0:y1, x0:x1]
            sub = out[y0:y1, x0:x1]
            edge = sub ^ ndimage.binary_erosion(sub)
            view = rgb.copy()
            view[edge] = [255, 40, 40]
            image_cell = Image.fromarray(view.astype(np.uint8))
            scale = CELL / max(view.shape[0], 1)
            cells.append(np.asarray(image_cell.resize(
                (max(1, round(view.shape[1] * scale)), CELL), Image.NEAREST)))
        gap = np.tile(BG, (CELL, 8, 1)).astype(np.uint8)
        strip = gap.copy()
        for cell in cells:
            strip = np.hstack([strip, cell, gap])
        rows.append((name, note, strip))

    width = max(s.shape[1] for _, _, s in rows)
    canvas = [np.tile(BG, (20, width, 1)).astype(np.uint8)]
    for _, _, strip in rows:
        pad = np.tile(BG, (strip.shape[0], width - strip.shape[1], 1)).astype(np.uint8)
        canvas.append(np.hstack([strip, pad]))
        canvas.append(np.tile(BG, (22, width, 1)).astype(np.uint8))
    sheet = Image.fromarray(np.vstack(canvas))
    draw = ImageDraw.Draw(sheet)
    draw.text((6, 5), "occluded canopy instances, real pixel size", fill=(210, 230, 210))
    y = 20
    for name, note, strip in rows:
        draw.text((6, y + strip.shape[0] + 4), f"{name}  -  {note}", fill=(255, 255, 255))
        y += strip.shape[0] + 22
    sheet.save(args.out)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
