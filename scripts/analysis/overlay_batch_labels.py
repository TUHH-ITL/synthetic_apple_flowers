"""Draw a batch's training labels over its tiles, as the model is fed them.

Reads `<batch_root>/annotations/<split>.json` -- the split after harmonisation
and size matching -- so what is drawn is exactly what training sees: one
colour per instance, its outline, and its box. Each tile is shown raw beside
its overlay.
"""
import argparse
import json
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from pycocotools import mask as mask_utils
from scipy import ndimage


def overlay(image, anns, rng):
    out = np.asarray(image.convert("RGB"), dtype=float)
    edges = np.zeros(out.shape[:2], bool)
    for ann in anns:
        seg = ann["segmentation"]
        h, w = image.height, image.width
        if isinstance(seg, list):
            seg = mask_utils.merge(mask_utils.frPyObjects(seg, h, w))
        elif isinstance(seg["counts"], list):
            seg = mask_utils.frPyObjects(seg, h, w)
        m = mask_utils.decode(seg).astype(bool)
        colour = np.array(rng.choice([(255, 60, 60), (60, 200, 255), (255, 220, 0), (120, 255, 80), (255, 80, 255), (255, 150, 30)]), float)
        out[m] = 0.5 * out[m] + 0.5 * colour
        edges |= m & ~ndimage.binary_erosion(m)
    out[edges] = 255
    img = Image.fromarray(out.astype(np.uint8))
    draw = ImageDraw.Draw(img)
    for ann in anns:
        x, y, w, h = ann["bbox"]
        draw.rectangle([x, y, x + w, y + h], outline=(255, 255, 255))
    return img


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--batch-root", required=True)
    ap.add_argument("--split", default="synthetic_train")
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--size", type=int, default=480, help="displayed tile size")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    root = Path(args.batch_root)
    coco = json.load(open(root / "annotations" / f"{args.split}.json"))
    by_image = {}
    for ann in coco["annotations"]:
        by_image.setdefault(ann["image_id"], []).append(ann)
    # Tiles with flowers, drawn from the middle of the instance-count range
    # so the picks are typical rather than empty or crowded extremes.
    images = sorted((im for im in coco["images"] if im["id"] in by_image), key=lambda im: len(by_image[im["id"]]))
    lo, hi = len(images) // 4, 3 * len(images) // 4
    rng = random.Random(args.seed)
    picks = rng.sample(images[lo:hi], args.n)

    s, gap = args.size, 8
    sheet = Image.new("RGB", (2 * s + gap, args.n * (s + gap) - gap), (30, 30, 30))
    for i, im in enumerate(picks):
        tile = Image.open(root / args.split / im["file_name"])
        anns = by_image[im["id"]]
        sheet.paste(tile.convert("RGB").resize((s, s)), (0, i * (s + gap)))
        sheet.paste(overlay(tile, anns, rng).resize((s, s)), (s + gap, i * (s + gap)))
        print(f"{im['file_name']}: {len(anns)} instances")
    sheet.save(args.out)
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
