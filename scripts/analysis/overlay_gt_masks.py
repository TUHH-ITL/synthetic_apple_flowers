"""Draw ground-truth instance masks over sample tiles, for eyeballing a dataset.

Every genuine defect found in this pipeline was found by looking at renders,
not by reading annotation statistics -- the statistics can match the real
distribution while the images are still wrong in a way that matters. This makes
that check easy for any COCO dataset, synthetic or real.
"""

import argparse
import json
import random
from pathlib import Path

import numpy as np
from PIL import Image
from pycocotools import mask as mask_util


def decode(annotation, height, width):
    seg = annotation["segmentation"]
    if isinstance(seg, dict):
        rle = seg
        if isinstance(seg["counts"], list):
            rle = mask_util.frPyObjects(seg, height, width)
    else:
        rle = mask_util.merge(mask_util.frPyObjects(seg, height, width))
    return mask_util.decode(rle).astype(bool)


def colour_for(index):
    """Distinct, stable colours so neighbouring instances stay tellable apart."""
    rng = random.Random(index * 9176 + 13)
    return np.array([rng.randint(60, 255) for _ in range(3)], dtype=np.float32)


def overlay(image, masks, alpha=0.45):
    canvas = image.astype(np.float32)
    for i, mask in enumerate(masks):
        tint = colour_for(i)
        canvas[mask] = canvas[mask] * (1 - alpha) + tint * alpha
        # a one-pixel edge makes touching instances readable
        edge = mask ^ np.pad(mask, 1, mode="constant")[2:, 1:-1]
        canvas[edge & mask] = tint
    return np.clip(canvas, 0, 255).astype(np.uint8)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coco", required=True)
    parser.add_argument("--images", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--count", type=int, default=6)
    parser.add_argument("--crop", type=int, default=0,
                        help="centre-crop this many px first (for huge real frames)")
    parser.add_argument("--min-instances", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    data = json.loads(Path(args.coco).read_text())
    by_image = {}
    for annotation in data["annotations"]:
        by_image.setdefault(annotation["image_id"], []).append(annotation)

    candidates = [i for i in data["images"] if len(by_image.get(i["id"], [])) >= args.min_instances]
    random.Random(args.seed).shuffle(candidates)

    panels = []
    for info in candidates[: args.count]:
        path = Path(args.images) / Path(info["file_name"]).name
        if not path.exists():
            found = list(Path(args.images).rglob(Path(info["file_name"]).name))
            if not found:
                continue
            path = found[0]
        pixels = np.asarray(Image.open(path).convert("RGB"))
        height, width = pixels.shape[:2]
        masks = [decode(a, height, width) for a in by_image[info["id"]]]

        if args.crop and min(height, width) > args.crop:
            top = (height - args.crop) // 2
            left = (width - args.crop) // 2
            pixels = pixels[top : top + args.crop, left : left + args.crop]
            masks = [m[top : top + args.crop, left : left + args.crop] for m in masks]
            masks = [m for m in masks if m.any()]

        panels.append((overlay(pixels, masks), len(masks)))

    if not panels:
        raise SystemExit("no tiles matched")

    side = max(max(p.shape[0] for p, _ in panels), max(p.shape[1] for p, _ in panels))
    cols = min(3, len(panels))
    rows = (len(panels) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * side, rows * side), (18, 18, 20))
    for i, (panel, n) in enumerate(panels):
        sheet.paste(Image.fromarray(panel), ((i % cols) * side, (i // cols) * side))
        print(f"  panel {i}: {n} instances")
    sheet.save(args.out)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
