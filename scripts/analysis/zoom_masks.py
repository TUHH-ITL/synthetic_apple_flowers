"""Crop individual instances and magnify them, to inspect mask shape directly.

Aggregate shape statistics (fill ratio, solidity, elongation) can all match the
real distribution while the masks are still wrong in a way that matters -- a
blossom outline webbed between its petals has much the same fill and solidity
as one traced correctly. This crops single instances at high magnification so
the outline itself can be judged.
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coco", required=True)
    parser.add_argument("--images", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--count", type=int, default=8)
    parser.add_argument("--min-area", type=int, default=600)
    parser.add_argument("--pad", type=float, default=0.45, help="context around the instance")
    parser.add_argument("--cell", type=int, default=260)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    data = json.loads(Path(args.coco).read_text())
    images = {i["id"]: i for i in data["images"]}
    big = [a for a in data["annotations"] if a["area"] >= args.min_area]
    random.Random(args.seed).shuffle(big)

    panels = []
    for annotation in big:
        if len(panels) >= args.count:
            break
        info = images[annotation["image_id"]]
        path = Path(args.images) / Path(info["file_name"]).name
        if not path.exists():
            found = list(Path(args.images).rglob(Path(info["file_name"]).name))
            if not found:
                continue
            path = found[0]
        pixels = np.asarray(Image.open(path).convert("RGB"))
        height, width = pixels.shape[:2]
        mask = decode(annotation, height, width)

        x, y, w, h = (int(v) for v in annotation["bbox"])
        padding = int(max(w, h) * args.pad)
        x0, y0 = max(0, x - padding), max(0, y - padding)
        x1, y1 = min(width, x + w + padding), min(height, y + h + padding)
        crop = pixels[y0:y1, x0:x1].astype(np.float32)
        sub = mask[y0:y1, x0:x1]
        if crop.size == 0 or not sub.any():
            continue

        # Outline plus a light fill: the outline is what is being judged.
        edge = sub ^ np.pad(sub, 1, mode="constant")[2:, 1:-1]
        crop[sub] = crop[sub] * 0.72 + np.array([255, 90, 40]) * 0.28
        crop[edge & sub] = np.array([255, 235, 0])
        panel = Image.fromarray(np.clip(crop, 0, 255).astype(np.uint8))
        panel = panel.resize((args.cell, args.cell), Image.NEAREST)
        panels.append(panel)

    if not panels:
        raise SystemExit("no instances matched")
    cols = min(4, len(panels))
    rows = (len(panels) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * args.cell, rows * args.cell), (15, 15, 17))
    for i, panel in enumerate(panels):
        sheet.paste(panel, ((i % cols) * args.cell, (i // cols) * args.cell))
    sheet.save(args.out)
    print(f"  {len(panels)} instances -> {args.out}")


if __name__ == "__main__":
    main()
