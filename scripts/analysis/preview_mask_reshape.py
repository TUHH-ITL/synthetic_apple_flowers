"""Try mask-reshaping settings on already-rendered masks, without re-rendering.

The reshaping runs inside dataset generation, so testing a candidate setting
would normally cost a full rebuild. Rendering once with --raw-masks and
replaying candidates here turns a three-hour iteration into a few seconds, so
the setting can be chosen by looking at the masks rather than by reasoning
about the statistics -- which repeatedly matched the real distribution while
the masks were visibly wrong.

Each column is one candidate; each row is the same instance under all of them.
"""

import argparse
import json
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from pycocotools import mask as mask_util
from scipy import ndimage


def decode(annotation, height, width):
    seg = annotation["segmentation"]
    rle = seg
    if isinstance(seg, dict):
        if isinstance(seg["counts"], list):
            rle = mask_util.frPyObjects(seg, height, width)
    else:
        rle = mask_util.merge(mask_util.frPyObjects(seg, height, width))
    return mask_util.decode(rle).astype(bool)


def disk(radius):
    span = np.arange(-radius, radius + 1)
    y, x = np.meshgrid(span, span, indexing="ij")
    return (x * x + y * y) <= radius * radius


def reshape(mask, frac, cap, keep_frac):
    """The candidate reshaping: close, then drop small satellite pieces."""
    if frac <= 0:
        return mask
    area = int(mask.sum())
    if area == 0:
        return mask
    radius = int(np.clip(round(frac * np.sqrt(area)), 1, cap))
    out = ndimage.binary_closing(mask, disk(radius))
    labels, count = ndimage.label(out)
    if count > 1 and keep_frac > 0:
        sizes = ndimage.sum(out, labels, range(1, count + 1))
        cutoff = keep_frac * sizes.max()
        for piece, size in enumerate(sizes, start=1):
            if size < cutoff:
                out[labels == piece] = False
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coco", required=True)
    parser.add_argument("--images", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--count", type=int, default=5)
    parser.add_argument("--min-area", type=int, default=700)
    parser.add_argument("--cell", type=int, default=250)
    parser.add_argument("--seed", type=int, default=4)
    parser.add_argument(
        "--most-changed", action="store_true",
        help="Show the instances the reshaping alters most, rather than a "
             "random sample. Random sampling mostly draws masks the reshaping "
             "barely touches, which hides the cases that actually look wrong.",
    )
    parser.add_argument(
        "--candidate", action="append", required=True,
        metavar="LABEL:FRAC:CAP:KEEP",
        help="repeatable, e.g. 'shipped:0.30:10:0.15' or 'tight:0.08:3:0.10'",
    )
    args = parser.parse_args()

    cands = []
    for spec in args.candidate:
        label, frac, cap, keep = spec.split(":")
        cands.append((label, float(frac), int(cap), float(keep)))

    data = json.loads(Path(args.coco).read_text())
    images = {i["id"]: i for i in data["images"]}
    big = [a for a in data["annotations"] if a["area"] >= args.min_area]
    random.Random(args.seed).shuffle(big)

    if args.most_changed:
        # Rank by how much the heaviest candidate grows the raw mask, so the
        # sheet shows the instances where the setting actually matters.
        heaviest = max(cands, key=lambda c: c[1])
        scored = []
        for annotation in big[:400]:
            info = images[annotation["image_id"]]
            base = decode(annotation, info["height"], info["width"])
            if not base.any():
                continue
            grown = reshape(base, heaviest[1], heaviest[2], heaviest[3])
            scored.append((grown.sum() / max(base.sum(), 1), annotation))
        scored.sort(key=lambda t: -t[0])
        big = [a for _, a in scored]
        print(f"  ranking by growth under '{heaviest[0]}': "
              f"top instance grows {scored[0][0]:.2f}x, median {scored[len(scored)//2][0]:.2f}x")

    rows = []
    for annotation in big:
        if len(rows) >= args.count:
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
        base = decode(annotation, height, width)

        x, y, w, h = (int(v) for v in annotation["bbox"])
        pad = int(max(w, h) * 0.5)
        x0, y0 = max(0, x - pad), max(0, y - pad)
        x1, y1 = min(width, x + w + pad), min(height, y + h + pad)

        panels = []
        for _, frac, cap, keep in cands:
            shaped = reshape(base, frac, cap, keep)
            crop = pixels[y0:y1, x0:x1].astype(np.float32)
            sub = shaped[y0:y1, x0:x1]
            edge = sub ^ np.pad(sub, 1, mode="constant")[2:, 1:-1]
            crop[sub] = crop[sub] * 0.75 + np.array([255, 90, 40]) * 0.25
            crop[edge & sub] = np.array([255, 235, 0])
            panels.append(
                Image.fromarray(np.clip(crop, 0, 255).astype(np.uint8))
                .resize((args.cell, args.cell), Image.NEAREST),
            )
        rows.append(panels)

    if not rows:
        raise SystemExit("no instances matched")

    header = 26
    sheet = Image.new(
        "RGB", (len(cands) * args.cell, header + len(rows) * args.cell), (15, 15, 17),
    )
    draw = ImageDraw.Draw(sheet)
    for c, (label, frac, cap, keep) in enumerate(cands):
        draw.text((c * args.cell + 6, 7), f"{label}  r={frac}*sqrtA cap{cap}", fill=(255, 255, 255))
    for r, panels in enumerate(rows):
        for c, panel in enumerate(panels):
            sheet.paste(panel, (c * args.cell, header + r * args.cell))
    sheet.save(args.out)
    print(f"  {len(rows)} instances x {len(cands)} candidates -> {args.out}")


if __name__ == "__main__":
    main()
