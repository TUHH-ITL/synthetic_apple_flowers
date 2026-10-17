"""Per-instance blossom chroma, for fitting a per-flower petal tint distribution.

Every flower used to wear one of three fixed tints, one per stage, so the only
colour spread in a render came from lighting. Real blossoms vary flower to
flower, and the buds are a different colour from the open flowers rather than
a darker version of them. This measures that, per instance, so the renderer
can draw each flower's tint from the measured distribution rather than give
every flower the mean.

Chroma is taken as u = log(R/G) and v = log(B/G) of the instance's mean
*linear* RGB. A petal tint is a per-channel multiplier on the albedo, and the
rendered linear value is albedo times light, so a tint factor moves (u, v) by
exactly log(factor_R/factor_G), log(factor_B/factor_G) whatever the lighting
is. That makes the offset between a real and a rendered distribution directly
a tint, with no model of the scene in between. Brightness is left to the
exposure solve.

Two populations, picked the same way on real and synthetic data so the two
are compared like for like:

* open -- instances at or above --open-quantile of area. At blossom scale the
  large instances are open flowers; a bud is a fraction of their size.
* bud -- instances at or below --bud-quantile of area whose u is above the
  open population's --bud-redness quantile. Small and redder than an open
  flower is what a bud looks like; small and white is a sliver of an open
  flower cut by an occluder or a tile edge, and is excluded.

Pixels any channel of which is at or above --clip are dropped, since a clipped
pixel has lost its chroma, and the mask is eroded by one pixel so the mean is
not pulled toward whatever lies behind the edge.

    python scripts/analysis/petal_colour_distribution.py \\
        --coco data/processed/basler_batch/annotations/real_test_interior.json \\
        --images data/processed/basler_batch/real_test_interior \\
        --out results/colour/real_basler.json
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from pycocotools import mask as mask_util


def srgb_to_linear(rgb):
    return np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)


def decode(annotation, height, width):
    seg = annotation["segmentation"]
    if isinstance(seg, list) or isinstance(seg.get("counts"), list):
        rle = mask_util.frPyObjects(seg, height, width)
    else:
        rle = seg
    if isinstance(rle, list):
        rle = mask_util.merge(rle)
    return mask_util.decode(rle).astype(bool)


def measure(coco_path, image_dir, clip, min_pixels, limit_images=None):
    """One row per usable instance: area, mean linear RGB, u, v."""
    coco = json.load(open(coco_path))
    # A render saves each flower's stage group alongside the COCO file; the
    # real sets have none and must be grouped by size and colour instead.
    groups_path = Path(coco_path).parent / "petal_groups.json"
    stage_of = {}
    if groups_path.exists():
        for g in json.load(open(groups_path)):
            stage_of.setdefault(g["frame"], []).append(g)
    by_image = {}
    for a in coco["annotations"]:
        by_image.setdefault(a["image_id"], []).append(a)
    images = [im for im in coco["images"] if im["id"] in by_image]
    if limit_images:
        rng = np.random.default_rng(0)
        images = [images[i] for i in rng.choice(len(images), min(limit_images, len(images)), replace=False)]

    rows = []
    kernel = np.ones((3, 3), np.uint8)
    for im in images:
        pixels = np.asarray(Image.open(Path(image_dir) / im["file_name"]).convert("RGB"))
        linear = srgb_to_linear(pixels / 255.0)
        unclipped = (pixels < clip).all(axis=-1)
        for a in by_image[im["id"]]:
            mask = decode(a, im["height"], im["width"])
            inner = cv2.erode(mask.astype(np.uint8), kernel).astype(bool)
            use = inner & unclipped
            if use.sum() < min_pixels:
                continue
            mean = linear[use].mean(axis=0)
            if (mean <= 0).any():
                continue
            row = {
                "area": float(a["area"]),
                "rgb": mean.tolist(),
                "u": float(np.log(mean[0] / mean[1])),
                "v": float(np.log(mean[2] / mean[1])),
            }
            candidates = stage_of.get(im["id"], [])
            if candidates:
                gap = [max(abs(x - y) for x, y in zip(g["bbox"], a["bbox"])) for g in candidates]
                best = int(np.argmin(gap))
                if gap[best] <= 1:
                    row["petal_group"] = candidates[best]["petal_group"]
            rows.append(row)
    return rows


def group(rows, open_quantile, bud_quantile, bud_redness):
    area = np.array([r["area"] for r in rows])
    u = np.array([r["u"] for r in rows])
    open_mask = area >= np.quantile(area, open_quantile)
    red_cut = np.quantile(u[open_mask], bud_redness)
    bud_mask = (area <= np.quantile(area, bud_quantile)) & (u > red_cut)
    return open_mask, bud_mask, float(red_cut)


def summarise(rows, mask):
    uv = np.array([[r["u"], r["v"]] for r, m in zip(rows, mask) if m])
    if len(uv) < 3:
        return {"n": int(len(uv))}
    return {
        "n": int(len(uv)),
        "mean": uv.mean(axis=0).tolist(),
        "cov": np.cov(uv.T).tolist(),
        "sd": uv.std(axis=0, ddof=1).tolist(),
        "p10": np.percentile(uv, 10, axis=0).tolist(),
        "p50": np.percentile(uv, 50, axis=0).tolist(),
        "p90": np.percentile(uv, 90, axis=0).tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--coco", required=True)
    parser.add_argument("--images", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--clip", type=int, default=250)
    parser.add_argument("--min-pixels", type=int, default=12)
    parser.add_argument("--open-quantile", type=float, default=0.5)
    parser.add_argument("--bud-quantile", type=float, default=0.3)
    parser.add_argument("--bud-redness", type=float, default=0.9)
    parser.add_argument("--limit-images", type=int, default=None,
                        help="Measure a random subset of images, for large synthetic sets.")
    parser.add_argument("--red-cut", type=float, default=None,
                        help="Use this u threshold for the bud group instead of deriving "
                             "it, so a synthetic set can be grouped by the real set's cut.")
    args = parser.parse_args()

    rows = measure(args.coco, args.images, args.clip, args.min_pixels, args.limit_images)
    open_mask, bud_mask, red_cut = group(rows, args.open_quantile, args.bud_quantile, args.bud_redness)
    if args.red_cut is not None:
        red_cut = args.red_cut
        area = np.array([r["area"] for r in rows])
        u = np.array([r["u"] for r in rows])
        bud_mask = (area <= np.quantile(area, args.bud_quantile)) & (u > red_cut)

    result = {
        "source": args.coco,
        "instances": len(rows),
        "red_cut": red_cut,
        "settings": {k: getattr(args, k) for k in ("clip", "min_pixels", "open_quantile", "bud_quantile", "bud_redness")},
        "all": summarise(rows, np.ones(len(rows), bool)),
        "open": summarise(rows, open_mask),
        "bud": summarise(rows, bud_mask),
        "rows": rows,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(result, open(args.out, "w"), indent=1)
    for name in ("all", "open", "bud"):
        s = result[name]
        if "mean" in s:
            print(f"{name:5s} n={s['n']:5d}  u mean {s['mean'][0]:+.3f} sd {s['sd'][0]:.3f}   "
                  f"v mean {s['mean'][1]:+.3f} sd {s['sd'][1]:.3f}   corr {s['cov'][0][1] / (s['sd'][0] * s['sd'][1]):+.2f}")
        else:
            print(f"{name:5s} n={s['n']}")
    print(f"red cut u > {red_cut:+.3f}")


if __name__ == "__main__":
    main()
