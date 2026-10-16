"""Exact exposure response from one dim render, computed offline.

Picking an exposure by rendering candidates costs a render per point and, with
one pose per point, measures canopy luck as much as exposure: in the framing
probe background clipping swung from 0.00 to 0.41 between poses at the same
exposure, because which sky and how much of it the pose framed moved more than
the setting did.

A render under Blender's `Standard` view transform is the sRGB encoding of the
linear radiance times 2^EV, so for any pixel that did not clip the linear value
is recoverable and the image at any *higher* exposure is computable:

    linear = srgb_to_linear(p / 255) / 2^EV
    p(dEV) = 255 * linear_to_srgb(min(1, linear * 2^(EV + dEV)))

Render once with nothing clipped and the whole curve follows from the same
pixels, which also removes the pose-to-pose confound: every exposure on the
curve is measured on the identical tiles.

This only works downward from an unclipped render. A pixel already at 255 has
lost its value, so poses whose own clipping is above --max-clip are skipped
rather than extrapolated, and the curve is reported per sky because the pool's
skies differ by about an EV in how brightly they light a blossom.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
from pycocotools import mask as maskutil

LUMA = np.array([0.2126, 0.7152, 0.0722])
# Measured on the real Basler interior tiles. petal_lum is the *luminance*
# mean inside the annotated masks, 140.6. An earlier version of this table
# carried 165.6, which is the same tiles' HSV value -- the max channel, not
# the luminance -- and comparing a luminance against it aimed every exposure
# solve about 25 units too bright.
REAL = {"petal_lum": 140.6, "petal_clip": 0.006, "bg_clip": 0.100,
        "lum50": 129.9, "veg": 0.072}


def srgb_to_linear(x):
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(x):
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * x ** (1 / 2.4) - 0.055)


def decode(annotation, height, width):
    seg = annotation["segmentation"]
    if isinstance(seg, list):
        rle = maskutil.merge(maskutil.frPyObjects(seg, height, width))
    elif isinstance(seg["counts"], list):
        rle = maskutil.frPyObjects(seg, height, width)
    else:
        rle = seg
    return maskutil.decode(rle).astype(bool)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--per-pose", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-clip", type=float, default=0.002,
                        help="skip poses clipping more than this, where the "
                             "linear value is unrecoverable")
    parser.add_argument("--aim", type=float, nargs=2, metavar=("MIN", "MAX"),
                        default=None, help="keep only poses aimed in this band")
    parser.add_argument("--target", default="petal_clip",
                        choices=("petal_clip", "petal_lum", "bg_clip"),
                        help="which real value the recommended exposure matches")
    parser.add_argument("--steps", type=float, nargs=3,
                        metavar=("MIN", "MAX", "STEP"), default=(0.0, 4.0, 0.25))
    args = parser.parse_args()

    dataset = Path(args.dataset)
    coco = json.loads((dataset / "coco_annotations.json").read_text())
    meta = json.loads((dataset / "tile_metadata.json").read_text())
    meta = meta if isinstance(meta, list) else meta.get("tiles", [])

    by_image = defaultdict(list)
    for annotation in coco["annotations"]:
        by_image[annotation["image_id"]].append(annotation)

    by_pose = defaultdict(list)
    setting = {}
    for record, tile in zip(coco["images"], meta):
        by_pose[tile["pose_idx"]].append(record)
        setting[tile["pose_idx"]] = tile

    rng = np.random.default_rng(args.seed)
    deltas = np.arange(args.steps[0], args.steps[1] + 1e-9, args.steps[2])

    # Linear radiance and masks of the tiles that survive, per sky.
    pool = defaultdict(list)
    skipped_clip, skipped_aim = 0, 0
    for pose, records in sorted(by_pose.items()):
        tile = setting[pose]
        exposure, hdri = tile["exposure"], tile.get("hdri", "?")
        aim = tile.get("aim_height", float("nan"))
        if args.aim and not (args.aim[0] <= aim <= args.aim[1]):
            skipped_aim += 1
            continue
        picks = [records[i] for i in rng.permutation(len(records))[:args.per_pose]]
        kept = []
        clipped = []
        for record in picks:
            path = dataset / "images" / Path(record["file_name"]).name
            if not path.exists():
                hits = list((dataset / "images").rglob(Path(record["file_name"]).name))
                if not hits:
                    continue
                path = hits[0]
            array = np.array(Image.open(path).convert("RGB"))
            height, width = array.shape[:2]
            union = np.zeros((height, width), bool)
            for annotation in by_image[record["id"]]:
                union |= decode(annotation, height, width)
            if not union.any():
                continue
            lum8 = array.astype(np.float32) @ LUMA
            clipped.append(float((lum8 >= 250).mean()))
            linear = srgb_to_linear(array.astype(np.float32) / 255.0) / (2.0 ** exposure)
            kept.append((linear, union))
        if not kept:
            continue
        if np.mean(clipped) > args.max_clip:
            skipped_clip += 1
            continue
        pool[hdri].extend(kept)

    if not pool:
        raise SystemExit(
            f"no unclipped poses (skipped {skipped_clip} for clipping, "
            f"{skipped_aim} for aim); raise --max-clip or widen --aim",
        )

    keys = ["petal_lum", "petal_clip", "bg_clip", "lum50", "veg"]
    print(f"\n{args.dataset}: {sum(len(v) for v in pool.values())} tiles from "
          f"{len(pool)} skies ({skipped_clip} poses skipped for clipping, "
          f"{skipped_aim} for aim)")

    picks = {}
    for hdri in sorted(pool) + (["POOLED"] if len(pool) > 1 else []):
        tiles = [t for v in pool.values() for t in v] if hdri == "POOLED" else pool[hdri]
        print(f"\n  [{hdri}]  {len(tiles)} tiles")
        print("    " + f"{'dEV':>6s}" + "".join(f"{k:>11s}" for k in keys))
        curve = []
        for delta in deltas:
            scale = 2.0 ** delta
            acc = defaultdict(list)
            for linear, union in tiles:
                rgb = 255.0 * linear_to_srgb(np.clip(linear * scale, 0.0, 1.0))
                lum = rgb @ LUMA
                r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
                acc["petal_lum"].append(float(lum[union].mean()))
                acc["petal_clip"].append(float((lum[union] >= 250).mean()))
                acc["bg_clip"].append(float((lum[~union] >= 250).mean()))
                acc["lum50"].append(float(np.percentile(lum, 50)))
                acc["veg"].append(float((((g > r + 8) & (g > b + 8)) & ~union).mean()))
            values = {k: float(np.mean(v)) for k, v in acc.items()}
            curve.append((delta, values))
            print("    " + f"{delta:6.2f}" + "".join(f"{values[k]:11.3f}" for k in keys))
        print("    " + f"{'real':>6s}" + "".join(f"{REAL[k]:11.3f}" for k in keys))

        best = min(curve, key=lambda c: abs(c[1][args.target] - REAL[args.target]))
        picks[hdri] = best
        print(f"\n    closest on {args.target}: {best[0]:+.2f} dEV "
              f"({best[1][args.target]:.3f} against {REAL[args.target]:.3f}), "
              f"petal_lum {best[1]['petal_lum']:.0f}, bg_clip {best[1]['bg_clip']:.3f}")

    if len(pool) > 1:
        print("\n  per-sky exposure, in EV, as the renderer would take it:")
        for hdri, (delta, _) in sorted(picks.items()):
            if hdri != "POOLED":
                print(f"    {hdri:34s} {delta:+.2f}")


if __name__ == "__main__":
    main()
