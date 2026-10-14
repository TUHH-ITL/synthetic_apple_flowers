"""Set a render's exposure after the fact, per sky, from its measured response.

Blender's `Standard` view transform is the sRGB encoding of linear radiance
times 2^EV, so a render in which nothing clipped carries its linear values
intact and the image at any higher exposure is computable exactly:

    linear = srgb_to_linear(p / 255) / 2^EV_rendered
    p(EV)  = 255 * linear_to_srgb(min(1, linear * 2^EV))

Writing that out is identical to having rendered at EV in the first place, down
to the quantisation of the dim original, which is the point: one render at a
deliberately dark exposure yields every exposure, so the setting stops costing
an orchard load apiece. The previous calibration spent a render per candidate
and still measured one pose per candidate, where background clipping swings
from 0.00 to 0.41 between poses at a fixed setting.

The exposure is solved per sky because the pool's skies differ by about an EV
in how brightly they light a blossom at the same setting -- the world strength
the renderer applies equalises each probe's *ambient*, which is not the same as
equalising the illuminance reaching a petal. One pooled exposure therefore
underexposes half the pool and overexposes the other half.

What it solves for is the clipping inside the petal masks, 0.006 in the real
Basler interior tiles. That is the number a wrong exposure destroys: calibrated
frame-wide instead, the Basler build blew 31-35% of its petal pixels to white,
and a blossom whose pixels are all 255 carries no shape for a detector to fit.
Petal luminance is left wherever that lands -- it comes out 20-30 below the
real 165.6 -- because the sensor profile's gain and shoulder are fitted
afterwards and can lift the midtones without touching the highlights, while
nothing downstream can put back a highlight the renderer already clipped.
"""

import argparse
import json
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent / "analysis"))
from reexpose import LUMA, REAL, decode, linear_to_srgb, srgb_to_linear  # noqa: E402


def measure(dataset, coco, meta, by_image, per_pose, seed, deltas):
    """Response of each sky's sampled tiles over a grid of exposures."""
    by_pose = defaultdict(list)
    setting = {}
    for record, tile in zip(coco["images"], meta):
        by_pose[tile["pose_idx"]].append(record)
        setting[tile["pose_idx"]] = tile

    rng = np.random.default_rng(seed)
    pool = defaultdict(list)
    for pose, records in sorted(by_pose.items()):
        tile = setting[pose]
        picks = [records[i] for i in rng.permutation(len(records))[:per_pose]]
        for record in picks:
            path = dataset / "images" / Path(record["file_name"]).name
            if not path.exists():
                continue
            array = np.array(Image.open(path).convert("RGB"))
            height, width = array.shape[:2]
            union = np.zeros((height, width), bool)
            for annotation in by_image[record["id"]]:
                union |= decode(annotation, height, width)
            if not union.any():
                continue
            linear = srgb_to_linear(array.astype(np.float32) / 255.0) / (2.0 ** tile["exposure"])
            pool[tile.get("hdri", "?")].append((linear, union))

    curves = {}
    for hdri, tiles in sorted(pool.items()):
        curve = []
        for delta in deltas:
            acc = defaultdict(list)
            for linear, union in tiles:
                rgb = 255.0 * linear_to_srgb(np.clip(linear * 2.0 ** delta, 0.0, 1.0))
                lum = rgb @ LUMA
                r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
                acc["petal_lum"].append(float(lum[union].mean()))
                acc["petal_clip"].append(float((lum[union] >= 250).mean()))
                acc["bg_clip"].append(float((lum[~union] >= 250).mean()))
                acc["lum50"].append(float(np.percentile(lum, 50)))
                acc["veg"].append(float((((g > r + 8) & (g > b + 8)) & ~union).mean()))
            curve.append((float(delta), {k: float(np.mean(v)) for k, v in acc.items()}))
        curves[hdri] = (curve, len(tiles))
    return curves


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, help="render with nothing clipped")
    parser.add_argument("--out", required=True, help="dataset dir to write")
    parser.add_argument("--target", default="petal_clip",
                        choices=("petal_clip", "petal_lum", "bg_clip", "lum50"))
    parser.add_argument("--per-pose", type=int, default=6,
                        help="tiles per pose used to solve the exposure")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=float, nargs=3, metavar=("MIN", "MAX", "STEP"),
                        default=(0.0, 4.0, 0.1))
    parser.add_argument("--max-petal-clip", type=float, default=0.02,
                        help="refuse an exposure clipping more petal pixels than "
                             "this, whatever the target asked for")
    parser.add_argument("--dry-run", action="store_true",
                        help="solve and report, write nothing")
    args = parser.parse_args()

    dataset = Path(args.dataset)
    coco = json.loads((dataset / "coco_annotations.json").read_text())
    meta = json.loads((dataset / "tile_metadata.json").read_text())
    meta = meta if isinstance(meta, list) else meta.get("tiles", [])
    if len(meta) != len(coco["images"]):
        raise SystemExit(f"{len(meta)} metadata records against {len(coco['images'])} images")

    by_image = defaultdict(list)
    for annotation in coco["annotations"]:
        by_image[annotation["image_id"]].append(annotation)

    deltas = np.arange(args.steps[0], args.steps[1] + 1e-9, args.steps[2])
    curves = measure(dataset, coco, meta, by_image, args.per_pose, args.seed, deltas)

    keys = ["petal_lum", "petal_clip", "bg_clip", "lum50", "veg"]
    chosen = {}
    print(f"\n{dataset}: solving for {args.target} = {REAL[args.target]:.3f}")
    for hdri, (curve, count) in curves.items():
        allowed = [c for c in curve if c[1]["petal_clip"] <= args.max_petal_clip] or curve
        best = min(allowed, key=lambda c: abs(c[1][args.target] - REAL[args.target]))
        chosen[hdri] = best[0]
        print(f"  {hdri:34s} {best[0]:+5.2f} EV  ({count:4d} tiles)  "
              + "  ".join(f"{k} {best[1][k]:.3f}" for k in keys))
    print(f"  {'real BASLER interior':34s} {'':9s}{'':14s}"
          + "  ".join(f"{k} {REAL[k]:.3f}" for k in keys))

    if args.dry_run:
        return

    out = Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    written = 0
    for record, tile in zip(coco["images"], meta):
        source = dataset / "images" / Path(record["file_name"]).name
        if not source.exists():
            continue
        delta = chosen.get(tile.get("hdri", "?"))
        if delta is None:
            continue
        array = np.array(Image.open(source).convert("RGB"))
        linear = srgb_to_linear(array.astype(np.float32) / 255.0) / (2.0 ** tile["exposure"])
        rgb = 255.0 * linear_to_srgb(np.clip(linear * 2.0 ** delta, 0.0, 1.0))
        Image.fromarray(np.clip(rgb + 0.5, 0, 255).astype(np.uint8)).save(
            out / "images" / Path(record["file_name"]).name)
        # The record is the exposure the tile now carries, not the one it was
        # rendered at, so anything measuring this dataset later reads the truth.
        tile["exposure_rendered"] = tile["exposure"]
        tile["exposure"] = float(delta)
        written += 1

    (out / "coco_annotations.json").write_text(json.dumps(coco))
    (out / "tile_metadata.json").write_text(json.dumps(meta))
    for extra in ("dataset_info.json",):
        if (dataset / extra).exists():
            shutil.copy(dataset / extra, out / extra)
    print(f"\n  wrote {written} tiles to {out}")


if __name__ == "__main__":
    main()
