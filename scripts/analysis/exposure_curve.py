"""Exposure response of a render, measured where the detector looks.

A render's exposure used to be calibrated one setting at a time, which cost a
render per point and let a badly unrepresentative probe stand in for the curve.
The exposure of each pose is now recorded per tile, so a single render with a
wide jitter range *is* the curve: group the tiles by the exposure they were
written at and the response falls out.

The four numbers that have to land together, with the real Basler interior
tiles' values:

  petal_lum   mean luminance inside the annotated masks        140.6
  petal_clip  fraction of those pixels at 250 or above           0.006
  bg_clip     the same outside every mask                        0.100
  lum50       the frame's median luminance                     129.9

A linear response cannot hold the first and the last at once -- the real ratio
is 1.7 and ours 2.7 -- so what this is really for is finding an exposure that
leaves the highlights unclipped, with the headroom a fitted shoulder needs to
work in. Under a clipping view transform there is no such exposure; under AgX
there should be.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
from pycocotools import mask as maskutil

# petal_lum is the luminance mean inside the masks, 140.6; the 165.6 this
# once held is the HSV value of the same pixels, which is the max channel and
# runs well above the luminance on a white petal.
REAL = {"petal_lum": 140.6, "petal_clip": 0.006, "bg_clip": 0.100,
        "lum50": 129.9, "veg": 0.072, "petal_sat": 86.9}
LUMA = np.array([0.2126, 0.7152, 0.0722])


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
    parser.add_argument("--per-pose", type=int, default=8,
                        help="tiles measured per pose, drawn at random: taking "
                             "them in order favours the sky-heavy top row")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bins", type=int, default=4,
                        help="bins per setting in the marginal tables")
    args = parser.parse_args()

    dataset = Path(args.dataset)
    coco = json.loads((dataset / "coco_annotations.json").read_text())
    meta = json.loads((dataset / "tile_metadata.json").read_text())
    meta = meta if isinstance(meta, list) else meta.get("tiles", [])
    if len(meta) != len(coco["images"]):
        raise SystemExit(
            f"tile_metadata has {len(meta)} records against {len(coco['images'])} images",
        )
    if "exposure" not in meta[0]:
        raise SystemExit(
            "this render predates the per-tile exposure record; re-render or "
            "read the exposure per pose out of its log",
        )

    by_image = defaultdict(list)
    for annotation in coco["annotations"]:
        by_image[annotation["image_id"]].append(annotation)

    by_pose = defaultdict(list)
    pose_setting = {}
    for record, tile in zip(coco["images"], meta):
        by_pose[tile["pose_idx"]].append(record)
        pose_setting[tile["pose_idx"]] = (
            tile["exposure"], tile.get("hdri", "?"), tile.get("aim_height", float("nan")),
        )

    rng = np.random.default_rng(args.seed)
    rows = []
    for pose, records in sorted(by_pose.items()):
        exposure, hdri, aim = pose_setting[pose]
        picks = [records[i] for i in rng.permutation(len(records))[:args.per_pose]]
        acc = defaultdict(list)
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
            lum = array.astype(np.float32) @ LUMA
            hsv = np.array(Image.fromarray(array).convert("HSV"), np.float32)
            r, g, b = (array[:, :, i].astype(np.int16) for i in range(3))
            acc["petal_lum"].append(float(lum[union].mean()))
            acc["petal_clip"].append(float((lum[union] >= 250).mean()))
            acc["bg_clip"].append(float((lum[~union] >= 250).mean()))
            acc["lum50"].append(float(np.percentile(lum, 50)))
            acc["petal_sat"].append(float(hsv[:, :, 1][union].mean()))
            acc["veg"].append(float((((g > r + 8) & (g > b + 8)) & ~union).mean()))
        if acc:
            rows.append((exposure, aim, hdri, {k: float(np.mean(v)) for k, v in acc.items()},
                         len(acc["petal_lum"])))

    keys = ["petal_lum", "petal_clip", "bg_clip", "lum50", "petal_sat", "veg"]
    header = f"{'EV':>6s}{'aim':>7s}{'sky':>22s}" + "".join(f"{k:>11s}" for k in keys) + f"{'tiles':>7s}"
    print("\n" + header)
    for exposure, aim, hdri, values, n in sorted(rows):
        print(f"{exposure:6.2f}{aim:7.0f}{hdri[:21]:>22s}"
              + "".join(f"{values[k]:11.3f}" for k in keys) + f"{n:7d}")
    print(f"{'real':>6s}{'':>7s}{'BASLER interior':>22s}" + "".join(f"{REAL[k]:11.3f}" for k in keys))

    # Exposure and aim height are drawn independently per pose, so their
    # marginals are unconfounded even though every pose carries both. One pose
    # per setting is mostly canopy luck -- the per-pose rows above swing by a
    # factor of three on background clipping at a fixed exposure -- so the
    # choice is made on these bins, not on the rows.
    def marginal(name, index, fmt):
        if len(rows) < 2 * args.bins:
            return
        ordered = sorted(rows, key=lambda r: r[index])
        edges = np.array_split(np.arange(len(ordered)), args.bins)
        print(f"\n  by {name}:")
        print("    " + f"{name:>14s}{'poses':>7s}" + "".join(f"{k:>11s}" for k in keys))
        for chunk in edges:
            if not len(chunk):
                continue
            group = [ordered[i] for i in chunk]
            low, high = group[0][index], group[-1][index]
            label = fmt.format(low) + ".." + fmt.format(high)
            means = {k: float(np.mean([g[3][k] for g in group])) for k in keys}
            print("    " + f"{label:>14s}{len(group):7d}"
                  + "".join(f"{means[k]:11.3f}" for k in keys))
        print("    " + f"{'real':>14s}{'':>7s}" + "".join(f"{REAL[k]:11.3f}" for k in keys))

    marginal("EV", 0, "{:+.2f}")
    if not np.isnan(rows[0][1] if rows else float("nan")):
        marginal("aim mm", 1, "{:.0f}")

    # The exposure whose petal clipping is closest to the camera's, which is the
    # one a shoulder has room to work from.
    if rows:
        best = min(rows, key=lambda r: abs(r[3]["petal_clip"] - REAL["petal_clip"]))
        print(
            f"\n  closest on petal clipping: {best[0]:+.2f} EV at aim {best[1]:.0f} mm "
            f"({best[3]['petal_clip']:.3f} against {REAL['petal_clip']:.3f}), "
            f"median {best[3]['lum50']:.0f} against {REAL['lum50']:.0f}",
        )


if __name__ == "__main__":
    main()
