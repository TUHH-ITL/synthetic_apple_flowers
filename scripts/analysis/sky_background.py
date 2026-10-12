"""How much sky a render's background holds, per tile row, from the depth pass.

Clipping depends on exposure, so comparing a probe rendered at -1.6 EV against
a camera at its own exposure proves nothing about composition. The distance
pass does: it comes back at the 10 m far value wherever the ray left the
orchard, and what fills that background -- sky above the canopy, or the HDRI's
ground past the last row -- is then a question about its colour, not its
brightness.

Reported per tile row, because that is where the real Basler frames show the
difference: their background is 12-28% clipped in the top five rows of ten and
exactly 0% in the bottom five, which is what shooting blossom against the sky
looks like.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

LUMA = np.array([0.2126, 0.7152, 0.0722])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--far", type=float, default=9999.0,
                        help="distance at or past which a ray left the orchard")
    parser.add_argument("--max-exposure", type=float, default=0.1,
                        help="skip poses brighter than this, where the render has clipped")
    args = parser.parse_args()

    dataset = Path(args.dataset)
    coco = json.loads((dataset / "coco_annotations.json").read_text())
    meta = json.loads((dataset / "tile_metadata.json").read_text())
    meta = meta if isinstance(meta, list) else meta.get("tiles", [])

    rows = defaultdict(lambda: defaultdict(list))
    mismatched = 0
    for index, (record, tile) in enumerate(zip(coco["images"], meta)):
        if tile.get("exposure", 0.0) > args.max_exposure:
            continue
        depth_path = dataset / "distance" / f"{index:06d}.npy"
        image_path = dataset / "images" / Path(record["file_name"]).name
        if not depth_path.exists() or not image_path.exists():
            continue
        distance = np.load(depth_path)
        array = np.array(Image.open(image_path).convert("RGB"))
        if distance.shape != array.shape[:2]:
            # Edge tiles are written narrower than the depth pass; they are a
            # fraction of the set and dropping them beats aligning them wrongly.
            mismatched += 1
            continue
        far = distance >= args.far
        if far.sum() < 100:
            continue
        red, green, blue = (array[:, :, i].astype(np.int16) for i in range(3))
        luminance = array.astype(np.float32) @ LUMA
        bucket = rows[tile["tile_y"]]
        bucket["far"].append(float(far.mean()))
        bucket["lum"].append(float(luminance[far].mean()))
        bucket["veg"].append(float((((green > red + 8) & (green > blue + 8)) & far).sum() / far.sum()))
        bucket["sky"].append(float((blue[far] >= red[far]).mean()))

    if not rows:
        raise SystemExit("no tiles with a depth pass under that exposure")

    print(f"\n  {dataset.name}: background past {args.far / 1000:.0f} m, by tile row"
          + (f"  ({mismatched} edge tiles skipped)" if mismatched else ""))
    print(f"  {'row':>5s}{'far_frac':>10s}{'lum':>8s}{'veg':>8s}{'sky-ish':>9s}{'n':>6s}")
    for row in sorted(rows):
        bucket = rows[row]
        print(f"  {row:5d}{np.mean(bucket['far']):10.3f}{np.mean(bucket['lum']):8.1f}"
              f"{np.mean(bucket['veg']):8.3f}{np.mean(bucket['sky']):9.3f}{len(bucket['far']):6d}")
    every = {k: np.concatenate([np.array(rows[r][k]) for r in rows]) for k in ("far", "lum", "veg", "sky")}
    print(f"  {'all':>5s}{every['far'].mean():10.3f}{every['lum'].mean():8.1f}"
          f"{every['veg'].mean():8.3f}{every['sky'].mean():9.3f}{len(every['far']):6d}")
    print("\n  sky-ish is the fraction of the far background at least as blue as it is "
          "red:\n  overcast sky passes it, the HDRI's ground does not.")


if __name__ == "__main__":
    main()
