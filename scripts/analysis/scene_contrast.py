"""Can one exposure put the blossoms and the background where the camera has them?

The real Basler frames hold their blossoms at luminance 141 and clip 13% of
their background at 255. In light-linear terms that is a scene where the bright
parts of the background are at least 1/0.26 = 3.8x the blossoms. Whether our
renders have that much contrast is not a question about tone curves at all: a
monotone curve cannot darken the blossoms and brighten the background at the
same time, so if the scene contrast is not there, no profile fitted afterwards
will produce both numbers.

This measures it on a render made with the `Standard` view transform, which is
a plain sRGB encode and so invertible back to scene-linear as long as nothing
clipped -- hence a probe at low exposure. For each tile it takes the blossom
mean and the background's upper quantiles in linear light, then reports what a
single exposure would do: scale the blossoms onto the real 0.26, and see how
much of the background lands above 1.0.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
from pycocotools import mask as maskutil

LUMA = np.array([0.2126, 0.7152, 0.0722])
REAL_PETAL_LINEAR = 0.26   # luminance 141 in the interior tiles, sRGB-decoded
REAL_BG_CLIP = 0.13


def to_linear(srgb):
    return np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)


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
    parser.add_argument("--dataset", required=True, help="a Standard-transform render")
    parser.add_argument("--max-exposure", type=float, default=0.0,
                        help="only poses at or below this EV, where nothing has clipped")
    parser.add_argument("--tiles", type=int, default=60)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    dataset = Path(args.dataset)
    coco = json.loads((dataset / "coco_annotations.json").read_text())
    meta = json.loads((dataset / "tile_metadata.json").read_text())
    meta = meta if isinstance(meta, list) else meta.get("tiles", [])

    by_image = defaultdict(list)
    for annotation in coco["annotations"]:
        by_image[annotation["image_id"]].append(annotation)

    records = [
        (r, m) for r, m in zip(coco["images"], meta)
        if m.get("exposure", 0.0) <= args.max_exposure and r["id"] in by_image
    ]
    rng = np.random.default_rng(args.seed)
    if len(records) > args.tiles:
        records = [records[i] for i in rng.permutation(len(records))[:args.tiles]]

    rows = []
    for record, tile in records:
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
        linear = to_linear(array.astype(np.float32) / 255.0) @ LUMA
        # Undo the exposure the pose was written at, so tiles from different
        # poses are in one scene-linear scale.
        linear = linear / (2.0 ** tile.get("exposure", 0.0))
        petal = float(linear[union].mean())
        background = linear[~union]
        if petal <= 0:
            continue
        # The exposure that lands the blossoms where the camera has them, and
        # what it does to the background.
        scale = REAL_PETAL_LINEAR / petal
        rows.append({
            "petal": petal,
            "bg_p90": float(np.percentile(background, 90)),
            "bg_p99": float(np.percentile(background, 99)),
            "ratio_p99": float(np.percentile(background, 99) / petal),
            "bg_clip_at_match": float((background * scale >= 1.0).mean()),
            "scale_ev": float(np.log2(scale)),
            "clipped_now": float((array.max(axis=2) >= 254).mean()),
        })

    if not rows:
        raise SystemExit("no tiles at or below that exposure")

    def column(key):
        return np.array([r[key] for r in rows])

    print(f"\n  {len(rows)} tiles, scene-linear, exposure removed\n")
    print(f"  blossom mean              {column('petal').mean():8.4f}")
    print(f"  background p90            {column('bg_p90').mean():8.4f}")
    print(f"  background p99            {column('bg_p99').mean():8.4f}")
    print(f"  background p99 / blossom  {column('ratio_p99').mean():8.2f}"
          f"   (the camera needs at least {1 / REAL_PETAL_LINEAR:.1f})")
    print(
        f"\n  exposing the blossoms onto the camera's 141: "
        f"{column('scale_ev').mean():+.2f} EV from this render's own scale",
    )
    print(
        f"  background clipped at that exposure {column('bg_clip_at_match').mean():.3f} "
        f"against the camera's {REAL_BG_CLIP:.3f}",
    )
    already = column("clipped_now").mean()
    if already > 0.01:
        print(
            f"\n  {already * 100:.1f}% of pixels are already at 255 in this probe, so it "
            "is not fully invertible -- re-probe lower if the ratio looks implausible",
        )


if __name__ == "__main__":
    main()
