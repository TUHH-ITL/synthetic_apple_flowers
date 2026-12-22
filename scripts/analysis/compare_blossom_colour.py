"""Compare the colour of synthetic blossoms against the hand-annotated real ones.

At the distances these cameras work at, a blossom is about 27 px across in the
Basler frames and 36 px in the ZED ones. Vein texture, hair, anther detail and
petal translucency gradients are all below that resolution. What survives the
downsample -- and therefore what the detector actually keys on -- is the
blossom's integrated colour and brightness against the canopy behind it. So
that is what this measures.

Both real COCO files label whole blossoms as a single `appleflower` class, so
per-part colour cannot be recovered from them; the comparison is necessarily at
blossom level. Pixels are linearised out of sRGB before averaging, because
averaging gamma-encoded values biases toward the dark end and would understate
how bright the real petals are.

    python scripts/analysis/compare_blossom_colour.py \
        --dataset name=/path/to/coco.json:/path/to/images ...
"""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from pycocotools import mask as mask_util


def srgb_to_linear(rgb):
    """Undo the sRGB transfer function on a float array in 0..1."""
    return np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)


def linear_to_lab(rgb):
    """Linear sRGB (0..1) to CIE Lab under D65, for perceptually even spacing."""
    matrix = np.array(
        [
            [0.4124564, 0.3575761, 0.1804375],
            [0.2126729, 0.7151522, 0.0721750],
            [0.0193339, 0.1191920, 0.9503041],
        ],
    )
    xyz = rgb @ matrix.T
    white = np.array([0.95047, 1.0, 1.08883])
    ratio = xyz / white
    eps = 216.0 / 24389.0
    f = np.where(ratio > eps, np.cbrt(ratio), (24389.0 / 27.0 * ratio + 16.0) / 116.0)
    return np.stack(
        [116.0 * f[..., 1] - 16.0,
         500.0 * (f[..., 0] - f[..., 1]),
         200.0 * (f[..., 1] - f[..., 2])],
        axis=-1,
    )


def instance_mask(annotation, height, width):
    """Decode either a polygon or an RLE annotation to a boolean mask."""
    seg = annotation["segmentation"]
    if isinstance(seg, dict):
        rle = seg
        if isinstance(seg["counts"], list):
            rle = mask_util.frPyObjects(seg, height, width)
    else:
        rle = mask_util.merge(mask_util.frPyObjects(seg, height, width))
    return mask_util.decode(rle).astype(bool)


def blossom_colours(coco_path, image_root, max_instances=1500):
    """Mean linear colour of every annotated blossom, and of the background."""
    with open(coco_path) as handle:
        data = json.load(handle)

    by_image = {}
    for annotation in data["annotations"]:
        by_image.setdefault(annotation["image_id"], []).append(annotation)
    images = {image["id"]: image for image in data["images"]}

    blossom, canopy = [], []
    taken = 0
    for image_id, annotations in by_image.items():
        if taken >= max_instances:
            break
        info = images[image_id]
        path = Path(image_root) / info["file_name"]
        if not path.exists():
            matches = list(Path(image_root).rglob(Path(info["file_name"]).name))
            if not matches:
                continue
            path = matches[0]

        pixels = srgb_to_linear(np.asarray(Image.open(path).convert("RGB")) / 255.0)
        height, width = pixels.shape[:2]

        covered = np.zeros((height, width), dtype=bool)
        for annotation in annotations:
            if taken >= max_instances:
                break
            mask = instance_mask(annotation, height, width)
            if mask.sum() < 20:
                continue
            covered |= mask
            blossom.append(pixels[mask].mean(axis=0))
            taken += 1

        # Everything not labelled is canopy, branch or sky; sampling it gives
        # the contrast the detector actually sees the blossom against.
        rest = np.flatnonzero(~covered.ravel())
        if len(rest):
            pick = np.random.default_rng(0).choice(rest, size=min(20000, len(rest)), replace=False)
            canopy.append(pixels.reshape(-1, 3)[pick].mean(axis=0))

    return np.array(blossom), np.array(canopy)


def describe(name, blossom, canopy):
    lab = linear_to_lab(blossom)
    row = {
        "name": name,
        "n": len(blossom),
        "L": np.percentile(lab[:, 0], [10, 50, 90]),
        "a": np.median(lab[:, 1]),
        "b": np.median(lab[:, 2]),
    }
    if len(canopy):
        bg = linear_to_lab(canopy)
        row["bg_L"] = np.median(bg[:, 0])
        row["contrast"] = row["L"][1] - row["bg_L"]
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        action="append",
        required=True,
        metavar="NAME=COCO:IMAGES",
        help="repeatable; e.g. basler=ann/instances.json:images/default",
    )
    parser.add_argument("--max-instances", type=int, default=1500)
    args = parser.parse_args()

    rows = []
    for spec in args.dataset:
        name, _, rest = spec.partition("=")
        coco, _, images = rest.partition(":")
        blossom, canopy = blossom_colours(coco, images, args.max_instances)
        if not len(blossom):
            print(f"{name}: no instances resolved (check the image path)")
            continue
        rows.append(describe(name, blossom, canopy))

    header = f"{'':<22}{'n':>6}{'L p10':>8}{'L p50':>8}{'L p90':>8}{'a*':>8}{'b*':>8}{'bg L':>8}{'contrast':>10}"
    print(header)
    print("-" * len(header))
    for row in rows:
        print(
            f"{row['name']:<22}{row['n']:>6}{row['L'][0]:>8.1f}{row['L'][1]:>8.1f}"
            f"{row['L'][2]:>8.1f}{row['a']:>8.1f}{row['b']:>8.1f}"
            f"{row.get('bg_L', float('nan')):>8.1f}{row.get('contrast', float('nan')):>10.1f}",
        )
    print("\nL* is lightness 0-100, a* green(-)/red(+), b* blue(-)/yellow(+).")
    print("contrast = blossom L* minus background L*: how far the flower stands")
    print("out from the canopy, which is what survives at 27 px.")


if __name__ == "__main__":
    main()
