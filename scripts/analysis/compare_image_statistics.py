"""Compare real captures against our renders on sensor and material axes.

Mask geometry has had the attention so far, but a detector sees pixels, and a
render can carry a correct mask while looking nothing like a photograph. This
measures the axes a sensor profile would cover -- radiometry, clipping, noise,
sharpness, in-camera compression -- plus the colour of the blossoms themselves,
which is the material side.

Each number is reported for the real captures of a camera and for the synthetic
build that targets it, so the comparison is always within a scenario and never
across the two.

What each measure is for:

* **Radiometry**: channel means and the 1st/50th/99th percentiles of luminance.
  A render whose histogram sits in a different place is being tone-mapped
  differently from the camera, whatever its geometry does.
* **Clipping**: the fraction of pixels at or near 255 and at or near 0. Real
  cameras saturate constantly on sunlit white petals; Blender's default AgX
  view transform never reaches 255, and at a 27 px blossom a blown white blob
  is much of what a real flower looks like.
* **Noise**: the standard deviation of the image minus its 3x3 median, which
  leaves sensor noise and fine texture while removing edges. A path-traced
  render is clean apart from sampling noise, a photograph is not, and a
  detector can key on that difference.
* **Sharpness**: variance of the Laplacian. Renders are pin-sharp everywhere;
  real frames carry defocus away from the focal plane and some motion blur.
* **Blockiness**: mean absolute step across 8-px boundaries relative to steps
  elsewhere. JPEG leaves a signature here. The real tiles are written as JPEG,
  our renders as PNG, which is a domain difference nobody chose.
* **Blossom colour**: hue, saturation and value inside the annotated masks,
  which is what a material model has to reproduce and the one place where
  randomising materials would show up.
"""

import argparse
import json
import random
from pathlib import Path

import numpy as np
from PIL import Image
from pycocotools import mask as maskutil
from scipy import ndimage


def luminance(rgb):
    return rgb @ np.array([0.2126, 0.7152, 0.0722])


def measure(image, masks):
    rgb = image.astype(np.float32)
    lum = luminance(rgb)

    median = ndimage.median_filter(lum, size=3)
    residual = lum - median

    laplace = ndimage.laplace(lum)

    # Blockiness: steps across every 8th column against steps one px away.
    cols = rgb.shape[1]
    on_grid = [c for c in range(8, cols - 1, 8)]
    off_grid = [c for c in range(5, cols - 1, 8)]
    step_on = np.mean([np.abs(lum[:, c] - lum[:, c - 1]).mean() for c in on_grid]) if on_grid else 0.0
    step_off = np.mean([np.abs(lum[:, c] - lum[:, c - 1]).mean() for c in off_grid]) if off_grid else 0.0

    out = {
        "mean_r": rgb[:, :, 0].mean(),
        "mean_g": rgb[:, :, 1].mean(),
        "mean_b": rgb[:, :, 2].mean(),
        "lum_p1": np.percentile(lum, 1),
        "lum_p50": np.percentile(lum, 50),
        "lum_p99": np.percentile(lum, 99),
        "clip_high": float((lum >= 250).mean()),
        "clip_low": float((lum <= 5).mean()),
        "noise": float(residual.std()),
        "sharpness": float(laplace.var()),
        "blockiness": float(step_on / step_off) if step_off else 0.0,
    }

    if masks is not None and masks.any():
        hsv = np.array(Image.fromarray(image).convert("HSV"), dtype=np.float32)
        out["petal_hue"] = float(hsv[:, :, 0][masks].mean())
        out["petal_sat"] = float(hsv[:, :, 1][masks].mean())
        out["petal_val"] = float(hsv[:, :, 2][masks].mean())
        out["petal_val_std"] = float(hsv[:, :, 2][masks].std())
        # Spread of mean petal brightness between instances: how much variety
        # the material randomisation actually produces.
        out["petal_coverage"] = float(masks.mean())
    return out


def decode_union(annotations, height, width):
    union = np.zeros((height, width), dtype=bool)
    for annotation in annotations:
        seg = annotation["segmentation"]
        if isinstance(seg, list):
            rle = maskutil.merge(maskutil.frPyObjects(seg, height, width))
        elif isinstance(seg["counts"], list):
            rle = maskutil.frPyObjects(seg, height, width)
        else:
            rle = seg
        union |= maskutil.decode(rle).astype(bool)
    return union


def run(label, coco_path, image_dir, sample, seed):
    coco = json.loads(Path(coco_path).read_text())
    by_image = {}
    for annotation in coco["annotations"]:
        by_image.setdefault(annotation["image_id"], []).append(annotation)

    images = [i for i in coco["images"] if i["id"] in by_image]
    random.Random(seed).shuffle(images)
    images = images[:sample]

    rows = []
    formats = set()
    for record in images:
        path = Path(image_dir) / Path(record["file_name"]).name
        if not path.exists():
            matches = list(Path(image_dir).rglob(Path(record["file_name"]).name))
            if not matches:
                continue
            path = matches[0]
        formats.add(path.suffix.lower())
        array = np.array(Image.open(path).convert("RGB"))
        masks = decode_union(by_image[record["id"]], array.shape[0], array.shape[1])
        rows.append(measure(array, masks))

    if not rows:
        print(f"{label}: no images found")
        return None

    keys = sorted({k for row in rows for k in row})
    summary = {k: float(np.mean([row[k] for row in rows if k in row])) for k in keys}
    summary["_n"] = len(rows)
    summary["_formats"] = ",".join(sorted(formats))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    root = Path("/home/workstation/oskar/synthetic_apple_flowers")
    sets = [
        # The interior splits, not the full ones. s2_tile.py pads each frame to a
        # whole number of strides with black, so the tiles on the right and
        # bottom edges are part padding -- 60% black on average in the ZED set.
        # Measured on the full splits that padding was the whole of the real
        # tiles' "black pixels" and much of their apparent darkness: ZED
        # clip_low 0.1609 against 0.0001 interior, median 96.1 against 122.8.
        # Comparing our renders against those numbers would have had us chasing
        # a gap that our own tiler created.
        ("BASLER real", root / "data/processed/basler_batch/annotations/real_test_interior.json",
         root / "data/processed/basler_batch/real_test"),
        ("basler syn proc", root / "data/processed/scen_basler_procedural/annotations/synthetic_train.json",
         root / "data/processed/scen_basler_procedural/synthetic_train"),
        ("basler syn artist", root / "data/processed/scen_basler_artist/annotations/synthetic_train.json",
         root / "data/processed/scen_basler_artist/synthetic_train"),
        ("ZED real", root / "data/processed/zed_batch/annotations/real_test_interior.json",
         root / "data/processed/zed_batch/real_test"),
        ("zed syn proc", root / "data/processed/scen_zed_procedural/annotations/synthetic_train.json",
         root / "data/processed/scen_zed_procedural/synthetic_train"),
        ("zed syn artist", root / "data/processed/scen_zed_artist/annotations/synthetic_train.json",
         root / "data/processed/scen_zed_artist/synthetic_train"),
    ]

    results = {}
    for label, coco_path, image_dir in sets:
        if Path(coco_path).exists():
            results[label] = run(label, coco_path, image_dir, args.sample, args.seed)

    fields = [
        ("mean_r", "{:7.1f}"), ("mean_g", "{:7.1f}"), ("mean_b", "{:7.1f}"),
        ("lum_p1", "{:7.1f}"), ("lum_p50", "{:7.1f}"), ("lum_p99", "{:7.1f}"),
        ("clip_high", "{:7.4f}"), ("clip_low", "{:7.4f}"),
        ("noise", "{:7.2f}"), ("sharpness", "{:7.0f}"), ("blockiness", "{:7.3f}"),
        ("petal_hue", "{:7.1f}"), ("petal_sat", "{:7.1f}"), ("petal_val", "{:7.1f}"),
        ("petal_val_std", "{:7.1f}"), ("petal_coverage", "{:7.3f}"),
    ]
    labels = [lab for lab in results if results[lab]]
    print("\n" + " " * 16 + "".join(f"{lab[:17]:>18s}" for lab in labels))
    for key, fmt in fields:
        line = f"{key:16s}"
        for lab in labels:
            value = results[lab].get(key)
            line += f"{fmt.format(value):>18s}" if value is not None else " " * 18
        print(line)
    print(f"{'tiles sampled':16s}" + "".join(f"{results[l]['_n']:>18d}" for l in labels))
    print(f"{'format':16s}" + "".join(f"{results[l]['_formats']:>18s}" for l in labels))


if __name__ == "__main__":
    main()
