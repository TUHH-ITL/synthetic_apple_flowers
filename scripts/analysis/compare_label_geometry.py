"""Compare the shape statistics of synthetic and real COCO instance masks.

The point of this is not image quality: it checks that the *labels* mean the
same thing on both sides. A detector trained on masks shaped differently from
the ones it is scored against loses recall for reasons no amount of texture
work will fix.

Four statistics, chosen because each isolates a different way the conventions
can drift apart:

    area          apparent blossom size -- catches scale/standoff mismatch
    fill ratio    mask area / bbox area -- catches stems and other thin parts
                  being included, which inflate the box without filling it
    elongation    long side / short side -- same signal, seen from the box
    tiny fraction share of instances below a human-plausible area floor

Usage:
    python scripts/analysis/compare_label_geometry.py \
        --synthetic dataset_x/coco_annotations.json \
        --real labelled_real_images/annotations/instances_default.json
"""

import argparse
import json
from pathlib import Path

import numpy as np

TINY_AREA_PX = 50.0


def load(path):
    """Return per-instance (area, fill ratio, elongation) for a COCO file."""
    with open(path) as handle:
        data = json.load(handle)

    rows = []
    for ann in data["annotations"]:
        x, y, w, h = ann["bbox"]
        if w <= 0 or h <= 0:
            continue
        rows.append(
            (
                ann["area"],
                ann["area"] / (w * h),
                max(w, h) / min(w, h),
            ),
        )

    images = data["images"]
    meta = {
        "classes": [c["name"] for c in data["categories"]],
        "images": len(images),
        "resolution": f"{images[0]['width']}x{images[0]['height']}" if images else "?",
    }
    return np.array(rows), meta


def describe(name, rows, meta):
    area, fill, elong = rows[:, 0], rows[:, 1], rows[:, 2]
    return {
        "name": name,
        "classes": meta["classes"],
        "images": meta["images"],
        "resolution": meta["resolution"],
        "instances": len(rows),
        "area_p10": np.percentile(area, 10),
        "area_p50": np.median(area),
        "area_p90": np.percentile(area, 90),
        "fill_p50": np.median(fill),
        "elong_p50": np.median(elong),
        "elong_p90": np.percentile(elong, 90),
        "tiny_pct": 100.0 * (area < TINY_AREA_PX).mean(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synthetic", required=True, type=Path)
    parser.add_argument("--real", required=True, nargs="+", type=Path)
    args = parser.parse_args()

    stats = []
    for label, path in [("SYNTHETIC", args.synthetic)] + [
        (f"REAL {p.parent.parent.name}", p) for p in args.real
    ]:
        rows, meta = load(path)
        stats.append(describe(label, rows, meta))

    head = (
        f"{'':<26}{'imgs':>6}{'inst':>8}{'area p10':>10}{'area p50':>10}"
        f"{'area p90':>10}{'fill p50':>10}{'elong p50':>11}{'elong p90':>11}{'tiny %':>9}"
    )
    print(head)
    print("-" * len(head))
    for s in stats:
        print(
            f"{s['name']:<26}{s['images']:>6}{s['instances']:>8}"
            f"{s['area_p10']:>10.0f}{s['area_p50']:>10.0f}{s['area_p90']:>10.0f}"
            f"{s['fill_p50']:>10.2f}{s['elong_p50']:>11.2f}{s['elong_p90']:>11.2f}"
            f"{s['tiny_pct']:>9.1f}",
        )
    print()
    for s in stats:
        print(f"{s['name']:<26} {s['resolution']:>12}  classes: {s['classes']}")

    # The synthetic row is only usable if its class name matches the real one.
    synth, reals = stats[0], stats[1:]
    mismatched = [r for r in reals if set(r["classes"]) != set(synth["classes"])]
    if mismatched:
        print(
            "\nWARNING: class names differ between synthetic and real; "
            "a model trained on one cannot be scored against the other "
            "without an explicit label mapping.",
        )


if __name__ == "__main__":
    main()
