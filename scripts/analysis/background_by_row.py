"""What the background looks like, per tile row, for real tiles and for renders.

The real Basler frames carry their domain gap on the vertical axis: the
photographer shot blossom against the sky, so the top tile rows are mostly
blown sky and the bottom ones are canopy and ground. A render aimed at the
trunk has no such structure -- every row is the HDRI's ground past the last
tree row -- and a frame-wide average hides that completely, because the mean of
"all sky" and "all canopy" and the mean of "uniform background" are the same
number.

So everything here is reported per tile row, outside the annotated masks:

* **clip**   fraction of background pixels at 250 or above
* **sky**    fraction at least as blue as red, which passes for overcast sky
             and fails for the HDRI's ground and for foliage
* **veg**    fraction greener than both other channels by 8, i.e. foliage
* **lum**    mean background luminance

`sky` and `veg` are exposure-independent in a way clipping is not, so they are
the ones to compare between a render at one exposure and a camera at another.

Works on any COCO split: the real splits take their row from the `_row<n>`
suffix the tiler writes, a render from `tile_metadata.json`. The two grids are
only comparable when the render's full resolution matches the camera's -- the
Basler default was the transpose of the real 4608x5328, which put 9 rows
against the real 10 and compared different parts of the frame.
"""

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
from pycocotools import mask as maskutil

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


def rows_for(coco, dataset, meta_path):
    """Return {image_id: tile row}, from the file name or the render's metadata."""
    if meta_path and meta_path.exists():
        meta = json.loads(meta_path.read_text())
        meta = meta if isinstance(meta, list) else meta.get("tiles", [])
        if len(meta) == len(coco["images"]):
            return {r["id"]: t["tile_y"] for r, t in zip(coco["images"], meta)}
    out = {}
    for record in coco["images"]:
        hit = re.search(r"_row(\d+)", record["file_name"])
        if hit:
            out[record["id"]] = int(hit.group(1))
    return out


def settings_for(coco, meta_path):
    """Return {image_id: {setting: value}} for a render, or {} for a real split."""
    if not (meta_path and meta_path.exists()):
        return {}
    meta = json.loads(meta_path.read_text())
    meta = meta if isinstance(meta, list) else meta.get("tiles", [])
    if len(meta) != len(coco["images"]):
        return {}
    return {r["id"]: t for r, t in zip(coco["images"], meta)}


def run(label, coco_path, image_dir, meta_path, sample, seed, exposure_max,
        group_by="none", bands=3):
    coco = json.loads(Path(coco_path).read_text())
    rows = rows_for(coco, Path(image_dir), meta_path)
    settings = settings_for(coco, meta_path)

    keep = None
    if exposure_max is not None and meta_path and meta_path.exists():
        meta = json.loads(meta_path.read_text())
        meta = meta if isinstance(meta, list) else meta.get("tiles", [])
        if len(meta) == len(coco["images"]):
            keep = {r["id"] for r, t in zip(coco["images"], meta)
                    if t.get("exposure", 0.0) <= exposure_max}

    by_image = defaultdict(list)
    for annotation in coco["annotations"]:
        by_image[annotation["image_id"]].append(annotation)

    records = [r for r in coco["images"] if r["id"] in rows and r["id"] in by_image]
    if keep is not None:
        records = [r for r in records if r["id"] in keep]
    rng = np.random.default_rng(seed)
    if sample and len(records) > sample:
        records = [records[i] for i in rng.permutation(len(records))[:sample]]

    # Which group each tile belongs to. Aim height is continuous, so it is cut
    # into equal-count bands; the sky is already categorical.
    group_of = {}
    if group_by == "hdri" and settings:
        group_of = {i: settings[i].get("hdri", "?") for i in (r["id"] for r in records)}
    elif group_by == "aim" and settings:
        values = sorted(settings[r["id"]].get("aim_height", 0.0) for r in records)
        if values:
            edges = [values[int(len(values) * k / bands)] for k in range(1, bands)]
            for record in records:
                aim = settings[record["id"]].get("aim_height", 0.0)
                index = sum(aim >= e for e in edges)
                low = values[0] if index == 0 else edges[index - 1]
                high = edges[index] if index < len(edges) else values[-1]
                group_of[record["id"]] = f"aim {low:.0f}-{high:.0f}"

    acc = defaultdict(lambda: defaultdict(list))
    for record in records:
        path = Path(image_dir) / Path(record["file_name"]).name
        if not path.exists():
            hits = list(Path(image_dir).rglob(Path(record["file_name"]).name))
            if not hits:
                continue
            path = hits[0]
        array = np.array(Image.open(path).convert("RGB"))
        height, width = array.shape[:2]
        union = np.zeros((height, width), bool)
        for annotation in by_image[record["id"]]:
            union |= decode(annotation, height, width)
        background = ~union
        if not background.any():
            continue
        lum = array.astype(np.float32) @ LUMA
        r, g, b = (array[:, :, i].astype(np.int16) for i in range(3))
        row = acc[(group_of.get(record["id"], ""), rows[record["id"]])]
        row["clip"].append(float((lum[background] >= 250).mean()))
        row["sky"].append(float((b >= r)[background].mean()))
        row["veg"].append(float(((g > r + 8) & (g > b + 8))[background].mean()))
        row["lum"].append(float(lum[background].mean()))

    print(f"\n{label}: {len(records)} tiles")
    for group in sorted({g for g, _ in acc}):
        if group:
            print(f"  [{group}]")
        print(f"  {'row':>4s}{'tiles':>7s}{'clip':>9s}{'sky':>9s}{'veg':>9s}{'lum':>9s}")
        totals = defaultdict(list)
        for key in sorted(k for k in acc if k[0] == group):
            values = acc[key]
            print(f"  {key[1]:4d}{len(values['clip']):7d}"
                  + "".join(f"{np.mean(values[k]):9.3f}" for k in ("clip", "sky", "veg"))
                  + f"{np.mean(values['lum']):9.1f}")
            for k, v in values.items():
                totals[k].extend(v)
        if totals:
            print(f"  {'all':>4s}{len(totals['clip']):7d}"
                  + "".join(f"{np.mean(totals[k]):9.3f}" for k in ("clip", "sky", "veg"))
                  + f"{np.mean(totals['lum']):9.1f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", action="append", default=[],
                        help="a render directory, or label=coco.json=image_dir")
    parser.add_argument("--real", action="store_true",
                        help="also report the real Basler interior split")
    parser.add_argument("--sample", type=int, default=400)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-exposure", type=float, default=None,
                        help="renders only: skip poses brighter than this EV")
    parser.add_argument("--group-by", default="none", choices=("none", "aim", "hdri"),
                        help="renders only: split the row profile by aim height "
                             "band or by sky, which the pooled profile mixes")
    parser.add_argument("--bands", type=int, default=3,
                        help="equal-count aim height bands when --group-by aim")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[2]
    jobs = []
    if args.real:
        jobs.append((
            "BASLER real interior",
            root / "data/processed/basler_batch/annotations/real_test_interior.json",
            root / "data/processed/basler_batch/real_test",
            None,
        ))
    for spec in args.dataset:
        if "=" in spec:
            label, coco_path, image_dir = spec.split("=")
            jobs.append((label, Path(coco_path), Path(image_dir), None))
        else:
            path = Path(spec)
            jobs.append((path.name, path / "coco_annotations.json",
                         path / "images", path / "tile_metadata.json"))

    for label, coco_path, image_dir, meta_path in jobs:
        if not Path(coco_path).exists():
            print(f"\n{label}: missing {coco_path}")
            continue
        run(label, coco_path, image_dir, meta_path, args.sample, args.seed,
            args.max_exposure, args.group_by, args.bands)


if __name__ == "__main__":
    main()
