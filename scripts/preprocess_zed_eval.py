"""Tile the labelled ZED frames into an evaluation batch root.

The ZED domain is the project's second real scenario, and until now it had no
tiled form -- only 20 full 1920x1200 frames with 331 instances. A detector
trained on the ZED-scenario synthetic data has to be scored on ZED tiles that
were cut the same way the Basler ones were, or the two scenarios' numbers mean
different things.

So this mirrors the Basler pipeline's conventions exactly, taking them from
`experiments/preprocessing/real/s2_tile.py` and `s3_balance.py` rather than
restating them: 640 px tiles on a 512 px stride, the frame padded up to a whole
number of strides, per-tile masks clipped to the tile, instances under 16 px of
area or 4 px of bbox dropped, and empty tiles excluded (the Basler balance step
sets TARGET_EMPTY_RATIO to 0, having measured that keeping them hurt
Mask2Former and did nothing for Mask R-CNN).

Unlike the Basler pipeline there is no train/val/test split: these 20 frames
are an evaluation set only, because the ZED models train on synthetic data. All
flower-bearing tiles go into one `real_test` split.

20 frames is thin. It yields on the order of 150 tiles, against the Basler test
split's 15, so it is the better-powered of the two -- but both are small enough
that a difference between arms of a few AP should be read as indicative.
"""

import argparse
import importlib.util
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent


def load_tiler():
    """Borrow the Basler tiler's geometry helpers so the conventions match."""
    path = ROOT / "experiments" / "preprocessing" / "real" / "s2_tile.py"
    spec = importlib.util.spec_from_file_location("s2_tile", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", default=str(ROOT / "labelled_real_images_zed"),
        help="directory holding annotations/instances_default.json and images/default",
    )
    parser.add_argument("--out", default=str(ROOT / "data/processed/zed_batch"))
    parser.add_argument("--split", default="real_test")
    args = parser.parse_args()

    tiler = load_tiler()
    source = Path(args.source)
    coco = json.loads((source / "annotations" / "instances_default.json").read_text())

    by_image = defaultdict(list)
    for annotation in coco["annotations"]:
        by_image[annotation["image_id"]].append(annotation)

    out_root = Path(args.out)
    image_dir = out_root / args.split
    image_dir.mkdir(parents=True, exist_ok=True)
    (out_root / "annotations").mkdir(parents=True, exist_ok=True)

    tiles, annotations = [], []
    next_image_id, next_ann_id = 1, 1
    empty_tiles = 0

    for image in coco["images"]:
        source_path = source / "images" / "default" / image["file_name"]
        if not source_path.exists():
            print(f"[WARN] missing image, skipping: {source_path.name}")
            continue

        array = np.array(Image.open(source_path).convert("RGB"))
        height, width = array.shape[:2]
        pad_h = int(np.ceil(max(0, height - tiler.TILE_SIZE) / tiler.STRIDE) * tiler.STRIDE + tiler.TILE_SIZE)
        pad_w = int(np.ceil(max(0, width - tiler.TILE_SIZE) / tiler.STRIDE) * tiler.STRIDE + tiler.TILE_SIZE)
        padded = tiler.pad_image(array, pad_h, pad_w)
        stem = Path(image["file_name"]).stem

        for y in range(0, pad_h - tiler.TILE_SIZE + 1, tiler.STRIDE):
            for x in range(0, pad_w - tiler.TILE_SIZE + 1, tiler.STRIDE):
                tile_annotations = []
                for annotation in by_image[image["id"]]:
                    seg = annotation["segmentation"]
                    if isinstance(seg, list):
                        kept = []
                        for polygon in seg:
                            clipped = tiler.clip_polygon_to_tile(
                                polygon, tiler.box(x, y, x + tiler.TILE_SIZE, y + tiler.TILE_SIZE), x, y,
                            )
                            if clipped:
                                kept.append(clipped)
                        if not kept:
                            continue
                        flat = np.array([c for poly in kept for c in poly]).reshape(-1, 2)
                        x0, y0 = flat.min(axis=0)
                        x1, y1 = flat.max(axis=0)
                        bbox = [float(x0), float(y0), float(x1 - x0), float(y1 - y0)]
                        area = float(tiler.Polygon(flat).area) if len(flat) >= 3 else 0.0
                        if area < tiler.MIN_MASK_AREA or bbox[2] < tiler.MIN_BBOX_SIZE or bbox[3] < tiler.MIN_BBOX_SIZE:
                            continue
                        tile_annotations.append({"segmentation": kept, "bbox": bbox, "area": area})
                    else:
                        result = tiler.crop_rle_annotation(seg, x, y, tiler.TILE_SIZE, tiler.TILE_SIZE)
                        if not result:
                            continue
                        new_rle, bbox, area = result
                        if area < tiler.MIN_MASK_AREA or bbox[2] < tiler.MIN_BBOX_SIZE or bbox[3] < tiler.MIN_BBOX_SIZE:
                            continue
                        tile_annotations.append({"segmentation": new_rle, "bbox": bbox, "area": area})

                # Empty tiles are excluded, matching the Basler balance step.
                if not tile_annotations:
                    empty_tiles += 1
                    continue

                tile_name = f"{stem}_col{x // tiler.STRIDE}_row{y // tiler.STRIDE}.jpg"
                Image.fromarray(
                    padded[y:y + tiler.TILE_SIZE, x:x + tiler.TILE_SIZE],
                ).save(image_dir / tile_name, quality=95)

                tiles.append({
                    "id": next_image_id,
                    "file_name": tile_name,
                    "width": tiler.TILE_SIZE,
                    "height": tiler.TILE_SIZE,
                })
                for payload in tile_annotations:
                    annotations.append({
                        "id": next_ann_id,
                        "image_id": next_image_id,
                        "category_id": 1,
                        "iscrowd": 0,
                        **payload,
                    })
                    next_ann_id += 1
                next_image_id += 1

    payload = {
        "images": tiles,
        "annotations": annotations,
        "categories": [{"id": 1, "name": "appleflower", "supercategory": "flower"}],
    }
    (out_root / "annotations" / f"{args.split}.json").write_text(json.dumps(payload))

    print(
        f"{args.split}: {len(tiles)} flower-bearing tiles, {len(annotations)} instances "
        f"({empty_tiles} empty tiles excluded) -> {out_root}",
    )


if __name__ == "__main__":
    main()
