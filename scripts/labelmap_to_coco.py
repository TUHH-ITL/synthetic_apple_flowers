"""Turn SAM 3 wood label maps into non-overlapping COCO polygons for CVAT.

sam3_prelabel_wood.py writes one polygon per raw SAM instance, so the same trunk
found by several prompts (or as trunk and branch) comes out as stacked polygons.
This rebuilds the polygons from labels/<stem>.png, where each pixel already has
one class: one polygon per connected region of a class, so nothing overlaps.

Regions lying mostly (>= --far-frac) in the auto-ignore mask (background rows)
are dropped. File names get the CVAT task prefix (the share folder name).

    python scripts/labelmap_to_coco.py data/real_wood/sam3/basler \
        --ignore data/real_wood/auto_ignore/basler --prefix basler/ \
        --out data/real_wood/sam3/basler/annotations_first_row_cvat.json
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

NAMES = {1: "trunk", 2: "branch", 3: "post", 4: "wire"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sam3_dir", type=Path)
    ap.add_argument("--ignore", type=Path, help="auto_ignore_far.py OUT_DIR")
    ap.add_argument("--prefix", default="")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--far-frac", type=float, default=0.5)
    ap.add_argument("--min-area", type=int, default=50)
    a = ap.parse_args()

    src = json.load(open(a.sam3_dir / "annotations.json"))
    coco = {"images": [], "annotations": [],
            "categories": [{"id": k, "name": v, "supercategory": ""} for k, v in NAMES.items()]}
    for im in src["images"]:
        stem = Path(im["file_name"]).stem
        label = cv2.imread(str(a.sam3_dir / "labels" / f"{stem}.png"), cv2.IMREAD_GRAYSCALE)
        far = None
        if a.ignore:
            far = cv2.imread(str(a.ignore / "ignore" / f"{stem}.png"), cv2.IMREAD_GRAYSCALE) > 127
        coco["images"].append({**im, "file_name": a.prefix + im["file_name"]})
        for cid in NAMES:
            n, comp = cv2.connectedComponents((label == cid).astype(np.uint8), connectivity=8)
            for r in range(1, n):
                region = comp == r
                area = int(region.sum())
                if area < a.min_area or (far is not None and far[region].mean() >= a.far_frac):
                    continue
                # RETR_CCOMP + filling holes is not needed for thin wood; outer contour only.
                cs, _ = cv2.findContours(region.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                for c in cs:
                    if len(c) < 3 or cv2.contourArea(c) < 20:
                        continue
                    poly = c.reshape(-1).astype(float).tolist()
                    x, y = poly[0::2], poly[1::2]
                    coco["annotations"].append({
                        "id": len(coco["annotations"]) + 1, "image_id": im["id"], "category_id": cid,
                        "segmentation": [poly], "area": float(cv2.contourArea(c)), "iscrowd": 0,
                        "bbox": [min(x), min(y), max(x) - min(x), max(y) - min(y)]})
    json.dump(coco, open(a.out, "w"))
    print(f"{len(coco['images'])} images, {len(coco['annotations'])} polygons -> {a.out}")


if __name__ == "__main__":
    main()
