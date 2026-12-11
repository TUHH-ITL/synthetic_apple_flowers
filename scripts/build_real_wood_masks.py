"""Turn hand-corrected CVAT wood labels into training masks for train_wood_segformer.py.

Input is a shape dump from the CVAT task (frame, file, size, label, z, polygon
points), e.g. exported with Django's shell from the running CVAT. Per frame:

    trunk, branch     -> 255 wood
    post, wire, none  -> 0   not wood
    ignore            -> 128 (left out of the loss):
        - background rows from auto_ignore_far.py (unless a pixel was labelled;
          the labeller only covers the first row, so unlabelled far pixels can
          still be wood),
        - a band of --edge px around every wood outline (hand polygons are
          a few pixels off on thin branches).

Overlaps follow CVAT's drawing order: higher z_order, then later shape, on top.

    python scripts/build_real_wood_masks.py SHAPES.json --images data/real_wood \
        --ignore data/real_wood/auto_ignore/basler --out data/real_wood/labelled/basler
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

WOOD = {"trunk", "branch"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("shapes", type=Path)
    ap.add_argument("--images", type=Path, required=True, help="root the CVAT file paths are relative to")
    ap.add_argument("--ignore", type=Path, help="auto_ignore_far.py OUT_DIR")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--edge", type=int, default=3)
    a = ap.parse_args()

    by_frame = defaultdict(list)
    for i, s in enumerate(json.load(open(a.shapes))):
        if s["type"] == "polygon" and not s.get("outside"):
            by_frame[s["file"]].append((s["z"], i, s))
    (a.out / "images").mkdir(parents=True, exist_ok=True)
    (a.out / "wood_masks").mkdir(parents=True, exist_ok=True)
    for file, shapes in sorted(by_frame.items()):
        w, h = shapes[0][2]["size"]
        cls = np.zeros((h, w), np.uint8)          # 0 none, 1 wood, 2 other labelled
        for _, _, s in sorted(shapes, key=lambda t: (t[0], t[1])):
            pts = np.round(np.array(s["points"]).reshape(-1, 2)).astype(np.int32)
            cv2.fillPoly(cls, [pts], 1 if s["label"] in WOOD else 2)
        wood = cls == 1
        mask = np.where(wood, 255, 0).astype(np.uint8)
        stem = Path(file).stem
        if a.ignore:
            far = cv2.imread(str(a.ignore / "ignore" / f"{stem}.png"), cv2.IMREAD_GRAYSCALE) > 127
            mask[far & (cls == 0)] = 128
        if a.edge > 0:
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * a.edge + 1, 2 * a.edge + 1))
            w8 = wood.astype(np.uint8)
            mask[(cv2.dilate(w8, k) - cv2.erode(w8, k)) > 0] = 128
        cv2.imwrite(str(a.out / "wood_masks" / f"{stem}.png"), mask)
        link = a.out / "images" / Path(file).name
        if not link.exists():
            link.symlink_to((a.images / file).resolve())
        print(f"{stem}: wood {np.mean(mask == 255):.1%}, ignore {np.mean(mask == 128):.1%}, {len(shapes)} shapes")


if __name__ == "__main__":
    main()
