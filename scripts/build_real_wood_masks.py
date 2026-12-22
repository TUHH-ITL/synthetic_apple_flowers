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
Brush masks (CVAT "mask" shapes: RLE over an inclusive bbox) are drawn too.

--classes obstacle writes 4-class label maps to labels/<stem>.png instead
(0 background, 1 wood, 2 post, 3 wire, 255 ignore). The far-row ignore applies
to unlabelled pixels as above; the --edge band goes around wood and post
outlines, and a --wire-edge band only outside wires (they are 3-10 px wide, an
inner band would erase them).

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
OBSTACLE = {"trunk": 1, "branch": 1, "post": 2, "wire": 3, "ignore": 255}


def shape_mask(s, h, w):
    m = np.zeros((h, w), np.uint8)
    if s["type"] == "polygon":
        pts = np.round(np.array(s["points"]).reshape(-1, 2)).astype(np.int32)
        cv2.fillPoly(m, [pts], 1)
    elif s["type"] == "mask":
        rle, (x0, y0, x1, y1) = s["points"][:-4], [int(v) for v in s["points"][-4:]]
        bw, bh = x1 - x0 + 1, y1 - y0 + 1
        flat = np.zeros(bw * bh, np.uint8)
        pos, val = 0, 0
        for n in rle:
            n = int(n)
            flat[pos:pos + n] = val
            pos, val = pos + n, 1 - val
        m[y0:y0 + bh, x0:x0 + bw] = flat.reshape(bh, bw)[: h - y0, : w - x0]
    return m.astype(bool)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("shapes", type=Path)
    ap.add_argument("--images", type=Path, required=True, help="root the CVAT file paths are relative to")
    ap.add_argument("--ignore", type=Path, help="auto_ignore_far.py OUT_DIR")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--edge", type=int, default=3)
    ap.add_argument("--wire-edge", type=int, default=1)
    ap.add_argument("--classes", choices=["wood", "obstacle"], default="wood")
    ap.add_argument("--task", type=int, help="only shapes of this CVAT task (dumps with a task field)")
    ap.add_argument("--frames", help="comma list of frame numbers to keep (e.g. the hand-checked ones)")
    a = ap.parse_args()
    keep = {int(f) for f in a.frames.split(",")} if a.frames else None

    by_frame = defaultdict(list)
    for i, s in enumerate(json.load(open(a.shapes))):
        if a.task is not None and s.get("task") != a.task or keep is not None and s["frame"] not in keep:
            continue
        if s["type"] in ("polygon", "mask") and not s.get("outside"):
            by_frame[s["file"]].append((s["z"], i, s))
    (a.out / "images").mkdir(parents=True, exist_ok=True)
    (a.out / ("labels" if a.classes == "obstacle" else "wood_masks")).mkdir(parents=True, exist_ok=True)
    for file, shapes in sorted(by_frame.items()):
        w, h = shapes[0][2]["size"]
        if a.classes == "obstacle":
            obstacle_frame(a, file, shapes, h, w)
            continue
        cls = np.zeros((h, w), np.uint8)          # 0 none, 1 wood, 2 other labelled
        for _, _, s in sorted(shapes, key=lambda t: (t[0], t[1])):
            cls[shape_mask(s, h, w)] = 1 if s["label"] in WOOD else 2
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


def obstacle_frame(a, file, shapes, h, w):
    lab = np.zeros((h, w), np.uint8)
    labelled = np.zeros((h, w), bool)
    for _, _, s in sorted(shapes, key=lambda t: (t[0], t[1])):
        if s["label"] not in OBSTACLE:
            continue
        m = shape_mask(s, h, w)
        lab[m] = OBSTACLE[s["label"]]
        labelled |= m
    stem = Path(file).stem
    out = lab.copy()
    if a.ignore:
        far = cv2.imread(str(a.ignore / "ignore" / f"{stem}.png"), cv2.IMREAD_GRAYSCALE) > 127
        out[far & ~labelled] = 255
    if a.edge > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * a.edge + 1, 2 * a.edge + 1))
        for c in (1, 2):
            m8 = (lab == c).astype(np.uint8)
            band = (cv2.dilate(m8, k) - cv2.erode(m8, k)) > 0
            out[band & (lab != 3)] = 255
    if a.wire_edge > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * a.wire_edge + 1, 2 * a.wire_edge + 1))
        wire = (lab == 3).astype(np.uint8)
        out[(cv2.dilate(wire, k) > 0) & (lab != 3)] = 255
    cv2.imwrite(str(a.out / "labels" / f"{stem}.png"), out)
    link = a.out / "images" / Path(file).name
    if not link.exists():
        link.symlink_to((a.images / file).resolve())
    frac = {n: np.mean(out == v) for n, v in (("wood", 1), ("post", 2), ("wire", 3), ("ignore", 255))}
    print(f"{stem}: " + ", ".join(f"{n} {f:.2%}" for n, f in frac.items()) + f", {len(shapes)} shapes")


if __name__ == "__main__":
    main()
