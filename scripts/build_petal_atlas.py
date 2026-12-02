"""Cut real petal patches from one fold's training frames into a texture atlas.

For scripts/generate_dataset.py --petal-texture-atlas: the "how much would
realistic petal texture buy" arm. Patches come only from the fold's own
training frames (train_plain_interior, no augmented tiles), so no test frame
leaks into the render. Per flower instance one point is drawn on the petal
ring, away from the centre (anthers) and from the outline (background), and a
square patch around it is resized to one atlas cell.

    python scripts/build_petal_atlas.py K   # results/realtex/atlas_fold{K}.png + .json
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from pycocotools import mask as mask_utils

ROOT = Path(__file__).resolve().parents[1]
KFOLD = ROOT / "data/processed/basler_kfold"
OUT = ROOT / "results/realtex"
GRID = 16
CELL = 64
MIN_HALF = 5    # patch half-side in px; smaller flowers carry too little petal
MAX_HALF = 16


def petal_patch(image, mask, rng):
    """A square of petal from one flower mask, or None if it is too small."""
    dist = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    ys, xs = np.nonzero(mask)
    cy, cx = ys.mean(), xs.mean()
    radius = np.sqrt(len(ys) / np.pi)
    r = np.hypot(ys - cy, xs - cx) / radius
    ok = (r > 0.45) & (r < 0.85) & (dist[ys, xs] >= MIN_HALF)
    if not ok.any():
        return None
    k = rng.choice(np.flatnonzero(ok))
    y, x = ys[k], xs[k]
    half = int(min(dist[y, x], MAX_HALF))
    patch = image[y - half:y + half, x - half:x + half]
    if patch.shape[:2] != (2 * half, 2 * half):
        return None
    return cv2.resize(patch, (CELL, CELL), interpolation=cv2.INTER_CUBIC)


def main(k):
    rng = np.random.default_rng(k)
    coco = json.load(open(KFOLD / f"fold{k}/annotations/train_plain_interior.json"))
    by_image = {}
    for a in coco["annotations"]:
        by_image.setdefault(a["image_id"], []).append(a)
    patches = []
    for im in coco["images"]:
        image = cv2.imread(str(KFOLD / "tiles" / im["file_name"]))
        for a in by_image.get(im["id"], []):
            seg = a["segmentation"]
            if isinstance(seg, list) or isinstance(seg.get("counts"), list):
                seg = mask_utils.frPyObjects(seg, im["height"], im["width"])
                seg = mask_utils.merge(seg) if isinstance(seg, list) else seg
            p = petal_patch(image, mask_utils.decode(seg).astype(bool), rng)
            if p is not None:
                patches.append(p)
    n = GRID * GRID
    picked = rng.choice(len(patches), size=n, replace=len(patches) < n)
    atlas = np.zeros((GRID * CELL, GRID * CELL, 3), np.uint8)
    for c, i in enumerate(picked):
        # Blender's image v axis runs bottom-up; cell (i, j) of realtex_cell is
        # column i from the left, row j from the bottom.
        col, row = c % GRID, c // GRID
        y0 = (GRID - 1 - row) * CELL
        atlas[y0:y0 + CELL, col * CELL:(col + 1) * CELL] = patches[i]
    OUT.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(OUT / f"atlas_fold{k}.png"), atlas)
    json.dump({"grid": GRID, "cell": CELL, "fold": k, "candidates": len(patches)},
              open(OUT / f"atlas_fold{k}.json", "w"), indent=1)
    print(f"fold{k}: {len(patches)} petal patches from {len(coco['images'])} tiles -> {OUT}/atlas_fold{k}.png")


if __name__ == "__main__":
    main(int(sys.argv[1]))
