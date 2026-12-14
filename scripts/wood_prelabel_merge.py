"""Merge the wood SegFormer's mask into SAM 3 label maps for better CVAT pre-labels.

The SegFormer (fine-tuned on hand-corrected frames) decides *where* wood is;
SAM 3 only decides *which kind*:

    SAM trunk/branch, model not wood  -> none (SAM false positive)
    SAM none, model wood              -> trunk or branch of the nearest SAM wood
                                         pixel (branch if SAM found no wood)
    SAM post/wire                     -> kept as is

Writes OUT/labels/<stem>.png and OUT/annotations.json in the sam3_prelabel_wood.py
layout, so labelmap_to_coco.py turns it into CVAT polygons:

    python scripts/wood_prelabel_merge.py data/real_wood/sam3/basler \
        --images data/real_wood/basler --model results/wood/real_basler/final \
        --out data/real_wood/prelabel_v2/basler
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from wood_segformer_infer import WoodSegmenter  # noqa: E402

TRUNK, BRANCH = 1, 2


def merge(sam, wood):
    out = sam.copy()
    sam_wood = (sam == TRUNK) | (sam == BRANCH)
    out[sam_wood & ~wood] = 0
    new = wood & (sam == 0)
    if new.any():
        if sam_wood.any():
            # label of the nearest SAM wood pixel (distance transform over its complement)
            _, idx = cv2.distanceTransformWithLabels((~sam_wood).astype(np.uint8), cv2.DIST_L2, 5,
                                                     labelType=cv2.DIST_LABEL_PIXEL)
            ys, xs = np.nonzero(sam_wood)
            lut = np.zeros(idx.max() + 1, np.uint8)
            lut[idx[ys, xs]] = sam[ys, xs]
            out[new] = lut[idx[new]]
        else:
            out[new] = BRANCH
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sam3_dir", type=Path)
    ap.add_argument("--images", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--thr", type=float, default=0.5)
    a = ap.parse_args()

    seg = WoodSegmenter(a.model)
    (a.out / "labels").mkdir(parents=True, exist_ok=True)
    shutil.copy(a.sam3_dir / "annotations.json", a.out / "annotations.json")
    for im in json.load(open(a.sam3_dir / "annotations.json"))["images"]:
        stem = Path(im["file_name"]).stem
        sam = cv2.imread(str(a.sam3_dir / "labels" / f"{stem}.png"), cv2.IMREAD_GRAYSCALE)
        wood = seg.segment(cv2.imread(str(a.images / im["file_name"]))) > a.thr
        out = merge(sam, wood)
        cv2.imwrite(str(a.out / "labels" / f"{stem}.png"), out)
        sw = np.isin(sam, (TRUNK, BRANCH))
        ow = np.isin(out, (TRUNK, BRANCH))
        print(f"{stem}: SAM wood {sw.mean():.1%}, merged {ow.mean():.1%}, removed {(sw & ~ow).mean():.1%}, "
              f"added {(ow & ~sw).mean():.1%}")


if __name__ == "__main__":
    main()
