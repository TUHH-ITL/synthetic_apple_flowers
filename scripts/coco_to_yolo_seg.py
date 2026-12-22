"""Convert a COCO instance-segmentation split to the Ultralytics YOLO-seg layout.

    OUT/images/<split>/<file>  symlinks to the original images
    OUT/labels/<split>/<stem>.txt  one line per instance: class x1 y1 x2 y2 ... (normalised)

Polygons are used as given (several parts of one instance are joined into one
outline with Ultralytics' merge rule); RLE masks are traced with OpenCV (largest
outer contour plus the other parts joined). iscrowd annotations are skipped: the
evaluation (scripts/eval_yolo_coco.py) scores against the original COCO json, which
keeps them as ignore regions, so training and scoring see the same labels as
the Detectron2 runs.

    (run with the Ultralytics env: /home/workstation/oskar/venvs/yolo/bin/python)
    python scripts/coco_to_yolo_seg.py ANN.json IMAGE_DIR OUT SPLIT [--prefix p_]
"""
import argparse
import json
import os
from pathlib import Path

import cv2
import numpy as np
from pycocotools import mask as mask_utils


def merge_parts(parts):
    """Join several polygons of one instance into one outline (Ultralytics' own rule)."""
    from ultralytics.data.converter import merge_multi_segment
    return np.concatenate(merge_multi_segment([p.reshape(-1).tolist() for p in parts]), 0).reshape(-1, 2)


def ann_polygons(a, h, w):
    seg = a["segmentation"]
    if isinstance(seg, list):
        parts = [np.array(s, np.float64).reshape(-1, 2) for s in seg if len(s) >= 6]
    else:
        rle = mask_utils.frPyObjects(seg, h, w) if isinstance(seg.get("counts"), list) else seg
        m = mask_utils.decode(rle)
        cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cs = sorted(cs, key=cv2.contourArea, reverse=True)
        parts = [c.reshape(-1, 2).astype(np.float64) for c in cs if len(c) >= 3]
    return parts


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ann")
    ap.add_argument("image_dir")
    ap.add_argument("out")
    ap.add_argument("split")
    ap.add_argument("--prefix", default="", help="file-name prefix, to merge several sources in one split")
    a = ap.parse_args()
    d = json.load(open(a.ann))
    cats = {c["id"]: i for i, c in enumerate(sorted(d["categories"], key=lambda c: c["id"]))}
    by_img = {}
    for an in d["annotations"]:
        by_img.setdefault(an["image_id"], []).append(an)
    img_out = Path(a.out) / "images" / a.split
    lab_out = Path(a.out) / "labels" / a.split
    img_out.mkdir(parents=True, exist_ok=True)
    lab_out.mkdir(parents=True, exist_ok=True)
    n_inst = n_skip = 0
    for im in d["images"]:
        src = Path(a.image_dir) / im["file_name"]
        name = a.prefix + Path(im["file_name"]).name
        dst = img_out / name
        if not dst.exists():
            os.symlink(src.resolve(), dst)
        h, w = im["height"], im["width"]
        lines = []
        for an in by_img.get(im["id"], []):
            if an.get("iscrowd", 0):
                n_skip += 1
                continue
            parts = ann_polygons(an, h, w)
            if not parts:
                n_skip += 1
                continue
            poly = merge_parts(parts) if len(parts) > 1 else parts[0]
            poly = poly / [w, h]
            poly = np.clip(poly, 0, 1)
            lines.append(f"{cats[an['category_id']]} " + " ".join(f"{v:.5f}" for v in poly.reshape(-1)))
            n_inst += 1
        (lab_out / (Path(name).stem + ".txt")).write_text("\n".join(lines) + ("\n" if lines else ""))
    print(f"{a.ann} -> {img_out}: {len(d['images'])} images, {n_inst} instances, {n_skip} skipped (crowd/empty)")


if __name__ == "__main__":
    main()
