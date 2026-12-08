"""Evaluate a wood_segformer model on Isaac wrist frames and calibrate the
thick-wood width cut-off.

Isaac frames (oskar_mapping's wrist renders) come as NNNN_rgb.png,
NNNN_instances.npz (key "ids") and NNNN_labels.json (id -> prim path). All wood
is tree_trunk + tree_branches_thick + tree_twigs; the collision map keeps only
trunk + thick branches. The model is trained on all wood, so thin parts are
dropped afterwards: a predicted wood pixel is kept when the local half-width
(distance transform of the wood mask, dilated over the component so a whole
branch shares its width) reaches W px. This sweeps W against the thick labels.

    python scripts/eval_wood_isaac.py MODEL_DIR FRAMES_DIR [--out results.json]
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from wood_segformer_infer import WoodSegmenter  # noqa: E402

ALL = ("tree_trunk", "tree_branches_thick", "tree_twigs")
THICK = ("tree_trunk", "tree_branches_thick")
WIDTHS = (0, 2, 3, 4, 6, 8, 10, 12, 16, 20)


def gt_masks(frames, n):
    lab = json.load(open(frames / f"{n}_labels.json"))
    ids = np.load(frames / f"{n}_instances.npz")["ids"]
    if ids.ndim == 3:
        ids = sum(ids[..., c].astype(np.int64) << (8 * (ids.shape[2] - 1 - c)) for c in range(ids.shape[2]))

    def sel(keys):
        k = [int(i) for i, v in lab.items() if i.isdigit() and int(i) > 1 and any(s in str(v) for s in keys)]
        return np.isin(ids, k)
    return sel(ALL), sel(THICK)


def thick_only(wood, w):
    """Keep wood pixels whose local half-width is at least w px."""
    if w == 0:
        return wood
    dist = cv2.distanceTransform(wood.astype(np.uint8), cv2.DIST_L2, 5)
    core = dist >= w
    # Grow the core back out to the branch edges it came from.
    grown = cv2.dilate(core.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * w + 1, 2 * w + 1)))
    return wood & grown.astype(bool)


def stats(pred, gt):
    tp, fp, fn = (pred & gt).sum(), (pred & ~gt).sum(), (~pred & gt).sum()
    return np.array([tp, fp, fn], np.int64)


def summary(c):
    tp, fp, fn = c
    return {"iou": tp / max(tp + fp + fn, 1), "precision": tp / max(tp + fp, 1), "recall": tp / max(tp + fn, 1)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model")
    ap.add_argument("frames", type=Path)
    ap.add_argument("--thr", type=float, default=0.5)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()

    seg = WoodSegmenter(a.model)
    c_all = np.zeros(3, np.int64)
    c_thick = {w: np.zeros(3, np.int64) for w in WIDTHS}
    names = sorted(p.name[:-len("_rgb.png")] for p in a.frames.glob("*_rgb.png"))
    for n in names:
        gt_all, gt_thick = gt_masks(a.frames, n)
        pred = seg.segment(cv2.imread(str(a.frames / f"{n}_rgb.png"))) > a.thr
        c_all += stats(pred, gt_all)
        for w in WIDTHS:
            c_thick[w] += stats(thick_only(pred, w), gt_thick)
    res = {"frames": len(names), "all_wood": summary(c_all),
           "thick_by_half_width_px": {w: summary(c) for w, c in c_thick.items()}}
    best = max(WIDTHS, key=lambda w: res["thick_by_half_width_px"][w]["iou"])
    res["best_half_width_px"] = best
    print(f"{len(names)} frames; all wood " + " ".join(f"{k} {v:.3f}" for k, v in res["all_wood"].items()))
    for w in WIDTHS:
        r = res["thick_by_half_width_px"][w]
        print(f"  thick, half-width >= {w:2d} px: " + " ".join(f"{k} {v:.3f}" for k, v in r.items())
              + ("  <- best" if w == best else ""))
    if a.out:
        json.dump(res, open(a.out, "w"), indent=2)


if __name__ == "__main__":
    main()
