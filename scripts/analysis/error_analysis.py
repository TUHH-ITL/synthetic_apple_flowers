"""Where do the detectors go wrong on real Basler tiles, and what fixes it?

Sorts every error of a model on the k-fold interior test tiles (all 3 folds),
greedy matching at mask IoU 0.5 over detections with score >= --score:

  missed flowers (false negatives), by
    - partly found: the best detection covers it at IoU 0.1-0.5
    - small: under 400 px (about 20 x 20)
    - fragmented / occluded: the label's mask fills under 70 % of its
      convex hull (a flower partly hidden by leaves, branches or other
      flowers loses its round outline)
    - in a cluster: 3 or more other labels within one flower diameter
    - plain: none of the above
  false detections (false positives), by
    - duplicate: IoU >= 0.5 with a label another detection already took
    - mislocated: IoU 0.1-0.5 with a label (merged neighbours, split flower,
      bad outline)
    - background, split by the colour under the predicted mask:
      green (leaf/grass), bark (dull brown/grey), bright (sky or blown-out
      highlights), petal-like (white/pink: likely an unlabelled flower or bud)

Each model gets one row; comparing the zero-shot (synthetic only) model with
fine-tuned ones shows which error types the domain gap is made of.
Writes a contact sheet of examples per category for the first model.

    python scripts/analysis/error_analysis.py [--score 0.5] [--sheet OUT.jpg]
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from pycocotools import mask as M

ROOT = Path(__file__).resolve().parents[2]
KF = ROOT / "data/processed/basler_kfold"
RES = ROOT / "results/real_kfold"
MODELS = {  # label: run directory pattern (fold filled in)
    "procedural, 0 real frames": "fold{k}_procedural_zeroshot",
    "procedural + 1 frame": "fold{k}_procedural_train_1f_a",
    "procedural + all frames": "fold{k}_procedural_train_all",
    "coco + all frames": "fold{k}_coco_train_all",
    "mix + all frames": "fold{k}_mix_train_all",
}


def decode(seg, h, w):
    if isinstance(seg, list) or isinstance(seg.get("counts"), list):
        seg = M.frPyObjects(seg, h, w)
        seg = M.merge(seg) if isinstance(seg, list) else seg
    return seg


def solidity(mask):
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cs:
        return 1.0
    hull = cv2.convexHull(np.vstack(cs))
    return float(mask.sum()) / max(cv2.contourArea(hull), 1.0)


def colour_class(img, mask):
    """Classify the pixels under a mask: green / bark / bright / petal."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[mask.astype(bool)]
    if len(hsv) == 0:
        return "bright"
    h, s, v = np.median(hsv[:, 0]), np.median(hsv[:, 1]), np.median(hsv[:, 2])
    # OpenCV hue is 0-179. Petals: bright, little saturation, or pink/magenta hue.
    if 35 <= h <= 95 and s > 40:
        return "green"
    if v > 235 and s < 25:
        return "bright"
    if v > 150 and (s < 45 or h >= 140 or h <= 8):
        return "petal-like"
    return "bark"


def analyse(pattern, score, keep_examples=False):
    fn, fp = Counter(), Counter()
    n_gt = n_tp = 0
    examples = {}
    for k in range(3):
        gt = json.load(open(KF / f"fold{k}/annotations/real_test_interior.json"))
        path = RES / pattern.format(k=k) / "test_real_test_interior/inference/coco_instances_results.json"
        if not path.exists():
            return None
        preds = [d for d in json.load(open(path)) if d["score"] >= score]
        by_img = {}
        for a in gt["annotations"]:
            by_img.setdefault(a["image_id"], [[], []])[0].append(a)
        for d in preds:
            by_img.setdefault(d["image_id"], [[], []])[1].append(d)
        ims = {im["id"]: im for im in gt["images"]}
        for iid, (gts, ds) in by_img.items():
            im = ims[iid]
            h, w = im["height"], im["width"]
            img = cv2.imread(str(KF / "tiles" / im["file_name"]))
            g_rle = [decode(a["segmentation"], h, w) for a in gts]
            ds = sorted(ds, key=lambda d: -d["score"])
            d_rle = [d["segmentation"] for d in ds]
            iou = M.iou(d_rle, g_rle, [0] * len(g_rle)) if ds and gts else np.zeros((len(ds), len(gts)))
            n_gt += len(gts)
            taken = set()
            for i in range(len(ds)):
                order = np.argsort(-iou[i]) if len(gts) else []
                j = next((j for j in order if j not in taken and iou[i, j] >= 0.5), None)
                if j is not None:
                    taken.add(j)
                    n_tp += 1
                    continue
                best = float(iou[i].max()) if len(gts) else 0.0
                if best >= 0.5:
                    cat = "duplicate"
                elif best >= 0.1:
                    cat = "mislocated"
                else:
                    cat = "bg " + colour_class(img, M.decode(d_rle[i]))
                fp[cat] += 1
                if keep_examples:
                    examples.setdefault("FP " + cat, []).append((img, M.decode(d_rle[i]), (0, 0, 255)))
            centres = np.array([[a["bbox"][0] + a["bbox"][2] / 2, a["bbox"][1] + a["bbox"][3] / 2] for a in gts]) \
                if gts else np.zeros((0, 2))
            for j, a in enumerate(gts):
                if j in taken:
                    continue
                m = M.decode(g_rle[j])
                best = float(iou[:, j].max()) if len(ds) else 0.0
                diam = max(a["bbox"][2], a["bbox"][3])
                near = int((np.linalg.norm(centres - centres[j], axis=1) < diam).sum()) - 1
                if best >= 0.1:
                    cat = "partly found"
                elif m.sum() < 400:
                    cat = "small"
                elif solidity(m) < 0.7:
                    cat = "fragmented/occluded"
                elif near >= 3:
                    cat = "in cluster"
                else:
                    cat = "plain"
                fn[cat] += 1
                if keep_examples:
                    examples.setdefault("FN " + cat, []).append((img, m, (0, 255, 0)))
    return n_gt, n_tp, fn, fp, examples


def crop(img, mask, colour, size=128):
    ys, xs = np.nonzero(mask)
    cy, cx = int(ys.mean()), int(xs.mean())
    r = max(int(max(np.ptp(ys), np.ptp(xs)) * 1.2), 24)
    y0, x0 = max(cy - r, 0), max(cx - r, 0)
    c = img[y0:cy + r, x0:cx + r].copy()
    cs, _ = cv2.findContours(mask[y0:cy + r, x0:cx + r].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(c, cs, -1, colour, 1)
    return cv2.resize(c, (size, size))


def sheet(examples, out, per_row=10, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for cat in sorted(examples):
        ex = examples[cat]
        pick = rng.choice(len(ex), size=min(per_row, len(ex)), replace=False)
        tiles = [crop(*ex[i]) for i in pick] + [np.zeros((128, 128, 3), np.uint8)] * (per_row - len(pick))
        label = np.zeros((128, 200, 3), np.uint8)
        cv2.putText(label, cat, (4, 64), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        rows.append(np.hstack([label] + tiles))
    cv2.imwrite(str(out), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 90])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--score", type=float, default=0.5)
    ap.add_argument("--sheet", default=None, help="contact sheet of the first model's errors")
    args = ap.parse_args()
    fn_cats = ["partly found", "small", "fragmented/occluded", "in cluster", "plain"]
    fp_cats = ["duplicate", "mislocated", "bg petal-like", "bg green", "bg bark", "bg bright"]
    print(f"score >= {args.score}; counts summed over 3 folds; FN as % of labels, FP per 100 labels")
    print("model".ljust(28) + "recall  " + " ".join(c[:12].rjust(12) for c in fn_cats) + " | "
          + " ".join(c[:12].rjust(12) for c in fp_cats))
    for i, (name, pat) in enumerate(MODELS.items()):
        r = analyse(pat, args.score, keep_examples=bool(args.sheet) and i == 0)
        if r is None:
            continue
        n_gt, n_tp, fn, fp, ex = r
        print(name.ljust(28) + f"{n_tp / n_gt:6.2f}  "
              + " ".join(f"{100 * fn[c] / n_gt:12.1f}" for c in fn_cats) + " | "
              + " ".join(f"{100 * fp[c] / n_gt:12.1f}" for c in fp_cats))
        if ex:
            sheet(ex, args.sheet)


if __name__ == "__main__":
    main()
