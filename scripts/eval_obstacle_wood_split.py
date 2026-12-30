"""Wood IoU on real frames split into thick wood and twigs by labelled width.

The real labels have a single wood class. Each labelled wood pixel gets the
local branch width (2 x distance to the mask edge, spread over the branch
cross-section by a grey dilation), and is called twig when that width is below
--twig-px (at label resolution). Every image pixel is then assigned to the
nearest labelled wood pixel's part (thick or twig), so predicted wood near a
twig counts towards the twig IoU and predicted wood near a trunk towards the
thick IoU. Ignore (255) pixels are left out as in eval_obstacle_sizes.py.

    python scripts/eval_obstacle_wood_split.py WEIGHTS REAL_DIR --size 960x608
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage
from transformers import SegformerForSemanticSegmentation

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
WOOD = 1


def width_map(wood):
    dt = cv2.distanceTransform(wood.astype(np.uint8), cv2.DIST_L2, 5)
    w = ndimage.grey_dilation(2 * dt, size=(15, 15))
    return np.where(wood, w, 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("weights")
    ap.add_argument("real", type=Path, help="dir with images/ and labels/")
    ap.add_argument("--size", default="1280x800")
    ap.add_argument("--twig-px", type=float, default=12.0, help="full width in label pixels below which wood is twig")
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    model = SegformerForSemanticSegmentation.from_pretrained(a.weights).eval()
    w_in, h_in = map(int, a.size.split("x"))
    inter = {"thick": 0, "twig": 0}
    union = {"thick": 0, "twig": 0}
    gt_px = {"thick": 0, "twig": 0}
    tp_px = {"thick": 0, "twig": 0}
    for lab_path in sorted((a.real / "labels").glob("*.png")):
        lab = cv2.imread(str(lab_path), cv2.IMREAD_UNCHANGED)
        img = cv2.cvtColor(cv2.imread(str(a.real / "images" / lab_path.name)), cv2.COLOR_BGR2RGB)
        x = cv2.resize(img, (w_in, h_in), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
        x = torch.from_numpy(((x - MEAN) / STD).transpose(2, 0, 1)[None].copy())
        with torch.no_grad():
            pred = F.interpolate(model(pixel_values=x).logits, size=lab.shape, mode="bilinear",
                                 align_corners=False).argmax(1)[0].numpy()
        wood = lab == WOOD
        wmap = width_map(wood)
        # nearest labelled wood pixel for every pixel
        _, (iy, ix) = ndimage.distance_transform_edt(~wood, return_indices=True)
        twig_zone = wmap[iy, ix] < a.twig_px
        valid = lab != 255
        pw = (pred == WOOD) & valid
        for part, zone in (("twig", twig_zone), ("thick", ~twig_zone)):
            g = wood & zone
            p = pw & zone
            inter[part] += int((g & p).sum())
            union[part] += int((g | p).sum())
            gt_px[part] += int(g.sum())
            tp_px[part] += int((g & p).sum())
    tot = gt_px["thick"] + gt_px["twig"]
    print(f"{a.size} twig<{a.twig_px:g}px: " + " ".join(
        f"{k} IoU {inter[k] / max(union[k], 1):.3f} R {tp_px[k] / max(gt_px[k], 1):.3f} share {gt_px[k] / max(tot, 1):.2f}"
        for k in ("thick", "twig")), flush=True)


if __name__ == "__main__":
    main()
