"""Score an obstacle SegFormer at several input sizes against full-resolution real labels.

Each frame is resized (INTER_AREA) to the input size, the logits are upsampled
bilinearly to the label resolution (as the ONNX graph with --label-size does)
and the argmax is scored against the untouched labels (255 = ignore). Runs on
CPU by default so it does not compete for the GPU.

    python scripts/eval_obstacle_sizes.py WEIGHTS_DIR REAL_DIR --sizes 1920x1200 1440x900
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from transformers import SegformerForSemanticSegmentation

NAMES = ["background", "wood", "post", "wire"]
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("weights")
    ap.add_argument("real", type=Path, help="dir with images/ and labels/")
    ap.add_argument("--sizes", nargs="+", default=["1920x1200", "1440x900", "1280x800"])
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    model = SegformerForSemanticSegmentation.from_pretrained(a.weights).eval()
    frames = sorted((a.real / "labels").glob("*.png"))
    n = len(NAMES)
    for size in a.sizes:
        w, h = map(int, size.split("x"))
        conf = np.zeros((n, n), np.int64)
        for lab_path in frames:
            lab = cv2.imread(str(lab_path), cv2.IMREAD_UNCHANGED)
            img = cv2.cvtColor(cv2.imread(str(a.real / "images" / lab_path.name)), cv2.COLOR_BGR2RGB)
            x = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
            x = torch.from_numpy(((x - MEAN) / STD).transpose(2, 0, 1)[None].copy())
            with torch.no_grad():
                logits = model(pixel_values=x).logits
                pred = F.interpolate(logits, size=lab.shape, mode="bilinear", align_corners=False).argmax(1)[0].numpy()
            v = lab != 255
            conf += np.bincount(lab[v].astype(np.int64) * n + pred[v], minlength=n * n).reshape(n, n)
        tp = np.diag(conf).astype(float)
        iou = tp / np.maximum(conf.sum(0) + conf.sum(1) - tp, 1)
        rec = tp / np.maximum(conf.sum(1), 1)
        prec = tp / np.maximum(conf.sum(0), 1)
        print(f"{size}: " + " ".join(f"{NAMES[c]} IoU {iou[c]:.3f} R {rec[c]:.3f} P {prec[c]:.3f}" for c in range(1, n))
              + f" | mIoU(fg) {iou[1:].mean():.3f}", flush=True)


if __name__ == "__main__":
    main()
