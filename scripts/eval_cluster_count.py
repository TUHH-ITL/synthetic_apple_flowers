"""Fruitlet count error per tagged cluster on the CMU sizing frames.

CMU labels only the tagged clusters (not exhaustive), so each labelled frame's cluster region is the box around
all its labelled fruitlets, padded by --pad of its size. A prediction counts towards that cluster when its box
centre lies inside the region. Per frame: error = predicted - labelled. Reports mean absolute error, mean signed
error (bias), share of exact counts and of counts within +-1, at each confidence threshold.

    python scripts/eval_cluster_count.py weights.pt out.json [--conf 0.25 0.5] [--imgsz 1440] [--pad 0.15]
"""
import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
GT = ROOT / "data/fruitlet_cmu/coco/test_labelled.json"
IMG = ROOT / "data/fruitlet_cmu/mask_rcnn/bb_seg_images"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("weights")
    ap.add_argument("out", type=Path)
    ap.add_argument("--conf", type=float, nargs="+", default=[0.25, 0.5])
    ap.add_argument("--imgsz", type=int, default=1440)
    ap.add_argument("--pad", type=float, default=0.15)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    from ultralytics import YOLO
    model = YOLO(a.weights)
    d = json.load(open(GT))
    by_img = {}
    for an in d["annotations"]:
        by_img.setdefault(an["image_id"], []).append(an["bbox"])
    frames = []
    for im in d["images"]:
        g = np.array(by_img.get(im["id"], []), float)
        if not len(g):
            continue
        x0, y0 = g[:, 0].min(), g[:, 1].min()
        x1, y1 = (g[:, 0] + g[:, 2]).max(), (g[:, 1] + g[:, 3]).max()
        px, py = a.pad * (x1 - x0), a.pad * (y1 - y0)
        x0, y0, x1, y1 = x0 - px, y0 - py, x1 + px, y1 + py
        r = model.predict(str(IMG / im["file_name"]), imgsz=a.imgsz, conf=min(a.conf), verbose=False, device=a.device)[0]
        b = r.boxes.xyxy.cpu().numpy()
        s = r.boxes.conf.cpu().numpy()
        cx, cy = (b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2
        inside = (cx >= x0) & (cx <= x1) & (cy >= y0) & (cy <= y1)
        frames.append({"file": im["file_name"], "gt": len(g),
                       "pred": {str(c): int((inside & (s >= c)).sum()) for c in a.conf}})
    res = {"weights": a.weights, "imgsz": a.imgsz, "pad": a.pad, "frames": len(frames),
           "gt_mean": float(np.mean([f["gt"] for f in frames]))}
    for c in a.conf:
        e = np.array([f["pred"][str(c)] - f["gt"] for f in frames])
        res[f"conf{c}"] = {"mae": float(np.abs(e).mean()), "bias": float(e.mean()),
                           "exact": float((e == 0).mean()), "within1": float((np.abs(e) <= 1).mean()),
                           "rel_mae": float(np.mean([abs(f["pred"][str(c)] - f["gt"]) / f["gt"] for f in frames]))}
    res["per_frame"] = frames
    a.out.parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "per_frame"}))


if __name__ == "__main__":
    main()
