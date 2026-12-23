"""Score an Ultralytics YOLO-seg model with pycocotools on a COCO split, the same way the
Detectron2 runs are scored (segm and bbox AP, max 100 detections per image), so the numbers
compare directly with results/real_kfold and results/m2f_kfold.

    (Ultralytics env) python scripts/eval_yolo_coco.py WEIGHTS.pt ANN.json IMAGE_DIR OUT_DIR [--imgsz 1024]

Writes OUT_DIR/metrics.json ({"segm": {...}, "bbox": {...}} with AP, AP50, AP75, APs, APm, APl)
and OUT_DIR/coco_instances_results.json.
"""
import argparse
import contextlib
import io
import json
from pathlib import Path

import numpy as np
from pycocotools import mask as mask_utils
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from ultralytics import YOLO

KEYS = ["AP", "AP50", "AP75", "APs", "APm", "APl"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("weights")
    ap.add_argument("ann")
    ap.add_argument("image_dir")
    ap.add_argument("out")
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--conf", type=float, default=0.01)
    ap.add_argument("--device", default=None, help="default: GPU if visible, else CPU")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    gt = COCO(a.ann)
    cat_ids = sorted(gt.getCatIds())
    model = YOLO(a.weights)
    res = []
    for img in gt.dataset["images"]:
        r = model.predict(str(Path(a.image_dir) / img["file_name"]), imgsz=a.imgsz, conf=a.conf, max_det=100,
                          retina_masks=True, device=a.device, verbose=False)[0]
        if r.masks is None:
            continue
        masks = r.masks.data.cpu().numpy().astype(np.uint8)
        boxes = r.boxes.xyxy.cpu().numpy()
        scores = r.boxes.conf.cpu().numpy()
        cls = r.boxes.cls.cpu().numpy().astype(int)
        for m, b, s, c in zip(masks, boxes, scores, cls):
            if c >= len(cat_ids):  # e.g. a COCO-80 model in a smoke test
                continue
            rle = mask_utils.encode(np.asfortranarray(m))
            rle["counts"] = rle["counts"].decode()
            res.append(dict(image_id=img["id"], category_id=cat_ids[c], segmentation=rle, score=float(s),
                            bbox=[float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])]))
    json.dump(res, open(out / "coco_instances_results.json", "w"))
    metrics = {}
    for iou in ("segm", "bbox"):
        if not res:
            metrics[iou] = {k: 0.0 for k in KEYS + ["AR100", "R50"]}
            continue
        dt = gt.loadRes(res)
        ev = COCOeval(gt, dt, iou)
        with contextlib.redirect_stdout(io.StringIO()):
            ev.evaluate()
            ev.accumulate()
        ev.summarize()
        metrics[iou] = {k: float(v) * 100 for k, v in zip(KEYS, ev.stats[:6])}
        # recall ignores false positives, so it stays meaningful on non-exhaustive labels
        metrics[iou]["AR100"] = float(ev.stats[8]) * 100
        metrics[iou]["R50"] = float(ev.eval["recall"][0, :, 0, -1].mean()) * 100
    json.dump(metrics, open(out / "metrics.json", "w"), indent=1)
    print(json.dumps({k: round(v["AP"], 2) for k, v in metrics.items()}))


if __name__ == "__main__":
    main()
