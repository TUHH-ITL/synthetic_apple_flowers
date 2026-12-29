"""Compare flower models on the labelled ZED X frames (no flower labels there): counts, box sizes, crop sheet.

For each model: detections per frame at conf 0.25 / 0.5 and the box size percentiles (max side, px) at the ZED's
native input. Detections of one model with no box of the other at IoU >= 0.3 are cut out (64 px tiles, 2x the box,
score in the corner) into OUT_DIR/only_<i>.jpg, so a reader can see what each model finds that the other misses.

    python scripts/compare_flower_zed.py OUT_DIR W1 W2 [--imgsz 1920 --device cpu]
"""
import argparse
import glob
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FRAMES = sorted(glob.glob(str(ROOT / "data/real_wood/labelled/zedx_obstacle_test/images/*")) +
                glob.glob(str(ROOT / "data/real_wood/labelled/zedx_obstacle_train/images/*")))


def iou(a, b):
    x1, y1 = np.maximum(a[:, None, :2], b[None, :, :2]).transpose(2, 0, 1)
    x2, y2 = np.minimum(a[:, None, 2:], b[None, :, 2:]).transpose(2, 0, 1)
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda r: (r[:, 2] - r[:, 0]) * (r[:, 3] - r[:, 1])
    return inter / (area(a)[:, None] + area(b)[None] - inter + 1e-9)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=Path)
    ap.add_argument("weights", nargs=2)
    ap.add_argument("--imgsz", type=int, default=1920)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--tiles", type=int, default=80)
    a = ap.parse_args()
    from ultralytics import YOLO
    a.out.mkdir(parents=True, exist_ok=True)
    models = [YOLO(w) for w in a.weights]
    res = {w: {"n025": [], "n050": [], "sizes": []} for w in a.weights}
    only = [[], []]
    for f in FRAMES:
        img = cv2.imread(f)
        boxes = []
        for w, m in zip(a.weights, models):
            r = m.predict(img, imgsz=a.imgsz, conf=0.25, device=a.device, verbose=False)[0]
            b, s = r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()
            res[w]["n025"].append(int(len(s)))
            res[w]["n050"].append(int((s >= 0.5).sum()))
            res[w]["sizes"] += np.maximum(b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]).tolist()
            boxes.append((b, s))
        for i in (0, 1):
            (b, s), (o, _) = boxes[i], boxes[1 - i]
            m = iou(b, o).max(1) if len(o) and len(b) else np.zeros(len(b))
            for k in np.where(m < 0.3)[0]:
                x1, y1, x2, y2 = b[k]
                cx, cy, h = (x1 + x2) / 2, (y1 + y2) / 2, max(x2 - x1, y2 - y1)
                r = max(16, int(h))
                crop = img[max(0, int(cy - r)):int(cy + r), max(0, int(cx - r)):int(cx + r)]
                if crop.size:
                    t = cv2.resize(crop, (64, 64), interpolation=cv2.INTER_AREA)
                    cv2.putText(t, f"{s[k]:.2f}", (1, 10), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (0, 255, 255), 1)
                    only[i].append((float(s[k]), t))
    summary = {}
    for w in a.weights:
        sz = np.array(res[w]["sizes"])
        summary[w] = {"total_conf025": sum(res[w]["n025"]), "total_conf050": sum(res[w]["n050"]),
                      "per_frame_conf025": res[w]["n025"],
                      "size_px_p10_50_90": np.percentile(sz, [10, 50, 90]).round(1).tolist() if len(sz) else []}
    for i in (0, 1):
        summary[a.weights[i]]["only_this_model"] = len(only[i])
        t = [x[1] for x in sorted(only[i], key=lambda x: -x[0])[:a.tiles]]
        if t:
            t += [np.zeros_like(t[0])] * (-len(t) % 10)
            sheet = np.vstack([np.hstack(t[r:r + 10]) for r in range(0, len(t), 10)])
            cv2.imwrite(str(a.out / f"only_{i}.jpg"), sheet)
    summary["frames"] = len(FRAMES)
    (a.out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({w: {k: v for k, v in s.items() if k != "per_frame_conf025"} for w, s in summary.items()
                      if isinstance(s, dict)}, indent=1))


if __name__ == "__main__":
    main()
