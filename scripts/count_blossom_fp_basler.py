"""Blossom-stage false positives of fruitlet YOLO-seg models on a held-out sensor/orchard/year: Basler frames of
full-bloom Elstar, 2024-04-15 (Esteburg A27, sensorbox 1; no fruitlets yet, so every detection is a false
positive). Read-only source; frames are only read into memory, nothing is copied. Different camera and scale from
FEM/ZED: use for a relative ranking of models only.

    (Ultralytics env, YOLO_AUTOINSTALL=False) python scripts/count_blossom_fp_basler.py OUT.json W1.pt [W2.pt ...]
        [--n 20] [--imgsz 1920] [--device cpu]
"""
import argparse
import json
from pathlib import Path

import cv2

SRC = Path("/home/workstation/ros2_ws/src/oskar/dataset/2024-04-15_10-59-41_Bluete_Elstar_Flaeche_A27_Esteburg_Sensorbox1")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("weights", nargs="+")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--imgsz", type=int, default=1920)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--sides", nargs="+", default=["Basler_Left_Elstar", "Basler_Right_Elstar"])
    a = ap.parse_args()
    from ultralytics import YOLO
    files = []
    per_side = a.n // len(a.sides)
    for s in a.sides:
        f = sorted((SRC / s).glob("*.png"))
        step = max(1, len(f) // per_side)
        files += f[step // 2::step][:per_side]
    imgs = [(f, cv2.imread(str(f))) for f in files]
    res = {"source": str(SRC), "frames": [f"{f.parent.name}/{f.name}" for f, _ in imgs], "imgsz": a.imgsz, "models": {}}
    for w in a.weights:
        m = YOLO(w)
        per = []
        for f, im in imgs:
            r = m.predict(im, imgsz=a.imgsz, conf=0.25, verbose=False, device=a.device)[0]
            s = r.boxes.conf.cpu().numpy().tolist()
            per.append({"n025": len(s), "n050": sum(v >= 0.5 for v in s)})
        res["models"][w] = {"total_conf025": sum(p["n025"] for p in per), "total_conf050": sum(p["n050"] for p in per),
                            "per_frame": per}
        print(w, res["models"][w]["total_conf025"], res["models"][w]["total_conf050"], flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
