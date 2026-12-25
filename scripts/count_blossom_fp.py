"""Blossom-stage false positives of a fruitlet YOLO-seg model: detections on the 5 ZED X obstacle test
frames (April 2026, full bloom, no fruitlets), at native resolution. Every detection is a false positive.

    (Ultralytics env, YOLO_AUTOINSTALL=False) python scripts/count_blossom_fp.py WEIGHTS.pt [OUT.json]
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FRAMES = ROOT / "data/real_wood/labelled/zedx_obstacle_test/images"


def main():
    from ultralytics import YOLO

    model = YOLO(sys.argv[1])
    per = {}
    for f in sorted(FRAMES.iterdir()):
        r = model.predict(str(f), imgsz=1920, conf=0.25, verbose=False)[0]
        s = r.boxes.conf.cpu().numpy().tolist()
        per[f.name] = {"n025": len(s), "n050": sum(v >= 0.5 for v in s), "max": round(max(s, default=0.0), 3)}
    tot = {k: sum(v[k] for v in per.values()) for k in ("n025", "n050")}
    out = {"weights": sys.argv[1], "frames": per, "total_conf025": tot["n025"], "total_conf050": tot["n050"],
           "per_frame_conf025": round(tot["n025"] / len(per), 2)}
    print(json.dumps(out, indent=1))
    if len(sys.argv) > 2:
        Path(sys.argv[2]).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
