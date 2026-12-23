"""Package a trained YOLO-seg model for the Orin: ONNX + yaml + metrics + plain-Python decoder.

Writes /home/workstation/oskar_assets/models/<name>/:
  <name>.onnx             FP32, opset 17, static 1x3xHxW (default 1216x1920), no NMS in the graph
  model.yaml              input/output spec, classes, thresholds, provenance
  metrics.json            copied from the evaluation run(s) given with --metrics
  yolo_seg_postprocess.py NumPy letterbox + decode + NMS + masks (scripts/yolo_seg_postprocess.py)
  check.jpg               decoder output on --check-image (ONNX Runtime, CPU)
FP16 is left to the Orin side (ModelOpt), as for the earlier exports.

    (Ultralytics env, YOLO_AUTOINSTALL=False, CUDA_VISIBLE_DEVICES=)
    python scripts/package_yolo_seg.py WEIGHTS.pt --name flower_yolo11m_v1 --classes flower \\
        --metrics results/yolo_kfold/.../metrics.json --check-image IMG.png
"""
import argparse
import importlib.util
import json
import os
import shutil
import sys
from datetime import date
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
OUT_ROOT = Path("/home/workstation/oskar_assets/models")


sys.dont_write_bytecode = True  # no __pycache__ inside the delivered folder


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("weights", type=Path)
    ap.add_argument("--name", required=True)
    ap.add_argument("--classes", required=True, help="comma list, in class-id order")
    ap.add_argument("--imgsz", default="1216,1920", help="H,W of the static graph")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.7)
    ap.add_argument("--metrics", nargs="*", default=[])
    ap.add_argument("--check-image", type=Path, default=None)
    ap.add_argument("--notes", default="")
    a = ap.parse_args()
    assert os.environ.get("YOLO_AUTOINSTALL") == "False", "set YOLO_AUTOINSTALL=False"
    from ultralytics import YOLO

    h, w = (int(v) for v in a.imgsz.split(","))
    out = OUT_ROOT / a.name
    out.mkdir(parents=True, exist_ok=True)
    onnx = Path(YOLO(str(a.weights)).export(format="onnx", imgsz=(h, w), opset=17, simplify=True,
                                             dynamic=False, half=False, nms=False, device="cpu"))
    shutil.copy(onnx, out / f"{a.name}.onnx")
    onnx.unlink()
    shutil.copy(ROOT / "scripts/yolo_seg_postprocess.py", out / "yolo_seg_postprocess.py")
    classes = [c.strip() for c in a.classes.split(",")]
    metrics = {}
    for m in a.metrics:
        metrics[m] = json.load(open(m))
    json.dump(metrics, open(out / "metrics.json", "w"), indent=2)
    nc = len(classes)
    yaml = f"""# {a.name} ({date.today()})
onnx: {a.name}.onnx
framework: Ultralytics YOLO-seg, exported FP32 opset 17, static shape, NMS not in the graph
input:
  name: images
  shape: [1, 3, {h}, {w}]
  dtype: float32
  format: RGB, /255, letterbox (resize to fit keeping aspect, centre, pad value 114/255)
outputs:
  - name: output0
    shape: [1, {4 + nc + 32}, N]
    meaning: per anchor cx, cy, w, h (input pixels), {nc} class scores (sigmoid applied), 32 mask coefficients
  - name: output1
    shape: [1, 32, {h // 4}, {w // 4}]
    meaning: mask prototypes; mask = sigmoid(coeffs @ protos), cropped to the box, upsampled, > 0.5
classes: {json.dumps({i: c for i, c in enumerate(classes)})}
postprocess: yolo_seg_postprocess.py (preprocess(), postprocess(); conf {a.conf}, class-aware NMS IoU {a.iou}, max 300)
weights_source: {a.weights}
notes: "{a.notes}"
"""
    (out / "model.yaml").write_text(yaml)
    if a.check_image:
        spec = importlib.util.spec_from_file_location("ysp", out / "yolo_seg_postprocess.py")
        ysp = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ysp)
        import numpy as np
        import onnxruntime as ort
        sess = ort.InferenceSession(str(out / f"{a.name}.onnx"), providers=["CPUExecutionProvider"])
        bgr = cv2.imread(str(a.check_image))
        x, lb = ysp.preprocess(bgr, h, w)
        o0, o1 = sess.run(None, {"images": x})
        res = ysp.postprocess(o0, o1, lb, bgr.shape[:2], conf=a.conf, iou=a.iou)
        ov = bgr.copy()
        for r in res:
            ov[r["mask"]] = (0.5 * ov[r["mask"]] + np.array([0, 0, 127])).astype(np.uint8)
            x0, y0, x1, y1 = map(int, r["box"])
            cv2.rectangle(ov, (x0, y0), (x1, y1), (0, 255, 255), 2)
        cv2.imwrite(str(out / "check.jpg"), ov, [cv2.IMWRITE_JPEG_QUALITY, 85])
        print(f"check: {len(res)} instances on {a.check_image.name}")
    print(f"packaged -> {out}")


if __name__ == "__main__":
    sys.exit(main())
