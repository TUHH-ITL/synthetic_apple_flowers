"""Plain NumPy pre/post-processing for an Ultralytics YOLO-seg ONNX graph (no torch, no ultralytics).

Graph (exported with scripts/export_yolo_seg_onnx.py, imgsz 1216x1920, opset 17):
  input  images   float32 1x3xHxW, RGB, /255, letterboxed like Ultralytics: resized to fit,
                  centred, padded with 114/255 (1920x1200 -> 8 px above and below)
  output output0  float32 1x(4+nc+32)xN   per anchor: cx, cy, w, h (input pixels), nc class scores
                                          (already sigmoid), 32 mask coefficients
  output output1  float32 1x32x(H/4)x(W/4) mask prototypes

Result per instance, in full-resolution image coordinates: box (x0, y0, x1, y1), score, class,
and a boolean mask of the full image (or of the box crop with crop=True).

On the Orin the same code runs after TensorRT inference; only `run()` changes.

    python scripts/yolo_seg_postprocess.py MODEL.onnx IMAGE.png [--conf 0.25] [--out overlay.jpg]
"""
import argparse

import cv2
import numpy as np


def preprocess(bgr, in_h, in_w):
    """BGR uint8 HxW image -> 1x3xin_hxin_w float32 and (scale, pad_x, pad_y)."""
    h, w = bgr.shape[:2]
    s = min(in_h / h, in_w / w)
    nh, nw = round(h * s), round(w * s)
    img = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR) if (nh, nw) != (h, w) else bgr
    top, left = round((in_h - nh) / 2 - 0.1), round((in_w - nw) / 2 - 0.1)
    canvas = np.full((in_h, in_w, 3), 114, np.uint8)
    canvas[top:top + nh, left:left + nw] = img
    x = canvas[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
    return np.ascontiguousarray(x), (s, left, top)


def nms(boxes, scores, iou=0.7):
    order = scores.argsort()[::-1]
    keep = []
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    while order.size:
        i = order[0]
        keep.append(i)
        xx0 = np.maximum(boxes[i, 0], boxes[order[1:], 0])
        yy0 = np.maximum(boxes[i, 1], boxes[order[1:], 1])
        xx1 = np.minimum(boxes[i, 2], boxes[order[1:], 2])
        yy1 = np.minimum(boxes[i, 3], boxes[order[1:], 3])
        inter = np.clip(xx1 - xx0, 0, None) * np.clip(yy1 - yy0, 0, None)
        o = inter / (area[i] + area[order[1:]] - inter + 1e-9)
        order = order[1:][o <= iou]
    return np.array(keep, int)


def postprocess(out0, out1, letterbox, img_hw, conf=0.25, iou=0.7, max_det=300, crop=False):
    scale, left, top = letterbox
    p = out0[0].T  # N x (4+nc+32)
    nc = p.shape[1] - 4 - 32
    cls_scores = p[:, 4:4 + nc]
    cls = cls_scores.argmax(1)
    score = cls_scores[np.arange(len(p)), cls]
    sel = score > conf
    p, cls, score = p[sel], cls[sel], score[sel]
    xy, wh = p[:, :2], p[:, 2:4]
    boxes = np.concatenate([xy - wh / 2, xy + wh / 2], 1)
    # class-aware NMS by offsetting boxes per class
    keep = nms(boxes + cls[:, None] * 4096.0, score, iou)[:max_det]
    boxes, score, cls, coef = boxes[keep], score[keep], cls[keep], p[keep, 4 + nc:]
    protos = out1[0]  # 32 x mh x mw
    mh, mw = protos.shape[1:]
    in_h, in_w = mh * 4, mw * 4
    h, w = img_hw
    res = []
    if len(keep):
        m = 1 / (1 + np.exp(-(coef @ protos.reshape(32, -1)))).reshape(-1, mh, mw)
    for k in range(len(keep)):
        b_in = boxes[k]
        # crop the prototype-resolution mask to its box (as Ultralytics does), then upsample
        mk = m[k].copy()
        x0, y0, x1, y1 = (b_in / 4).round().astype(int)
        crop_m = np.zeros_like(mk)
        crop_m[max(y0, 0):max(y1, 0), max(x0, 0):max(x1, 0)] = 1
        mk *= crop_m
        full_in = cv2.resize(mk, (in_w, in_h), interpolation=cv2.INTER_LINEAR)
        nh, nw = round(h * scale), round(w * scale)
        full = cv2.resize(full_in[top:top + nh, left:left + nw], (w, h), interpolation=cv2.INTER_LINEAR) > 0.5
        box = np.clip((b_in - [left, top, left, top]) / scale, 0, [w, h, w, h])
        if crop:
            bx0, by0, bx1, by1 = box.astype(int)
            full = full[by0:by1 + 1, bx0:bx1 + 1]
        res.append({"box": box.tolist(), "score": float(score[k]), "class": int(cls[k]), "mask": full})
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("onnx")
    ap.add_argument("image")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    import onnxruntime as ort

    sess = ort.InferenceSession(a.onnx, providers=["CPUExecutionProvider"])
    _, _, in_h, in_w = sess.get_inputs()[0].shape
    bgr = cv2.imread(a.image)
    x, s = preprocess(bgr, in_h, in_w)
    out0, out1 = sess.run(None, {sess.get_inputs()[0].name: x})
    res = postprocess(out0, out1, s, bgr.shape[:2], conf=a.conf)
    print(f"{len(res)} instances")
    for r in res[:10]:
        print(f"  class {r['class']} score {r['score']:.2f} box {[round(v) for v in r['box']]} px {int(r['mask'].sum())}")
    if a.out:
        ov = bgr.copy()
        for r in res:
            ov[r["mask"]] = (0.5 * ov[r["mask"]] + [0, 0, 127]).astype(np.uint8)
            x0, y0, x1, y1 = map(int, r["box"])
            cv2.rectangle(ov, (x0, y0), (x1, y1), (0, 255, 255), 2)
        cv2.imwrite(a.out, ov)


if __name__ == "__main__":
    main()
