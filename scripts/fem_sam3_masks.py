"""Instance masks for the FEM fruitlet set from its oriented boxes, with SAM 3.

data/fruitlet_fem/<split>/{images,labels} holds YOLO-OBB labels (class, then 4
corners normalised). For every box, one positive click at the box centre goes to
the running SAM 3 click server (scripts/sam3_click_server.py, Unix socket); the
mask is clipped to the box grown by --grow, and the largest connected part kept.
A box whose mask covers less than --min-fill of the box falls back to the filled
ellipse inscribed in the box (flagged "fallback" in the annotation).

Writes COCO (category 1 "fruitlet") with polygon-free RLE masks, plus an overlay
sheet for a visual check.

    .venv/bin/python scripts/fem_sam3_masks.py --split test \\
        --out data/fruitlet_fem/coco/test_sam3.json --sheet results/fruitlet/fem_test_sam3_sheet.jpg
"""
import argparse
import base64
import http.client
import json
import os
import socket
from pathlib import Path

import cv2
import numpy as np
from pycocotools import mask as mask_util


class UnixHTTP(http.client.HTTPConnection):
    def __init__(self, path):
        super().__init__("localhost", timeout=120)
        self.path = path

    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.connect(self.path)


def click(sock, img_b64, x, y):
    c = UnixHTTP(sock)
    c.request("POST", "/click", json.dumps({"image": img_b64, "pos_points": [[x, y]], "neg_points": []}),
              {"Content-Type": "application/json"})
    out = json.loads(c.getresponse().read())
    if "error" in out:
        raise RuntimeError(out["error"])
    return out["rle"]


def decode(rle, h, w):
    runs = rle[:-4]
    flat = np.zeros(h * w, np.uint8)
    pos, val = 0, 0
    for r in runs:
        r = int(r)
        if val:
            flat[pos:pos + r] = 1
        pos += r
        val ^= 1
    return flat.reshape(h, w)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=Path("data/fruitlet_fem"))
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--sheet", type=Path, default=None)
    ap.add_argument("--sock", default=os.path.expanduser("~/cvat_sam3/sock/sam3.sock"))
    ap.add_argument("--grow", type=float, default=0.15, help="box growth (fraction of size) for clipping")
    ap.add_argument("--min-fill", type=float, default=0.35)
    a = ap.parse_args()

    images, anns, sheet = [], [], []
    n_fb = 0
    for k, ip in enumerate(sorted((a.root / a.split / "images").glob("*.jpg"))):
        lp = a.root / a.split / "labels" / (ip.stem + ".txt")
        img = cv2.imread(str(ip))
        h, w = img.shape[:2]
        images.append({"id": k, "file_name": str(ip.relative_to(a.root)), "width": w, "height": h})
        b64 = base64.b64encode(ip.read_bytes()).decode()
        ov = img.copy()
        for line in lp.read_text().split("\n") if lp.exists() else []:
            v = line.split()
            if len(v) != 9:
                continue
            pts = np.array(v[1:], float).reshape(4, 2) * [w, h]
            c = pts.mean(0)
            grown = (c + (pts - c) * (1 + a.grow)).astype(np.int32)
            boxm = np.zeros((h, w), np.uint8)
            cv2.fillPoly(boxm, [grown], 1)
            m = decode(click(a.sock, b64, float(c[0]), float(c[1])), h, w) & boxm
            n, lab, stats, _ = cv2.connectedComponentsWithStats(m)
            if n > 1:
                m = (lab == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)
            box_area = cv2.contourArea(pts.astype(np.float32))
            fallback = m.sum() < a.min_fill * box_area
            if fallback:
                n_fb += 1
                m = np.zeros((h, w), np.uint8)
                (cx, cy), (bw, bh), ang = cv2.minAreaRect(pts.astype(np.float32))
                cv2.ellipse(m, ((cx, cy), (bw, bh), ang), 1, -1)
            r = mask_util.encode(np.asfortranarray(m))
            r["counts"] = r["counts"].decode()
            x, y, bw, bh = cv2.boundingRect(m)
            anns.append({"id": len(anns) + 1, "image_id": k, "category_id": 1, "segmentation": r,
                         "area": int(m.sum()), "bbox": [x, y, bw, bh], "iscrowd": 0,
                         "obb": pts.round(1).tolist(), "fallback": bool(fallback)})
            col = (0, 0, 255) if fallback else (0, 255, 255)
            cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(ov, cs, -1, col, 1)
            cv2.polylines(ov, [pts.astype(np.int32)], True, (255, 0, 0), 1)
        if len(sheet) < 12:
            sheet.append(ov)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    json.dump({"images": images, "annotations": anns,
               "categories": [{"id": 1, "name": "fruitlet", "supercategory": "fruitlet"}]}, open(a.out, "w"))
    print(f"{len(images)} images, {len(anns)} fruitlets, {n_fb} ellipse fallbacks -> {a.out}")
    if a.sheet and sheet:
        rows = [np.hstack(sheet[i:i + 4]) for i in range(0, len(sheet) - len(sheet) % 4 or 4, 4)]
        a.sheet.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(a.sheet), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])


if __name__ == "__main__":
    main()
