"""SAM 3 for CVAT: point-click (interactor) and text-prompt (detector) serving.

Docker here has no GPU support, so the model runs as a host process on the GPU
and CVAT's nuclio functions (cvat_sam3/) forward requests to it over a Unix
socket in a shared directory; no network ports, so the host firewall is no issue.

    POST /click   {"image": b64, "pos_points": [[x, y], ...], "neg_points": [...]}
                  -> {"rle": [...]}  CVAT interactor mask (full-image RLE + box)
    POST /detect  {"image": b64, "threshold": 0.4}
                  -> [{"label", "confidence", "type": "mask", "points", "mask"}, ...]

Image embeddings of the last few frames are cached, so only the first click on
a frame runs the image encoder.

    CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/sam3_click_server.py --sock ~/cvat_sam3/sock/sam3.sock
"""
import argparse
import base64
import hashlib
import io
import json
import os
import socketserver
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler

import cv2
import numpy as np
import torch
from PIL import Image

# Text prompts per CVAT label for /detect (same as sam3_prelabel_wood.py).
PROMPTS = {"trunk": ["tree trunk", "thin trunk", "tree stem"], "branch": ["tree branch", "twig"],
           "post": ["wooden post", "concrete post"], "wire": ["wire"]}


def rle(mask):
    """CVAT interactor mask: run lengths over the whole image starting with 0s, then the box."""
    h, w = mask.shape
    px = mask.reshape(-1).astype(np.uint8)
    changes = np.flatnonzero(px[1:] != px[:-1]) + 1
    runs = np.diff(np.concatenate(([0], changes, [px.size]))).tolist()
    if px[0]:
        runs.insert(0, 0)
    return runs + [0, 0, w - 1, h - 1]


class Model:
    def __init__(self, dev):
        from transformers import Sam3Model, Sam3Processor, Sam3TrackerModel, Sam3TrackerProcessor

        self.dev = dev
        self.tproc = Sam3TrackerProcessor.from_pretrained("facebook/sam3")
        self.tracker = Sam3TrackerModel.from_pretrained("facebook/sam3", torch_dtype=torch.bfloat16).to(dev).eval()
        self.dproc = Sam3Processor.from_pretrained("facebook/sam3")
        self.det = Sam3Model.from_pretrained("facebook/sam3", torch_dtype=torch.bfloat16).to(dev).eval()
        self.cache = OrderedDict()

    def image(self, b64):
        key = hashlib.md5(b64.encode()).hexdigest()
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]
        img = Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")
        inp = self.tproc(images=img, return_tensors="pt").to(self.dev)
        with torch.no_grad():
            emb = self.tracker.get_image_embeddings(inp["pixel_values"].to(torch.bfloat16))
        self.cache[key] = (img, emb)
        while len(self.cache) > 4:
            self.cache.popitem(last=False)
        return img, emb

    @torch.no_grad()
    def click(self, b64, pos, neg):
        img, emb = self.image(b64)
        pts = [list(map(float, p)) for p in pos] + [list(map(float, p)) for p in neg]
        lab = [1] * len(pos) + [0] * len(neg)
        inp = self.tproc(images=img, input_points=[[pts]], input_labels=[[lab]], return_tensors="pt").to(self.dev)
        out = self.tracker(input_points=inp["input_points"], input_labels=inp["input_labels"],
                           image_embeddings=emb, multimask_output=False)
        m = self.tproc.post_process_masks(out.pred_masks.float().cpu(), inp["original_sizes"].cpu())[0]
        return rle(m[0, 0].numpy() > 0)

    @torch.no_grad()
    def detect(self, b64, thr):
        img = Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")
        found = []
        for label, prompts in PROMPTS.items():
            for p in prompts:
                inp = self.dproc(images=img, text=p, return_tensors="pt").to(self.dev)
                inp["pixel_values"] = inp["pixel_values"].to(torch.bfloat16)
                r = self.dproc.post_process_instance_segmentation(
                    self.det(**inp), threshold=thr, mask_threshold=0.5,
                    target_sizes=inp["original_sizes"].tolist())[0]
                found += [(label, m.cpu().numpy().astype(bool), float(s)) for m, s in zip(r["masks"], r["scores"])]
        # Drop an instance that mostly repeats a higher-scoring one of the same label.
        kept = []
        for label, m, s in sorted(found, key=lambda t: -t[2]):
            if all(l != label or (m & k).sum() < 0.7 * min(m.sum(), k.sum()) for l, k, _ in kept):
                kept.append((label, m, s))
        shapes = []
        for label, m, s in kept:
            ys, xs = np.nonzero(m)
            if xs.size < 20:
                continue
            x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
            cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            c = max(cs, key=cv2.contourArea).reshape(-1)
            shapes.append({"label": label, "confidence": f"{s:.3f}", "type": "mask",
                           "points": c.astype(float).tolist(),
                           "mask": m[y0:y1 + 1, x0:x1 + 1].astype(np.uint8).reshape(-1).tolist() + [x0, y0, x1, y1]})
        return shapes


class Handler(BaseHTTPRequestHandler):
    def address_string(self):
        return "unix"

    def do_POST(self):
        try:
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if self.path == "/click":
                out = {"rle": MODEL.click(body["image"], body.get("pos_points", []), body.get("neg_points", []))}
            elif self.path == "/detect":
                out = MODEL.detect(body["image"], float(body.get("threshold", 0.4)))
            else:
                self.send_error(404)
                return
            data, code = json.dumps(out).encode(), 200
        except Exception as e:  # report to CVAT instead of dropping the connection
            data, code = json.dumps({"error": repr(e)}).encode(), 500
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def main():
    global MODEL
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sock", default=os.path.expanduser("~/cvat_sam3/sock/sam3.sock"))
    a = ap.parse_args()
    MODEL = Model("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(os.path.dirname(a.sock), exist_ok=True)
    if os.path.exists(a.sock):
        os.unlink(a.sock)
    srv = socketserver.UnixStreamServer(a.sock, Handler)
    os.chmod(a.sock, 0o600)  # nuclio containers connect as root; nobody else needs it
    print("listening on", a.sock, flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
