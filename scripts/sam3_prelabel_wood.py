"""Pre-label real frames for wood with SAM 3 text prompts, for correction in CVAT.

Classes (one text prompt or several per class; instances above --thr kept):
    trunk   "tree trunk", "thin trunk", "tree stem"   (the extra prompts catch
            the slender young trunks in the ZED X frames, which "tree trunk" misses)
    branch  "tree branch", "twig"
    post    "wooden post", "concrete post"   (support posts: not tree wood)
    wire    "wire"                           (trellis wire; SAM 3 is weak on it)

Per image it writes into OUT_DIR:
    labels/<stem>.png    class index map: 0 none, 1 trunk, 2 branch, 3 post, 4 wire
                         (overlaps: the higher-scoring instance wins)
    overlay/<stem>.jpg   image | colour overlay, for a quick look
and one annotations.json (COCO 1.0, polygons) for "Import dataset" in CVAT.

    python scripts/sam3_prelabel_wood.py IMAGES_DIR [IMAGES_DIR ...] --out OUT_DIR [--thr 0.4]
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

CLASSES = {  # id: (name, prompts, overlay BGR)
    1: ("trunk", ["tree trunk", "thin trunk", "tree stem"], (0, 160, 255)),
    2: ("branch", ["tree branch", "twig"], (0, 220, 0)),
    3: ("post", ["wooden post", "concrete post"], (255, 0, 255)),
    4: ("wire", ["wire"], (255, 255, 0)),
}


def polygons(mask):
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return [c.reshape(-1).astype(float).tolist() for c in cs if len(c) >= 3 and cv2.contourArea(c) >= 20]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", default="facebook/sam3")
    ap.add_argument("--thr", type=float, default=0.4)
    ap.add_argument("--limit", type=int, default=0, help="first N images only (testing)")
    a = ap.parse_args()

    from transformers import Sam3Model, Sam3Processor

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    proc = Sam3Processor.from_pretrained(a.model)
    model = Sam3Model.from_pretrained(a.model, torch_dtype=torch.bfloat16 if dev == "cuda" else torch.float32).to(dev).eval()
    files = sorted(p for d in a.images for p in d.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg"))
    if a.limit:
        files = files[:a.limit]
    for sub in ("labels", "overlay"):
        (a.out / sub).mkdir(parents=True, exist_ok=True)

    coco = {"images": [], "annotations": [],
            "categories": [{"id": k, "name": v[0], "supercategory": ""} for k, v in CLASSES.items()]}
    for img_id, path in enumerate(files, 1):
        image = Image.open(path).convert("RGB")
        w, h = image.size
        coco["images"].append({"id": img_id, "file_name": path.name, "width": w, "height": h})
        per_class = {k: [] for k in CLASSES}
        for cid, (_, prompts, _) in CLASSES.items():
            for prompt in prompts:
                inputs = proc(images=image, text=prompt, return_tensors="pt").to(dev)
                if dev == "cuda":
                    inputs["pixel_values"] = inputs["pixel_values"].to(torch.bfloat16)
                with torch.no_grad():
                    out = model(**inputs)
                res = proc.post_process_instance_segmentation(
                    out, threshold=a.thr, mask_threshold=0.5, target_sizes=inputs.get("original_sizes").tolist())[0]
                for m, s in zip(res["masks"], res["scores"]):
                    per_class[cid].append((m.cpu().numpy().astype(bool), float(s)))
        # Several prompts per class find the same object: drop an instance that
        # mostly repeats a higher-scoring one of its class.
        for cid, inst in per_class.items():
            kept = []
            for m, s in sorted(inst, key=lambda t: -t[1]):
                if all((m & k).sum() < 0.7 * min(m.sum(), k.sum()) for k, _ in kept):
                    kept.append((m, s))
            per_class[cid] = kept
        label = np.zeros((h, w), np.uint8)
        # Ascending score: where classes overlap, the higher-scoring instance paints last.
        for cid, m, s in sorted(((c, m, s) for c, v in per_class.items() for m, s in v), key=lambda t: t[2]):
            label[m] = cid
            for poly in polygons(m):
                x, y = poly[0::2], poly[1::2]
                coco["annotations"].append({
                    "id": len(coco["annotations"]) + 1, "image_id": img_id, "category_id": cid,
                    "segmentation": [poly], "area": float(m.sum()), "iscrowd": 0,
                    "bbox": [min(x), min(y), max(x) - min(x), max(y) - min(y)],
                    "attributes": {"sam3_score": round(s, 3)}})
        cv2.imwrite(str(a.out / "labels" / f"{path.stem}.png"), label)
        bgr = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
        ov = bgr.copy()
        for cid, (_, _, col) in CLASSES.items():
            ov[label == cid] = col
        both = np.concatenate([bgr, cv2.addWeighted(bgr, 0.4, ov, 0.6, 0)], 1)
        scale = min(1.0, 1600 / both.shape[1])
        cv2.imwrite(str(a.out / "overlay" / f"{path.stem}.jpg"),
                    cv2.resize(both, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 85])
        n = {CLASSES[k][0]: len(v) for k, v in per_class.items()}
        print(f"{path.name}: {n}", flush=True)
    json.dump(coco, open(a.out / "annotations.json", "w"))
    print(f"{len(files)} images, {len(coco['annotations'])} polygons -> {a.out}")


if __name__ == "__main__":
    main()
