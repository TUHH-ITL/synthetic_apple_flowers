"""One table per sky, on the four measures that have to match at once.

Tiles are sampled at random within each pose rather than taken in order: the
tiles of a pose are written top row first, so taking the first few favours the
sky-heavy ones and inflates every clipping figure.

Measures, against the real Basler interior reference:
  veg        green-dominant background pixels    real 0.072
  petal_clip fraction of mask pixels at L>=250   real 0.006
  bg_clip    the same outside every mask         real 0.100
  petal_val  mean V inside the masks             real 165.6
"""
import json, random, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from PIL import Image
from pycocotools import mask as maskutil

ROOT = Path("/home/workstation/oskar/synthetic_apple_flowers")
name = sys.argv[1] if len(sys.argv) > 1 else "ds_basler_procedural"
DS, LOG = ROOT / "results" / name, ROOT / "results" / (name + ".log")
PER_POSE = int(sys.argv[2]) if len(sys.argv) > 2 else 6

import re
skies = re.findall(r"HDRI: (\S+\.exr)", LOG.read_text(errors="ignore"))
coco = json.loads((DS / "coco_annotations.json").read_text())
meta = json.loads((DS / "tile_metadata.json").read_text())
meta = meta if isinstance(meta, list) else meta.get("tiles", [])
by_image = defaultdict(list)
for a in coco["annotations"]:
    by_image[a["image_id"]].append(a)

by_pose = defaultdict(list)
for rec, m in zip(coco["images"], meta):
    by_pose[m["pose_idx"]].append(rec)

def decode(a, h, w):
    seg = a["segmentation"]
    if isinstance(seg, list):
        rle = maskutil.merge(maskutil.frPyObjects(seg, h, w))
    elif isinstance(seg["counts"], list):
        rle = maskutil.frPyObjects(seg, h, w)
    else:
        rle = seg
    return maskutil.decode(rle).astype(bool)

per_sky = defaultdict(lambda: defaultdict(list))
rng = random.Random(42)
for pose, recs in by_pose.items():
    if pose >= len(skies):
        continue
    picks = rng.sample(recs, min(PER_POSE, len(recs)))
    for rec in picks:
        path = DS / "images" / Path(rec["file_name"]).name
        if not path.exists():
            hits = list((DS / "images").rglob(Path(rec["file_name"]).name))
            if not hits:
                continue
            path = hits[0]
        arr = np.array(Image.open(path).convert("RGB"))
        h, w = arr.shape[:2]
        union = np.zeros((h, w), bool)
        for a in by_image[rec["id"]]:
            union |= decode(a, h, w)
        if not union.any():
            continue
        r, g, b = (arr[:, :, i].astype(np.int16) for i in range(3))
        veg = (g > r + 8) & (g > b + 8) & ~union
        lum = arr.astype(np.float32) @ np.array([0.2126, 0.7152, 0.0722])
        hsv = np.array(Image.fromarray(arr).convert("HSV"), np.float32)
        d = per_sky[skies[pose]]
        d["veg"].append(float(veg.mean()))
        d["petal_clip"].append(float((lum[union] >= 250).mean()))
        d["bg_clip"].append(float((lum[~union] >= 250).mean()))
        d["petal_val"].append(float(hsv[:, :, 2][union].mean()))
        d["lum50"].append(float(np.percentile(lum, 50)))

keys = ["veg", "petal_clip", "bg_clip", "petal_val", "lum50"]
print(f"{'sky':34s}" + "".join(f"{k:>11s}" for k in keys) + f"{'tiles':>7s}")
real = {"veg": 0.072, "petal_clip": 0.006, "bg_clip": 0.100, "petal_val": 165.6, "lum50": 129.9}
for sky, d in sorted(per_sky.items(), key=lambda kv: np.mean(kv[1]["veg"])):
    print(f"{sky:34s}" + "".join(f"{np.mean(d[k]):11.3f}" for k in keys) + f"{len(d['veg']):7d}")
print(f"{'BASLER real (interior)':34s}" + "".join(f"{real[k]:11.3f}" for k in keys))
