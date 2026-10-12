"""Petal exposure against background exposure, real and synthetic, per camera.

The two real cameras sit at opposite ends of this: the overcast Basler frames
clip their background and keep the blossoms intact, the sunlit ZED frames clip
the blossoms and keep the background intact. A render matched on frame-wide
clipping alone can satisfy the global number while getting the split backwards,
which is what the Basler arm does.
"""
import json, random
from collections import defaultdict
from pathlib import Path
import numpy as np
from PIL import Image
from pycocotools import mask as maskutil

ROOT = Path("/home/workstation/oskar/synthetic_apple_flowers")
SETS = [
    ("BASLER real", "data/processed/basler_batch/annotations/real_test_interior.json",
     "data/processed/basler_batch/real_test", None),
    ("bas syn old", "data/processed/scen_basler_procedural/annotations/synthetic_train.json",
     "data/processed/scen_basler_procedural/synthetic_train", 60),
    ("bas syn old+sens", "data/processed/scen_basler_procedural/annotations/synthetic_train_sensor.json",
     "data/processed/scen_basler_procedural/synthetic_train_sensor", 60),
    ("bas syn sky", "data/processed/scen_basler_sky/annotations/synthetic_train.json",
     "data/processed/scen_basler_sky/synthetic_train", 60),
    ("bas syn sky+sens", "data/processed/scen_basler_sky/annotations/synthetic_train_sensor.json",
     "data/processed/scen_basler_sky/synthetic_train_sensor", 60),
    ("ZED real", "data/processed/zed_batch/annotations/real_test_interior.json",
     "data/processed/zed_batch/real_test", None),
    ("zed syn", "data/processed/scen_zed_procedural/annotations/synthetic_train.json",
     "data/processed/scen_zed_procedural/synthetic_train", 60),
    ("zed syn+sens", "data/processed/scen_zed_procedural/annotations/synthetic_train_sensor.json",
     "data/processed/scen_zed_procedural/synthetic_train_sensor", 60),
]

def decode(a, h, w):
    seg = a["segmentation"]
    if isinstance(seg, list):
        rle = maskutil.merge(maskutil.frPyObjects(seg, h, w))
    elif isinstance(seg["counts"], list):
        rle = maskutil.frPyObjects(seg, h, w)
    else:
        rle = seg
    return maskutil.decode(rle).astype(bool)

print(f"{'':19s}{'petal_clip':>11s}{'bg_clip':>9s}{'petal_val':>10s}{'bg_val':>8s}{'petal_sat':>10s}{'tiles':>7s}")
for label, ann, img_dir, sample in SETS:
    p = ROOT / ann
    if not p.exists():
        print(f"{label:19s} missing")
        continue
    coco = json.loads(p.read_text())
    by_image = defaultdict(list)
    for a in coco["annotations"]:
        by_image[a["image_id"]].append(a)
    images = [i for i in coco["images"] if i["id"] in by_image]
    if sample:
        random.Random(42).shuffle(images)
        images = images[:sample]
    acc = defaultdict(list)
    for rec in images:
        path = ROOT / img_dir / Path(rec["file_name"]).name
        if not path.exists():
            continue
        arr = np.array(Image.open(path).convert("RGB"))
        h, w = arr.shape[:2]
        union = np.zeros((h, w), bool)
        for a in by_image[rec["id"]]:
            union |= decode(a, h, w)
        if not union.any():
            continue
        lum = arr.astype(np.float32) @ np.array([0.2126, 0.7152, 0.0722])
        hsv = np.array(Image.fromarray(arr).convert("HSV"), np.float32)
        acc["petal_clip"].append(float((lum[union] >= 250).mean()))
        acc["bg_clip"].append(float((lum[~union] >= 250).mean()))
        acc["petal_val"].append(float(hsv[:, :, 2][union].mean()))
        acc["bg_val"].append(float(hsv[:, :, 2][~union].mean()))
        acc["petal_sat"].append(float(hsv[:, :, 1][union].mean()))
    print(f"{label:19s}{np.mean(acc['petal_clip']):11.3f}{np.mean(acc['bg_clip']):9.3f}"
          f"{np.mean(acc['petal_val']):10.1f}{np.mean(acc['bg_val']):8.1f}"
          f"{np.mean(acc['petal_sat']):10.1f}{len(acc['petal_clip']):7d}")
