"""Measure how far rendered flowers look from real ones, flower pixels only.

The material loop needs a number that says how distinguishable a render's
flowers are from the real camera's. This cuts one crop per labelled flower,
greys out everything outside its mask -- so background, sky and blur behind
the flower cannot give the game away -- embeds the crops with DINOv2, and
reports two distances between the real and each synthetic set:

* probe accuracy: 5-fold cross-validated accuracy of a logistic regression
  telling real from synthetic. 0.5 means DINO cannot tell them apart.
* Frechet distance between the two embedding distributions (FID-style).

Both sides are cut the same way: masks eroded by the same margin (the hand
polygons carry a fringe of background), crops squared and padded alike, and
the synthetic crops resampled to the real crops' size distribution, since
apparent size alone would separate them. Real crops come from the real
training/validation tiles with every frame that appears in the test split
removed, so tuning against them never sees the test set.
"""
import argparse
import json
import random
import re
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from pycocotools import mask as mask_utils
from scipy import linalg, ndimage

GREY = 128
SIZE_BINS = [24, 40, 64, 96, 144, 256, 10_000]


def frame_id(file_name):
    """'004973_1713171897-298_col6_row0_aug2.jpg' or '004973_1713171897-298.jpg'
    -> '004973_1713171897-298'."""
    return re.sub(r"(_col\d+_row\d+(_aug\d+)?)?\.\w+$", "", Path(file_name).name)


def decode(seg, h, w):
    if isinstance(seg, list):
        seg = mask_utils.merge(mask_utils.frPyObjects(seg, h, w))
    elif isinstance(seg["counts"], list):
        seg = mask_utils.frPyObjects(seg, h, w)
    return mask_utils.decode(seg).astype(bool)


def cut_crops(coco_path, image_dir, exclude_frames=(), min_side=24, erode=2, out_px=224):
    """One masked, squared crop per instance, with its bbox long side and frame."""
    coco = json.load(open(coco_path))
    images = {im["id"]: im for im in coco["images"]}
    by_image = {}
    for ann in coco["annotations"]:
        by_image.setdefault(ann["image_id"], []).append(ann)
    crops, sides, frames = [], [], []
    for image_id, anns in by_image.items():
        im = images[image_id]
        # Augmented copies carry jittered colour, not what the camera saw.
        if frame_id(im["file_name"]) in exclude_frames or re.search(r"_aug\d+\.\w+$", im["file_name"]):
            continue
        # Raw camera frames are stored landscape with an EXIF rotation; the
        # labels follow the rotated (portrait) image.
        pixels = np.asarray(ImageOps.exif_transpose(Image.open(Path(image_dir) / im["file_name"])).convert("RGB"))
        h, w = pixels.shape[:2]
        for ann in anns:
            x, y, bw, bh = ann["bbox"]
            side = max(bw, bh)
            if side < min_side:
                continue
            m = decode(ann["segmentation"], h, w)
            if erode:
                m = ndimage.binary_erosion(m, iterations=erode)
            if m.sum() < 50:
                continue
            cx, cy, half = x + bw / 2, y + bh / 2, side * 0.55
            x0, y0 = int(max(cx - half, 0)), int(max(cy - half, 0))
            x1, y1 = int(min(cx + half, w)), int(min(cy + half, h))
            crop = np.where(m[y0:y1, x0:x1, None], pixels[y0:y1, x0:x1], GREY).astype(np.uint8)
            # Pad to square so the flower keeps its aspect ratio when resized.
            ch, cw = crop.shape[:2]
            s = max(ch, cw)
            sq = np.full((s, s, 3), GREY, np.uint8)
            sq[(s - ch) // 2:(s - ch) // 2 + ch, (s - cw) // 2:(s - cw) // 2 + cw] = crop
            crops.append(Image.fromarray(sq).resize((out_px, out_px), Image.BICUBIC))
            sides.append(side)
            frames.append(frame_id(im["file_name"]))
    return crops, np.array(sides), frames


def match_sizes(sides, target_sides, n, rng):
    """Indices into `sides` whose size histogram follows `target_sides`."""
    tb = np.digitize(target_sides, SIZE_BINS)
    sb = np.digitize(sides, SIZE_BINS)
    picks = []
    for b in np.unique(tb):
        want = int(round(n * np.mean(tb == b)))
        pool = list(np.flatnonzero(sb == b))
        rng.shuffle(pool)
        picks += pool[:want]
    return picks


def embed(crops, model_name, batch=64):
    import torch
    from transformers import AutoImageProcessor, AutoModel
    processor = AutoImageProcessor.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(crops), batch):
            inputs = processor(images=crops[i:i + batch], return_tensors="pt")
            hidden = model(**inputs).last_hidden_state
            # CLS token plus mean of the patch tokens: global appearance and
            # the texture spread across the flower.
            out.append(torch.cat([hidden[:, 0], hidden[:, 1:].mean(1)], 1).numpy())
    return np.concatenate(out)


def frechet(a, b):
    mu_a, mu_b = a.mean(0), b.mean(0)
    cov_a, cov_b = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    covmean = linalg.sqrtm(cov_a @ cov_b).real
    return float(((mu_a - mu_b) ** 2).sum() + np.trace(cov_a + cov_b - 2 * covmean))


def probe_accuracy(a, b, seed=0):
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    x = np.concatenate([a, b])
    y = np.r_[np.zeros(len(a)), np.ones(len(b))]
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000))
    return float(cross_val_score(clf, x, y, cv=5).mean())


def contact_sheet(sets, out, n=12, px=112):
    rows = len(sets)
    sheet = Image.new("RGB", (n * px + 150, rows * px), (30, 30, 30))
    from PIL import ImageDraw
    draw = ImageDraw.Draw(sheet)
    for r, (name, crops) in enumerate(sets):
        draw.text((4, r * px + px // 2 - 6), name[:22], fill=(255, 255, 255))
        for i, c in enumerate(crops[:n]):
            sheet.paste(c.resize((px, px)), (150 + i * px, r * px))
    sheet.save(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--real", nargs="+", required=True, help="COCO json(s); images in the sibling split dir or images/")
    ap.add_argument("--exclude-frames-from", nargs="*", default=[], help="COCO json(s) whose frames are dropped from --real")
    ap.add_argument("--synthetic", nargs="+", required=True, metavar="NAME=COCO", help="name=path to a batch split json")
    ap.add_argument("--n", type=int, default=1500, help="crops per set")
    ap.add_argument("--model", default="facebook/dinov2-base")
    ap.add_argument("--out", required=True, help="JSON results")
    ap.add_argument("--sheet", default=None, help="PNG of sample crops per set")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    def image_dir(coco_path):
        # Batch splits keep images in a sibling dir named after the split;
        # a raw COCO export keeps them in images/ beside the json.
        p = Path(coco_path)
        split_dir = p.parent.parent / p.stem
        return split_dir if split_dir.is_dir() else p.parent / "images"

    exclude = set()
    for path in args.exclude_frames_from:
        exclude |= {frame_id(im["file_name"]) for im in json.load(open(path))["images"]}

    real, real_sides, real_frames = [], [], []
    for path in args.real:
        c, s, f = cut_crops(path, image_dir(path), exclude)
        real += c
        real_sides = np.r_[real_sides, s]
        real_frames += f
    keep = rng.sample(range(len(real)), min(args.n, len(real)))
    real, real_sides = [real[i] for i in keep], real_sides[keep]
    real_frames = [real_frames[i] for i in keep]
    frames = sorted(set(real_frames))
    print(f"real: {len(real)} crops from {len(frames)} frames ({len(exclude)} test frames excluded)")
    real_emb = embed(real, args.model)

    results, sheets = {"model": args.model, "n_real": len(real), "sets": {}}, [("real", real)]

    # Real against real: frames split in two halves, so the probe has to tell
    # flowers apart by frame (light, time, tree), never by duplicated pixels.
    # This is the floor the synthetic sets can hope to reach.
    shuffled = frames[:]
    rng.shuffle(shuffled)
    half = set(shuffled[:len(shuffled) // 2])
    side = np.array([f in half for f in real_frames])
    a, b = real_emb[side], real_emb[~side]
    n = min(len(a), len(b))
    acc, fd = probe_accuracy(a[:n], b[:n]), frechet(a, b)
    results["sets"]["real_vs_real_frames"] = {"n": int(n), "probe_accuracy": acc, "frechet": fd}
    print(f"{'real_vs_real_frames':24s} n={n:5d}  probe acc {acc:.3f}  frechet {fd:8.1f}")
    for spec in args.synthetic:
        name, path = spec.split("=", 1)
        crops, sides, _ = cut_crops(path, image_dir(path))
        picks = match_sizes(sides, real_sides, len(real), rng)
        crops = [crops[i] for i in picks]
        emb = embed(crops, args.model)
        n = min(len(emb), len(real_emb))
        acc = probe_accuracy(real_emb[:n], emb[:n])
        fd = frechet(real_emb, emb)
        results["sets"][name] = {"n": len(crops), "probe_accuracy": acc, "frechet": fd}
        sheets.append((name, crops))
        print(f"{name:24s} n={len(crops):5d}  probe acc {acc:.3f}  frechet {fd:8.1f}")

    json.dump(results, open(args.out, "w"), indent=2)
    if args.sheet:
        contact_sheet(sheets, args.sheet)
        print(f"-> {args.sheet}")


if __name__ == "__main__":
    main()
