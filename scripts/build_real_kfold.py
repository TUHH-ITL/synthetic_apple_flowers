"""Build frame-grouped cross-validation folds from the full Basler set.

The earlier real batches were cut from 4 of the 15 labelled Basler frames, and
train, val and test tiles all came from those same 4 frames. Here every split
is cut from whole frames, so no frame ever has tiles on both sides of a fold.

The folds follow capture time rather than a shuffle. Neighbouring frames show
different trees (ORB matching between them finds 4-9 RANSAC inliers, chance
level), but the light changes between capture blocks: 0035xx-0037xx is
overcast, 0049xx-0050xx and 0058xx-0059xx are sunny. Holding out a time block
scores a model on light it has not been trained on, as a new orchard visit
would. Fold 0 holds the frames of the old test set. Its labels are this
export's, which has 1179 flowers on those frames where labelled_real_images had
1166, so old real_test_interior numbers are close to, not equal to, fold 0's.

Within each fold the training frames are subsampled to measure how much real
labelling synthetic pretraining can stand in for: all training frames, 3
frames, and 1 frame drawn twice. The single-frame draw 'a' is inside the
3-frame draw, so the curve is nested.

Tiling, empty-tile removal and the offline augmentation (3 copies per training
tile) reuse the real pipeline in experiments/preprocessing/real, so a model
trained on fold data sees the same kind of tiles as the earlier real baseline.
Test splits are not augmented; test_interior drops tiles that overlap the
black padding, as scripts/filter_interior_tiles.py does.

Layout, one batch per fold, readable by register_datasets.register_batch:

    <out>/tiles/                     every tile once
    <out>/fold{k}/annotations/{split}.json
    <out>/fold{k}/{split}/           symlinks into tiles/
    <out>/folds.json                 frames per fold and split
"""
import argparse
import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from shapely.geometry import box

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/preprocessing/real"))
from s2_tile import STRIDE, TILE_SIZE, MIN_BBOX_SIZE, MIN_MASK_AREA, clip_polygon_to_tile, crop_rle_annotation, pad_image  # noqa: E402
from s5_augment import NUM_AUGS_PER_IMAGE, build_augmentation, decode_seg, encode_rle, mask_to_bbox  # noqa: E402

FOLDS = [
    ["004973_1713171897-298", "004984_1713171899-497", "004992_1713171901-096", "005037_1713171910-092"],
    ["003550_1713171612-701", "003603_1713171623-300", "003615_1713171625-703", "003627_1713171628-106",
     "003637_1713171630-102"],
    ["003663_1713171635-301", "003673_1713171637-299", "003703_1713171643-302", "003717_1713171646-106",
     "005849_1713172072-497", "005907_1713172084-089"],
]


def tile_frame(img, anns):
    """Non-empty 640px tiles of one frame, as (name suffix, tile, annotations, interior)."""
    h, w = img.shape[:2]
    pad_h = int(np.ceil((h - TILE_SIZE) / STRIDE) * STRIDE + TILE_SIZE)
    pad_w = int(np.ceil((w - TILE_SIZE) / STRIDE) * STRIDE + TILE_SIZE)
    img = pad_image(img, pad_h, pad_w)
    for y in range(0, pad_h - TILE_SIZE + 1, STRIDE):
        for x in range(0, pad_w - TILE_SIZE + 1, STRIDE):
            tile_box = box(x, y, x + TILE_SIZE, y + TILE_SIZE)
            out = []
            for ann in anns:
                seg = ann["segmentation"]
                if isinstance(seg, list):
                    segs = [s for s in (clip_polygon_to_tile(p, tile_box, x, y) for p in seg) if s]
                    if not segs:
                        continue
                    xs, ys = np.array(segs[0][0::2]), np.array(segs[0][1::2])
                    bbox = [float(xs.min()), float(ys.min()), float(xs.max() - xs.min()), float(ys.max() - ys.min())]
                    area = float(0.5 * abs(np.dot(xs, np.roll(ys, 1)) - np.dot(ys, np.roll(xs, 1))))
                else:
                    r = crop_rle_annotation(seg, x, y, TILE_SIZE, TILE_SIZE)
                    if r is None:
                        continue
                    segs, bbox, area = r
                if area < MIN_MASK_AREA or bbox[2] < MIN_BBOX_SIZE or bbox[3] < MIN_BBOX_SIZE:
                    continue
                out.append({"category_id": 1, "segmentation": segs, "area": area, "bbox": bbox, "iscrowd": 0})
            if out:
                interior = x + TILE_SIZE <= w and y + TILE_SIZE <= h
                yield f"_col{x // STRIDE}_row{y // STRIDE}", img[y:y + TILE_SIZE, x:x + TILE_SIZE], out, interior


def augment(tile_rgb, anns, seed):
    """NUM_AUGS_PER_IMAGE augmented copies, as in experiments/preprocessing/real/s5_augment.py."""
    masks = [decode_seg(a["segmentation"], TILE_SIZE, TILE_SIZE) for a in anns]
    for k in range(NUM_AUGS_PER_IMAGE):
        random.seed(seed + k)
        np.random.seed(seed + k)
        aug, _ = build_augmentation()
        res = aug(image=tile_rgb, masks=masks)
        out = []
        for m in res["masks"]:
            area = int(m.sum())
            bbox = mask_to_bbox(m) if area >= MIN_MASK_AREA else None
            if bbox is None or bbox[2] < MIN_BBOX_SIZE or bbox[3] < MIN_BBOX_SIZE:
                continue
            out.append({"category_id": 1, "segmentation": encode_rle(m), "area": float(area), "bbox": bbox,
                        "iscrowd": 0})
        yield f"_aug{k + 1}", res["image"], out


def write_split(fold_dir, split, tiles, tile_dir):
    """tiles: list of (file_name, annotations)."""
    img_dir = fold_dir / split
    img_dir.mkdir(parents=True, exist_ok=True)
    images, anns = [], []
    for i, (name, tile_anns) in enumerate(tiles):
        link = img_dir / name
        if not link.exists():
            link.symlink_to(tile_dir / name)
        images.append({"id": i, "file_name": name, "width": TILE_SIZE, "height": TILE_SIZE})
        for a in tile_anns:
            anns.append({**a, "id": len(anns), "image_id": i})
    (fold_dir / "annotations").mkdir(parents=True, exist_ok=True)
    json.dump({"images": images, "annotations": anns,
               "categories": [{"id": 1, "name": "appleflower", "supercategory": ""}]},
              open(fold_dir / "annotations" / f"{split}.json", "w"))
    return len(images), len(anns)


def extra_splits(out, seed, coco_path):
    """Second-round subsets, cut from each fold's existing train_all split.

    train_6f holds train_3f plus three more frames, so 1 < 3 < 6 frames stay
    nested; train_3f_b is a second 3-frame draw for the variance at that size.
    They use their own random stream, so the first-round draws are untouched.
    """
    summary = json.load(open(out / "folds.json"))
    raw = json.load(open(coco_path))
    names = {im["id"]: Path(im["file_name"]).stem for im in raw["images"]}
    n_flowers = defaultdict(int)
    for a in raw["annotations"]:
        n_flowers[names[a["image_id"]]] += 1
    for k in range(len(FOLDS)):
        fold_dir = out / f"fold{k}"
        coco = json.load(open(fold_dir / "annotations/train_all.json"))
        by_image = defaultdict(list)
        for a in coco["annotations"]:
            by_image[a["image_id"]].append({key: a[key] for key in ("category_id", "segmentation", "area", "bbox",
                                                                     "iscrowd")})
        by_frame = defaultdict(list)
        for im in coco["images"]:
            frame = re.sub(r"_col\d+_row\d+(_aug\d+)?$", "", Path(im["file_name"]).stem)
            by_frame[frame].append((im["file_name"], by_image[im["id"]]))
        info = summary[f"fold{k}"]
        three = info["train_3f"]["frames"]
        rest = [f for f in info["train_all"]["frames"] if f not in three]
        rng = random.Random(seed + 1000 + k)
        subsets = {"train_6f": three + rng.sample(rest, 3), "train_3f_b": rng.sample(rest, 3)}
        for split, frames in subsets.items():
            tiles = [t for f in frames for t in by_frame[f]]
            info[split] = {"frames": frames, "flowers": sum(n_flowers[f] for f in frames),
                           "tiles_instances": write_split(fold_dir, split, tiles, out / "tiles")}
            print(f"fold{k} {split}: {frames} {info[split]['tiles_instances']}")
    json.dump(summary, open(out / "folds.json", "w"), indent=2)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--coco", default="/home/workstation/oskar/2025-transformers-for-apple-flower-segmentation-bhangale"
                                      "/data/raw/real/annotations.json")
    ap.add_argument("--images", default=None, help="default: images/ beside --coco")
    ap.add_argument("--out", default=str(ROOT / "data/processed/basler_kfold"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--extra-only", action="store_true", help="only add train_6f / train_3f_b to existing folds")
    args = ap.parse_args()
    if args.extra_only:
        return extra_splits(Path(args.out), args.seed, args.coco)
    coco = json.load(open(args.coco))
    image_dir = Path(args.images) if args.images else Path(args.coco).parent / "images"
    out = Path(args.out)
    tile_dir = out / "tiles"
    tile_dir.mkdir(parents=True, exist_ok=True)

    anns_by_image = defaultdict(list)
    for a in coco["annotations"]:
        anns_by_image[a["image_id"]].append(a)

    # Per frame: plain tiles (with interior flag) and augmented tiles.
    plain, augmented, n_flowers = {}, {}, {}
    for im in coco["images"]:
        frame = Path(im["file_name"]).stem
        # cv2 applies the EXIF rotation, which the labels assume (portrait).
        img = cv2.imread(str(image_dir / im["file_name"]))
        assert img.shape[:2] == (im["height"], im["width"]), (frame, img.shape, im["height"], im["width"])
        n_flowers[frame] = len(anns_by_image[im["id"]])
        plain[frame], augmented[frame] = [], []
        for t, (suffix, tile, anns, interior) in enumerate(tile_frame(img, anns_by_image[im["id"]])):
            name = f"{frame}{suffix}.jpg"
            cv2.imwrite(str(tile_dir / name), tile)
            plain[frame].append((name, anns, interior))
            rgb = cv2.cvtColor(tile, cv2.COLOR_BGR2RGB)
            for asuf, aimg, aanns in augment(rgb, anns, args.seed + im["id"] * 100_000 + t * 10):
                aname = f"{frame}{suffix}{asuf}.jpg"
                cv2.imwrite(str(tile_dir / aname), cv2.cvtColor(aimg, cv2.COLOR_RGB2BGR))
                augmented[frame].append((aname, aanns))
        print(f"{frame}: {n_flowers[frame]:4d} flowers, {len(plain[frame]):3d} tiles", flush=True)

    all_frames = sorted(plain)
    assert sorted(f for fold in FOLDS for f in fold) == all_frames, "FOLDS must cover every frame once"
    rng = random.Random(args.seed)
    summary = {}
    for k, test_frames in enumerate(FOLDS):
        train_frames = [f for f in all_frames if f not in test_frames]
        three = rng.sample(train_frames, 3)
        one_a = three[0]
        one_b = rng.choice([f for f in train_frames if f not in three])
        subsets = {"train_all": train_frames, "train_3f": three, "train_1f_a": [one_a], "train_1f_b": [one_b]}
        fold_dir = out / f"fold{k}"
        info = {"test": test_frames}
        for split, frames in subsets.items():
            tiles = [(n, a) for f in frames for (n, a, _) in plain[f]] + [t for f in frames for t in augmented[f]]
            info[split] = {"frames": frames, "flowers": sum(n_flowers[f] for f in frames),
                           "tiles_instances": write_split(fold_dir, split, tiles, tile_dir)}
        info["real_test"] = write_split(fold_dir, "real_test",
                                        [(n, a) for f in test_frames for (n, a, _) in plain[f]], tile_dir)
        info["real_test_interior"] = write_split(fold_dir, "real_test_interior",
                                                 [(n, a) for f in test_frames for (n, a, i) in plain[f] if i],
                                                 tile_dir)
        summary[f"fold{k}"] = info
        print(json.dumps({f"fold{k}": info}, indent=1))
    json.dump(summary, open(out / "folds.json", "w"), indent=2)


if __name__ == "__main__":
    main()
