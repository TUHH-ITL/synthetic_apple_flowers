"""Give rendered tiles the real Basler camera's optics: defocus, lens softness,
sensor noise and the JPEG step the real tiles went through.

The renders are pinhole-sharp: every twig and petal edge is in perfect focus,
there is no lens blur and no noise, and the tiles are lossless PNGs. Measured
on flower mask boundaries, real Basler tiles have a 10-90 % edge rise of
4.9 px against 4.0 px rendered, and about 40 % less fine-detail energy
(scripts/analysis/camera_sharpness.py). One Gaussian cannot close both gaps --
enough blur to match the detail leaves the edges too sharp -- because the real
softness varies with depth: flowers in front of or behind the focal plane are
out of focus. So the model is a thin lens, driven by the per-pixel distance the
renderer writes beside each tile:

1. Defocus. Circle of confusion, in px on the full frame,
       c = px_per_mm * f^2 / (N (F - f)) * |D - F| / D
   for focal length f, f-number N, focus distance F and pixel distance D. F is
   per camera pose: the median distance of that pose's flower pixels, so the
   camera focuses on the canopy as the real one does. The image is blurred with
   anti-aliased disks at a ladder of radii, in linear light, and each pixel takes
   its own radius from the ladder.
2. Lens softness: a Gaussian PSF of --psf-sigma px over everything.
   Lateral chromatic aberration: red and blue are magnified about the frame
   centre relative to green (--ca-red, --ca-blue, px of shift per px of radius;
   measured on the real frames by phase correlation: about 0.4 px red and
   1 px blue at 2500 px from the centre).
3. Sensor noise: Gaussian, signal dependent (shot) plus a floor (read), in
   linear light, per channel.
4. JPEG at quality 95, as the real tiles were cut from lossless frames and saved
   at 95. Written back as PNG under the same name, so annotations are unchanged.

Masks are not touched: they stay the rendered geometry, as hand labels follow
the object rather than its blur.

    python scripts/apply_camera_model.py --dataset results/tree_ab/ds_sapling \
        --out results/tree_ab/ds_sapling_cam --fstop 10 --psf-sigma 0.3 --noise 0.004
"""
import argparse
import io
import json
import math
import shutil
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from pycocotools import mask as mask_util

# Blender camera of the basler scenario: BlenderProc's default 50 mm lens on a
# 36 mm sensor fitted to the frame's long axis (5328 px).
FOCAL_MM = 50.0
SENSOR_MM = 36.0
LONG_AXIS_PX = 5328
SKY_MM = 10000.0  # the renderer's distance for background (HDRI) pixels
MAX_COC_PX = 24.0
LADDER_STEP_PX = 0.5


def srgb_to_linear(x):
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * x ** (1 / 2.4) - 0.055)


def disk_kernel(diameter):
    """Normalised disk of the given diameter (px), anti-aliased at its rim."""
    r = diameter / 2
    n = int(math.ceil(r)) + 1
    y, x = np.mgrid[-n:n + 1, -n:n + 1]
    k = np.clip(r + 0.5 - np.hypot(x, y), 0, 1).astype(np.float32)
    return k / k.sum()


def coc_px(depth, focus, fstop):
    px_per_mm = LONG_AXIS_PX / SENSOR_MM
    scale = px_per_mm * FOCAL_MM ** 2 / (fstop * (focus - FOCAL_MM))
    return np.clip(scale * np.abs(depth - focus) / depth, 0, MAX_COC_PX)


def defocus(lin, coc):
    """Per-pixel disk blur: blur at each rung of a ladder of diameters and
    interpolate between the two rungs around each pixel's own diameter."""
    # soften the CoC map so a sharp object's edge does not cut a hard line
    # through the blur of the background behind it
    coc = cv2.GaussianBlur(coc.astype(np.float32), (0, 0), 2.0)
    top = float(coc.max())
    rungs = np.arange(0, top + LADDER_STEP_PX, LADDER_STEP_PX)
    out = np.zeros_like(lin)
    weight = np.zeros(coc.shape, np.float32)
    for d in rungs:
        w = np.clip(1 - np.abs(coc - d) / LADDER_STEP_PX, 0, 1)
        if not w.any():
            continue
        img = lin if d < 1.0 else cv2.filter2D(lin, -1, disk_kernel(d), borderType=cv2.BORDER_REFLECT)
        out += img * w[..., None]
        weight += w
    return out / np.maximum(weight, 1e-6)[..., None]


def chromatic_aberration(lin, origin, frame, k_red, k_blue):
    """Shift red and blue radially, by k * (distance from the frame centre)."""
    h, w = lin.shape[:2]
    cx, cy = frame[0] / 2 - origin[0], frame[1] / 2 - origin[1]  # frame centre in tile px
    ys, xs = np.mgrid[:h, :w].astype(np.float32)
    out = lin.copy()
    for c, k in ((0, k_red), (2, k_blue)):
        if k:
            # sample from closer to the centre: the channel appears magnified
            mx = (xs - cx) / (1 + k) + cx
            my = (ys - cy) / (1 + k) + cy
            out[..., c] = cv2.remap(lin[..., c], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    return out


def process(rgb8, depth, focus, args, rng, origin=(0, 0), frame=(LONG_AXIS_PX, 4608)):
    lin = srgb_to_linear(rgb8.astype(np.float32) / 255)
    if args.fstop > 0:
        lin = defocus(lin, coc_px(np.minimum(depth, SKY_MM), focus, args.fstop))
    if args.psf_sigma > 0:
        lin = cv2.GaussianBlur(lin, (0, 0), args.psf_sigma)
    if args.ca_red or args.ca_blue:
        lin = chromatic_aberration(lin, origin, frame, args.ca_red, args.ca_blue)
    if args.noise > 0:
        sd = np.sqrt(args.noise ** 2 + args.shot * np.clip(lin, 0, 1))
        lin = lin + rng.standard_normal(lin.shape).astype(np.float32) * sd
    out = (linear_to_srgb(lin) * 255 + 0.5).astype(np.uint8)
    if args.jpeg > 0:
        buf = io.BytesIO()
        Image.fromarray(out).save(buf, "JPEG", quality=args.jpeg)
        out = np.asarray(Image.open(io.BytesIO(buf.getvalue())).convert("RGB"))
    return out


def _edges(a):
    a = cv2.GaussianBlur(a.astype(np.float32), (0, 0), 1.5)
    g = np.hypot(*np.gradient(a))
    return (g - g.mean()) / (g.std() + 1e-6)


def align_depth(dataset, coco, tiles, min_corr=0.4):
    """Distance map file for each COCO image.

    The generator saves a distance map for every rendered tile but drops some
    tiles from the COCO file afterwards, so file N is not image N. Within a
    pose, though, file = pose offset + the tile's render index (tile_idx).
    The offset is found per pose from the tiles whose image edges clearly line
    up with a distance map's, and must agree across them; it then places every
    tile of the pose, including empty sky tiles too featureless to match."""
    files = sorted((dataset / "distance").glob("*.npy"))
    if len(files) == len(coco["images"]):
        return {im["id"]: files[k] for k, im in enumerate(coco["images"])}
    edges = {}
    for k, f in enumerate(files):
        d = np.load(f)
        edges.setdefault(d.shape, []).append((k, _edges(np.minimum(d, 5000.0)).ravel().astype(np.float16)))
    votes = defaultdict(list)
    for im, tile in zip(coco["images"], tiles):
        gray = np.asarray(Image.open(dataset / im["file_name"]).convert("L"), dtype=np.float32)
        eg = _edges(gray).ravel()
        best = max(((float(np.dot(e.astype(np.float32), eg)) / eg.size, k) for k, e in edges.get(gray.shape, [])),
                   default=(0.0, None))
        if best[0] >= min_corr:
            votes[tile["pose_idx"]].append(best[1] - tile["tile_idx"])
    offset = {}
    for pose, v in votes.items():
        vals, counts = np.unique(v, return_counts=True)
        if counts.max() < 0.8 * len(v):
            raise SystemExit(f"pose {pose}: distance maps do not line up consistently ({dict(zip(vals, counts))})")
        offset[pose] = int(vals[counts.argmax()])
    match = {}
    for im, tile in zip(coco["images"], tiles):
        if tile["pose_idx"] not in offset:
            raise SystemExit(f"pose {tile['pose_idx']}: no tile lines up with a distance map")
        match[im["id"]] = files[offset[tile["pose_idx"]] + tile["tile_idx"]]
    return match


def pose_focus(coco, tiles, depth_of):
    """Focus distance per pose: median distance of its flower pixels."""
    by_image = defaultdict(list)
    for a in coco["annotations"]:
        by_image[a["image_id"]].append(a)
    samples = defaultdict(list)
    for image, tile in zip(coco["images"], tiles):
        anns = by_image.get(image["id"])
        if not anns:
            continue
        depth = np.load(depth_of[image["id"]])
        for a in anns:
            seg = a["segmentation"]
            if isinstance(seg, dict) and isinstance(seg["counts"], list):
                seg = mask_util.frPyObjects(seg, image["height"], image["width"])
            m = mask_util.decode(seg).astype(bool)
            v = depth[m]
            samples[tile["pose_idx"]].append(v[v < SKY_MM][::7])
    return {p: float(np.median(np.concatenate(v))) for p, v in samples.items() if v}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dataset", type=Path, required=True, help="rendered dataset (images/, distance/, coco_annotations.json)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--fstop", type=float, default=10.0, help="f-number; 0 disables defocus")
    ap.add_argument("--psf-sigma", type=float, default=0.3, help="lens softness, Gaussian sigma in px")
    ap.add_argument("--ca-red", type=float, default=1.6e-4, help="red magnification relative to green")
    ap.add_argument("--ca-blue", type=float, default=4.0e-4, help="blue magnification relative to green")
    ap.add_argument("--noise", type=float, default=0.004, help="read-noise floor, linear units")
    ap.add_argument("--shot", type=float, default=0.0004, help="shot-noise variance per unit of linear signal")
    ap.add_argument("--jpeg", type=int, default=95, help="JPEG quality; 0 disables")
    ap.add_argument("--limit", type=int, default=0, help="process only the first N tiles (calibration)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    coco = json.loads((args.dataset / "coco_annotations.json").read_text())
    meta = json.loads((args.dataset / "tile_metadata.json").read_text())
    tiles = meta["tiles"]
    if len(tiles) != len(coco["images"]):
        raise SystemExit("tile_metadata and COCO images are out of step")
    depth_of = align_depth(args.dataset, coco, tiles)
    focus = pose_focus(coco, tiles, depth_of)
    fallback = float(np.median(list(focus.values())))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "images").mkdir(exist_ok=True)
    for name in ("coco_annotations.json", "tile_metadata.json", "petal_groups.json"):
        if (args.dataset / name).exists():
            shutil.copy2(args.dataset / name, args.out / name)
    rng = np.random.default_rng(args.seed)
    images = coco["images"][:args.limit] if args.limit else coco["images"]
    for k, (image, tile) in enumerate(zip(images, tiles)):
        rgb = np.asarray(Image.open(args.dataset / image["file_name"]).convert("RGB"))
        depth = np.load(depth_of[image["id"]])
        out = process(rgb, depth, focus.get(tile["pose_idx"], fallback), args, rng,
                      origin=(tile["x_start"], tile["y_start"]), frame=tuple(meta["full_resolution"]))
        Image.fromarray(out).save(args.out / image["file_name"])
        if k % 200 == 0:
            print(f"  {k}/{len(images)}", flush=True)
    (args.out / "camera_model.json").write_text(json.dumps({
        "fstop": args.fstop, "psf_sigma": args.psf_sigma, "ca_red": args.ca_red, "ca_blue": args.ca_blue, "noise": args.noise, "shot": args.shot,
        "jpeg": args.jpeg, "focal_mm": FOCAL_MM, "sensor_mm": SENSOR_MM,
        "focus_mm_per_pose": {str(p): round(f) for p, f in sorted(focus.items())},
    }, indent=1))
    print(f"{len(images)} tiles -> {args.out}")


if __name__ == "__main__":
    main()
