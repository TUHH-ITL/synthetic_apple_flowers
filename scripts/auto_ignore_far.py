"""Mark the background rows of real wood frames as `ignore`, so only the first
row needs labelling.

The labeller draws wood only in the first row. Unlabelled pixels further back
can still be wood, so they must not count as "not wood"; this finds them from
monocular depth instead of a hand-drawn polygon. The recordings carry no depth,
and Depth Anything V2's metric scale is off at this range (the nearest tree
comes out at ~6 m), so the cut-off is relative: a pixel is far when its depth
exceeds K x the 5th percentile of the frame's depth (the nearest objects).
Sky stays "not wood" (SAM 3 "sky" mask), since sky predicted as wood was a real
failure in sim.

Per image it writes into OUT_DIR:
    depth/<stem>.npy      float16 depth (model units), to re-cut K on CPU
    sky/<stem>.png        255 = sky
    ignore/<stem>.png     255 = far and not sky
    preview/<stem>.jpg    image | depth | ignore greyed out

    python scripts/auto_ignore_far.py IMAGES_DIR [IMAGES_DIR ...] --out OUT_DIR [--k 1.6]
    python scripts/auto_ignore_far.py --recut OUT_DIR --k 3.0      (CPU, from saved depth/sky)
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

DEPTH_MODEL = "depth-anything/Depth-Anything-V2-Metric-Outdoor-Base-hf"


def far_mask(depth, sky, k):
    return (depth > k * np.percentile(depth, 5)) & ~sky


def preview(bgr, depth, ignore):
    n = np.log(np.maximum(depth, 1e-3))
    n = (n - n.min()) / max(n.max() - n.min(), 1e-6)
    vis = cv2.applyColorMap((255 - 255 * n).astype(np.uint8), cv2.COLORMAP_TURBO)
    ov = bgr.copy()
    ov[ignore] = (128, 128, 128)
    both = np.concatenate([bgr, vis, cv2.addWeighted(bgr, 0.3, ov, 0.7, 0)], 1)
    s = min(1.0, 2400 / both.shape[1])
    return cv2.resize(both, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)


def write(out, stem, bgr, depth, sky, k):
    ignore = far_mask(depth, sky, k)
    cv2.imwrite(str(out / "ignore" / f"{stem}.png"), ignore.astype(np.uint8) * 255)
    cv2.imwrite(str(out / "preview" / f"{stem}.jpg"), preview(bgr, depth, ignore), [cv2.IMWRITE_JPEG_QUALITY, 85])
    return ignore.mean()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images", nargs="*", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--recut", type=Path, help="re-threshold saved depth in this OUT_DIR")
    ap.add_argument("--k", type=float, default=1.6)
    ap.add_argument("--sky-thr", type=float, default=0.4)
    a = ap.parse_args()

    if a.recut:
        out = a.recut
        src = {p.stem: p for d in (out / "sources").read_text().split("\n") if d for p in Path(d).iterdir()}
        for dp in sorted((out / "depth").glob("*.npy")):
            bgr = cv2.imread(str(src[dp.stem]))
            sky = cv2.imread(str(out / "sky" / f"{dp.stem}.png"), 0) > 127
            f = write(out, dp.stem, bgr, np.load(dp).astype(np.float32), sky, a.k)
            print(f"{dp.stem}: ignore {f:.1%}")
        return

    from transformers import Sam3Model, Sam3Processor, pipeline

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    depth_pipe = pipeline("depth-estimation", model=DEPTH_MODEL, device=0 if dev == "cuda" else -1)
    proc = Sam3Processor.from_pretrained("facebook/sam3")
    sam = Sam3Model.from_pretrained("facebook/sam3").to(dev).eval()
    out = a.out
    for sub in ("depth", "sky", "ignore", "preview"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    (out / "sources").write_text("\n".join(str(d.resolve()) for d in a.images))
    files = sorted(p for d in a.images for p in d.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg"))
    for path in files:
        image = Image.open(path).convert("RGB")
        w, h = image.size
        depth = np.array(depth_pipe(image)["predicted_depth"].squeeze().float().cpu(), np.float32)
        depth = cv2.resize(depth, (w, h), interpolation=cv2.INTER_LINEAR)
        inputs = proc(images=image, text="sky", return_tensors="pt").to(dev)
        with torch.no_grad():
            o = sam(**inputs)
        r = proc.post_process_instance_segmentation(o, threshold=a.sky_thr, mask_threshold=0.5,
                                                    target_sizes=inputs["original_sizes"].tolist())[0]
        sky = np.zeros((h, w), bool)
        for m in r["masks"]:
            sky |= m.cpu().numpy().astype(bool)
        np.save(out / "depth" / f"{path.stem}.npy", depth.astype(np.float16))
        cv2.imwrite(str(out / "sky" / f"{path.stem}.png"), sky.astype(np.uint8) * 255)
        f = write(out, path.stem, cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR), depth, sky, a.k)
        print(f"{path.name}: sky {sky.mean():.1%}, ignore {f:.1%}", flush=True)


if __name__ == "__main__":
    main()
