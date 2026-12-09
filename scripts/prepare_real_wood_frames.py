"""Collect real frames for wood (trunk + branch) labelling.

    zed:    N frames spread evenly over a ZED SVO recording, left view, rotated
            upright (the recording is stored 90 deg rotated). Needs pyzed.
    basler: K crops of S px from each full-resolution Basler frame (EXIF
            orientation applied), at seeded random positions.

    python scripts/prepare_real_wood_frames.py zed SVO OUT_DIR [--n 40]
    python scripts/prepare_real_wood_frames.py basler IMAGES_DIR OUT_DIR [--per-frame 3] [--size 1536]
"""
import argparse
import random
from pathlib import Path

import cv2
import numpy as np


def zed(svo, out, n):
    import pyzed.sl as sl

    p = sl.InitParameters()
    p.set_from_svo_file(str(svo))
    p.depth_mode = sl.DEPTH_MODE.NONE
    p.svo_real_time_mode = False
    cam = sl.Camera()
    err = cam.open(p)
    if err != sl.ERROR_CODE.SUCCESS:
        raise SystemExit(f"cannot open {svo}: {err}")
    total = cam.get_svo_number_of_frames()
    img = sl.Mat()
    for i in np.linspace(total * 0.02, total * 0.98, n).astype(int):
        cam.set_svo_position(int(i))
        if cam.grab() == sl.ERROR_CODE.SUCCESS:
            cam.retrieve_image(img, sl.VIEW.LEFT)
            frame = cv2.rotate(img.get_data()[:, :, :3], cv2.ROTATE_90_CLOCKWISE)
            cv2.imwrite(str(out / f"zed_{i:05d}.png"), frame)
    cam.close()


def basler(images, out, per_frame, size, seed=0):
    from PIL import Image, ImageOps

    rng = random.Random(seed)
    for path in sorted(images.glob("*.jpg")):
        im = np.array(ImageOps.exif_transpose(Image.open(path)).convert("RGB"))[:, :, ::-1]
        h, w = im.shape[:2]
        for k in range(per_frame):
            y, x = rng.randint(0, h - size), rng.randint(0, w - size)
            cv2.imwrite(str(out / f"basler_{path.stem}_{k}_y{y}_x{x}.jpg"), im[y:y + size, x:x + size],
                        [cv2.IMWRITE_JPEG_QUALITY, 95])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", choices=("zed", "basler"))
    ap.add_argument("input", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--per-frame", type=int, default=3)
    ap.add_argument("--size", type=int, default=1536)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.source == "zed":
        zed(a.input, a.out, a.n)
    else:
        basler(a.input, a.out, a.per_frame, a.size)
    print(len(list(a.out.iterdir())), "frames in", a.out)


if __name__ == "__main__":
    main()
