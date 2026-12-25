"""Fruitlet training set with blossom-stage negatives: FEM train/val (symlinks) plus 640x480 native-scale
tiles of ZED X blossom frames (April 2026, no fruitlets) with empty label files, added to train only.

The 5 ZED obstacle test frames (data/real_wood/labelled/zedx_obstacle_test) are left out: they are the
blossom false-positive check (scripts/count_blossom_fp.py).

    python scripts/build_fruitlet_negatives.py [--per-frame 4] [--out data/processed/yolo/fruitlet_fem_neg]
"""
import argparse
import random
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, default=ROOT / "data/processed/yolo/fruitlet_fem")
    ap.add_argument("--zed", type=Path, default=ROOT / "data/real_wood/zedx_2026")
    ap.add_argument("--test", type=Path, default=ROOT / "data/real_wood/labelled/zedx_obstacle_test/images")
    ap.add_argument("--out", type=Path, default=ROOT / "data/processed/yolo/fruitlet_fem_neg")
    ap.add_argument("--per-frame", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    test = {p.name for p in a.test.iterdir()}
    for split in ("train", "val"):
        for kind in ("images", "labels"):
            d = a.out / kind / split
            d.mkdir(parents=True, exist_ok=True)
            for f in (a.src / kind / split).iterdir():
                t = d / f.name
                if not t.exists():
                    t.symlink_to(f.resolve())
    rng = random.Random(a.seed)
    frames = sorted(p for p in a.zed.glob("*.png") if p.name not in test)
    grid = [(x, y) for y in (0, 360, 720) for x in (0, 640, 1280)]
    n = 0
    for f in frames:
        im = cv2.imread(str(f))
        h, w = im.shape[:2]
        assert (h, w) == (1200, 1920), (f, im.shape)
        for x, y in rng.sample(grid, a.per_frame):
            name = f"zedneg_{f.stem}_x{x}_y{y}"
            cv2.imwrite(str(a.out / "images/train" / f"{name}.jpg"), im[y:y + 480, x:x + 640], [cv2.IMWRITE_JPEG_QUALITY, 95])
            (a.out / "labels/train" / f"{name}.txt").write_text("")
            n += 1
    print(f"{len(frames)} ZED frames ({len(test)} test frames excluded), {n} negative tiles -> {a.out}")


if __name__ == "__main__":
    main()
