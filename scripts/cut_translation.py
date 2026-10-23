"""Synthetic-to-real image translation with CUT, per k-fold fold.

Instead of making the renderer's materials realistic, learn the look of the
camera from data: CUT (Park et al. 2020, external/CUT) is trained per fold to
map v3 procedural synthetic tiles (domain A) to that fold's real training
tiles (domain B, the interior non-augmented tiles of its training frames, so
no test frame is seen). CUT is one-sided and keeps image structure through a
patch-wise contrastive loss, which is what lets the synthetic masks stay valid
on the translated tiles. The translated training tiles then replace the
rendered ones in a copy of the v3 batch; validation and test splits keep the
renders.

    python scripts/cut_translation.py prepare K   # CUT dataroot for fold K
    python scripts/cut_translation.py batch K     # batch with translated tiles
"""
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SYN = ROOT / "data/processed/fair_basler_procedural"
KFOLD = ROOT / "data/processed/basler_kfold"
WORK = ROOT / "results/cut"


def link_all(names, src_dir, dst_dir):
    dst_dir.mkdir(parents=True, exist_ok=True)
    for name in names:
        link = dst_dir / Path(name).name
        if not link.exists():
            link.symlink_to((src_dir / name).resolve())


def prepare(k):
    root = WORK / f"data_fold{k}"
    images = json.load(open(SYN / "annotations/synthetic_train.json"))["images"]
    syn = [im["file_name"] for im in images]
    # Frame-edge tiles can be as narrow as 208 px; CUT trains on 256 px crops,
    # so only tiles that hold one take part in training. All are translated.
    syn_train = [im["file_name"] for im in images if min(im["width"], im["height"]) >= 256]
    real = [im["file_name"] for im in json.load(open(KFOLD / f"fold{k}/annotations/train_plain_interior.json"))["images"]]
    for d in ("trainA", "trainB", "testA", "testB"):
        shutil.rmtree(root / d, ignore_errors=True)
    link_all(syn_train, SYN / "synthetic_train", root / "trainA")
    link_all(real, KFOLD / "tiles", root / "trainB")
    # CUT's test phase reads testA (and wants a testB to exist).
    link_all(syn, SYN / "synthetic_train", root / "testA")
    link_all(real[:1], KFOLD / "tiles", root / "testB")
    print(f"fold{k}: {len(syn_train)}/{len(syn)} synthetic for training, {len(real)} real tiles -> {root}")


def batch(k):
    fake = WORK / f"out/cut_fold{k}/test_latest/images/fake_B"
    out = ROOT / f"data/processed/cut{k}_procedural"
    coco = json.load(open(SYN / "annotations/synthetic_train.json"))
    missing = [im["file_name"] for im in coco["images"]
               if not (fake / (Path(im["file_name"]).stem + ".png")).exists()]
    if missing:
        sys.exit(f"{len(missing)} translated tiles missing in {fake}, e.g. {missing[:3]}")
    (out / "annotations").mkdir(parents=True, exist_ok=True)
    for split in ("synthetic_val", "synthetic_test"):
        shutil.copy(SYN / f"annotations/{split}.json", out / f"annotations/{split}.json")
        if not (out / split).exists():
            (out / split).symlink_to((SYN / split).resolve())
    train_dir = out / "synthetic_train"
    train_dir.mkdir(exist_ok=True)
    for im in coco["images"]:
        link = train_dir / im["file_name"]
        if not link.exists():
            link.symlink_to((fake / (Path(im["file_name"]).stem + ".png")).resolve())
    shutil.copy(SYN / "annotations/synthetic_train.json", out / "annotations/synthetic_train.json")
    print(f"fold{k}: {len(coco['images'])} translated training tiles -> {out}")


if __name__ == "__main__":
    {"prepare": prepare, "batch": batch}[sys.argv[1]](int(sys.argv[2]))
