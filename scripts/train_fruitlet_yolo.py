"""YOLO-seg fruitlet runs: synthetic pretrain, FEM fine-tune, segm AP on the FEM test split.

Data (Ultralytics layout, from scripts/coco_to_yolo_seg.py):
  data/processed/yolo/fruitlet_fem       real FEM (RealSense 640x480), SAM 3 masks from the
                                         oriented boxes (scripts/fem_sam3_masks.py)
  data/processed/yolo/fruitlet_<name>    synthetic renders (add_fruitlets.py + generate_dataset.py
                                         --target fruitlet), train/val split

Runs (each writes OUT/train/weights/best.pt, OUT/test_fem/metrics.json and OUT/test_cmu/metrics.json):
  train  --data fruitlet_fem | fruitlet_<name>  --model yolo11m-seg.pt | W.pt
Scoring is scripts/eval_yolo_coco.py on data/fruitlet_fem/coco/test_sam3.json, so the numbers
are pycocotools segm/bbox AP (max 100 detections).

    (Ultralytics env, YOLO_AUTOINSTALL=False)
    python scripts/train_fruitlet_yolo.py --data fruitlet_syn_s61 --model yolo11m-seg.pt \\
        --imgsz 1024 --epochs 40 --hours 2 --out results/fruitlet/yolo11m_syn
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
YDATA = ROOT / "data/processed/yolo"
FEM_TEST = ROOT / "data/fruitlet_fem/coco/test_sam3.json"
CMU_TEST = ROOT / "data/fruitlet_cmu/coco/test_labelled.json"  # 132 labelled 1440x1080 frames, masks not exhaustive


def data_yaml(name, out):
    d = YDATA / name
    val = "images/val" if (d / "images/val").exists() else "images/train"
    y = out / f"{name}.yaml"
    y.write_text(f"path: {d}\ntrain: images/train\nval: {val}\nnames:\n  0: fruitlet\n")
    return y


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", default="yolo11m-seg.pt")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--hours", type=float, default=1.0)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--test-imgsz", type=int, default=640, help="FEM images are 640x480")
    ap.add_argument("--cmu-imgsz", type=int, default=1440, help="CMU frames are 1440x1080")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=0, help="Ultralytics training seed (default 0, its own default)")
    ap.add_argument("--scale", type=float, default=0.5, help="Ultralytics scale augmentation gain (its default 0.5)")
    a = ap.parse_args()
    assert os.environ.get("YOLO_AUTOINSTALL") == "False", "set YOLO_AUTOINSTALL=False"
    from ultralytics import YOLO

    a.out.mkdir(parents=True, exist_ok=True)
    best = a.out / "train/weights/best.pt"
    if not best.exists():
        YOLO(a.model).train(data=str(data_yaml(a.data, a.out)), epochs=a.epochs, time=a.hours, imgsz=a.imgsz,
                            batch=a.batch, project=str(a.out.resolve()), name="train", exist_ok=True, workers=6,
                            close_mosaic=5, patience=0, plots=False, seed=a.seed, deterministic=True, scale=a.scale)
    rc = subprocess.call([sys.executable, str(ROOT / "scripts/eval_yolo_coco.py"), str(best), str(FEM_TEST),
                          str(ROOT / "data/fruitlet_fem"), str(a.out / "test_fem"), "--imgsz", str(a.test_imgsz)])
    if CMU_TEST.exists():  # second real set, other camera: compare by recall (AR100/R50), AP is biased low
        rc |= subprocess.call([sys.executable, str(ROOT / "scripts/eval_yolo_coco.py"), str(best), str(CMU_TEST),
                               str(ROOT / "data/fruitlet_cmu/mask_rcnn/bb_seg_images"), str(a.out / "test_cmu"),
                               "--imgsz", str(a.cmu_imgsz)])
    sys.exit(rc)


if __name__ == "__main__":
    main()
