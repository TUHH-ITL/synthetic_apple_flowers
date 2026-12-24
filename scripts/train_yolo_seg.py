"""YOLO-seg runs for the flower k-fold, comparable with the Detectron2 runs in results/real_kfold.

pretrain: COCO weights -> synthetic set (e.g. mix4), then zero-shot score on each fold's
          real_test_interior.
finetune: start weights (COCO or a pretrain's best.pt) -> one fold's real train subset,
          then score on that fold's real_test_interior.

Scoring uses scripts/eval_yolo_coco.py (pycocotools, max 100 detections), so AP matches
the Detectron2 numbers. Run with the Ultralytics env and YOLO_AUTOINSTALL=False.

    python scripts/train_yolo_seg.py pretrain --model yolo11m-seg.pt --data mix4 --out results/yolo_kfold/mix4_yolo11m
    python scripts/train_yolo_seg.py finetune --model W.pt --fold 0 --subset train_3f --out results/yolo_kfold/...
    python scripts/train_yolo_seg.py finetune --model W.pt --data real_all --out results/yolo_kfold/deploy_...  # no fold: no scoring
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
YDATA = ROOT / "data/processed/yolo"
KFOLD = ROOT / "data/processed/basler_kfold"
EPOCHS = {"train_1f_a": 100, "train_1f_b": 100, "train_3f": 80, "train_6f": 60, "train_all": 50}


def score(weights, fold, out, imgsz):
    k = KFOLD / f"fold{fold}"
    cmd = [sys.executable, "-I", str(ROOT / "scripts/eval_yolo_coco.py"), str(weights),
           str(k / "annotations/real_test_interior.json"), str(k / "real_test_interior"), str(out),
           "--imgsz", str(imgsz)]
    subprocess.run(cmd, check=True)
    return json.load(open(Path(out) / "metrics.json"))


def train(model, data, out, epochs, imgsz, batch, hours, seed):
    from ultralytics import YOLO
    out = Path(out).resolve()
    m = YOLO(model)
    m.train(data=str(data), epochs=epochs, imgsz=imgsz, batch=batch, time=hours, seed=seed, deterministic=False,
            project=str(out.parent), name=out.name, exist_ok=True, workers=8, plots=False, verbose=False,
            patience=0, cache=False)
    best = out / "weights/best.pt"
    return best if best.exists() else out / "weights/last.pt"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["pretrain", "finetune", "score"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", default="mix4")
    ap.add_argument("--fold", type=int)
    ap.add_argument("--subset", default="train_all")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--hours", type=float, default=3.5, help="Ultralytics time cap")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    if os.environ.get("YOLO_AUTOINSTALL", "").lower() != "false":
        sys.exit("set YOLO_AUTOINSTALL=False (it installs a pip TensorRT that breaks the Orin's TRT 11)")
    out = Path(a.out)
    if a.mode == "pretrain":
        best = train(a.model, YDATA / f"{a.data}.yaml", out / "train", a.epochs or 40, a.imgsz, a.batch, a.hours, a.seed)
        res = {f"fold{f}": score(best, f, out / f"test_fold{f}", a.imgsz) for f in range(3)}
    elif a.mode == "finetune" and a.fold is None:
        # Deployment model: fine-tune on --data (e.g. real_all, every annotated frame), no held-out test.
        train(a.model, YDATA / f"{a.data}.yaml", out / "train", a.epochs or EPOCHS["train_all"],
              a.imgsz, a.batch, a.hours, a.seed)
        print(json.dumps({"weights": str(out / "train/weights/last.pt")}))
        return
    elif a.mode == "finetune":
        train(a.model, YDATA / f"fold{a.fold}_{a.subset}.yaml", out / "train", a.epochs or EPOCHS[a.subset],
              a.imgsz, a.batch, a.hours, a.seed)
        # The fold yamls' val split is the fold's test frames, so best.pt is picked on the test set
        # (2.5-10 AP optimistic, results/vacation_2026-12/yolo_kfold.md). Score the final weights,
        # as the Detectron2 runs do with model_final.pth.
        last = out / "train/weights/last.pt"
        res = {f"fold{a.fold}": score(last, a.fold, out / "test_real_test_interior", a.imgsz)}
    else:
        res = {f"fold{a.fold}": score(a.model, a.fold, out / "test_real_test_interior", a.imgsz)}
    json.dump(res, open(out / "summary.json", "w"), indent=1)
    print(json.dumps({k: round(v["segm"]["AP"], 2) for k, v in res.items()}))


if __name__ == "__main__":
    main()
