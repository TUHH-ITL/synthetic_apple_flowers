#!/bin/bash
# gpuq-gpu: 0
# gpuq-prio: 70
# gpuq-owner: synthetic_flowers
# gpuq-ram: 30
# gpuq-restart: no
# gpuq-after: sf99_021_flower_640_folds01
# gpuq-blockedby: 
# Flower model at ZED scale (oskar_mapping): v1 fine-tunes on 640 px native tiles at imgsz 1024 (flowers median ~77 px
# at the input), the Orin runs the ZED at native 1920x1216 (v1 detections median ~42 px). Tested at imgsz 640 (native
# tile scale, flowers ~48 px) the v1 k-fold models drop 37.7 -> 31.6 segm AP. Same recipe, fine-tune at imgsz 640.
set -e
cd /home/workstation/oskar/synthetic_apple_flowers
export YOLO_AUTOINSTALL=False
P=/home/workstation/oskar/venvs/yolo/bin/python
PRE=results/yolo_kfold/mix4_yolo11m/train/weights/best.pt
o=results/yolo_kfold/fold2_mix4_yolo11m_train_all_640
[ -f $o/summary.json ] || $P scripts/train_yolo_seg.py finetune --model $PRE --fold 2 --subset train_all --imgsz 640 --hours 1.0 --out $o
o=results/yolo_kfold/deploy_mix4_yolo11m_real_all_640
[ -f $o/train/weights/last.pt ] || $P scripts/train_yolo_seg.py finetune --model $PRE --data real_all --imgsz 640 --hours 1.0 --out $o
