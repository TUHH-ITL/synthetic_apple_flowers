#!/bin/bash
# gpuq-gpu: 0
# gpuq-prio: 70
# gpuq-owner: synthetic_flowers
# gpuq-ram: 30
# gpuq-restart: no
# gpuq-after: sf98_003_fruitlet_crop_yolo11m
# gpuq-blockedby: 
# Seeds 1/2 for crop->FEM (sf98_003, seed 0), to set it against the COCO->FEM / look->FEM seed spread (sf98_002).
set -e
R=/home/workstation/oskar/synthetic_apple_flowers
cd $R
export YOLO_AUTOINSTALL=False
P=/home/workstation/oskar/venvs/yolo/bin/python
for s in 1 2; do
  $P scripts/train_fruitlet_yolo.py --data fruitlet_fem --model results/fruitlet/yolo11m_crop/train/weights/best.pt --epochs 100 --hours 0.6 --seed $s --out results/fruitlet/yolo11m_crop_fem_s$s
done
for r in crop_fem_s1 crop_fem_s2; do echo "$r FEM $(tr -d '\n ' < results/fruitlet/yolo11m_$r/test_fem/metrics.json)"; echo "$r CMU $(tr -d '\n ' < results/fruitlet/yolo11m_$r/test_cmu/metrics.json)"; done
