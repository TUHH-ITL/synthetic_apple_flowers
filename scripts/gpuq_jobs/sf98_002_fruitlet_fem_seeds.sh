#!/bin/bash
# gpuq-gpu: 0
# gpuq-prio: 70
# gpuq-owner: synthetic_flowers
# gpuq-ram: 30
# gpuq-restart: no
# gpuq-after: sf98_001_fruitlet_look_yolo11m
# gpuq-blockedby: 
# Fruitlet FEM fine-tune noise: seeds 1/2 for COCO->FEM (v0 recipe, seed 0: FEM AP 61.3) and look->FEM
# (sf98_001, seed 0), so "pretrain beats v0" is judged against seed spread, not one run.
set -e
R=/home/workstation/oskar/synthetic_apple_flowers
cd $R
export YOLO_AUTOINSTALL=False
P=/home/workstation/oskar/venvs/yolo/bin/python
for s in 1 2; do
  $P scripts/train_fruitlet_yolo.py --data fruitlet_fem --model yolo11m-seg.pt --epochs 100 --hours 0.6 --seed $s --out results/fruitlet/yolo11m_fem_s$s
  $P scripts/train_fruitlet_yolo.py --data fruitlet_fem --model results/fruitlet/yolo11m_look/train/weights/best.pt --epochs 100 --hours 0.6 --seed $s --out results/fruitlet/yolo11m_look_fem_s$s
done
for r in fem_s1 fem_s2 look_fem_s1 look_fem_s2; do echo "$r FEM $(tr -d '\n ' < results/fruitlet/yolo11m_$r/test_fem/metrics.json)"; echo "$r CMU $(tr -d '\n ' < results/fruitlet/yolo11m_$r/test_cmu/metrics.json)"; done
