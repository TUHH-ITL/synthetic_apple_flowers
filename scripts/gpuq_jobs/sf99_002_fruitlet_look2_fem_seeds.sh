#!/bin/bash
# gpuq-gpu: 0
# gpuq-prio: 70
# gpuq-owner: synthetic_flowers
# gpuq-ram: 30
# gpuq-restart: no
# gpuq-after: sf99_001_fruitlet_look2_yolo11m
# gpuq-blockedby: 
# Seed repeats (1, 2) of the look2->FEM fine-tune (sf99_001, seed 0) so v2 vs v1 (look->FEM, 3 seeds) is judged
# on seed spread. Blossom FPs for each seed.
set -e
R=/home/workstation/oskar/synthetic_apple_flowers
cd $R
export YOLO_AUTOINSTALL=False
P=/home/workstation/oskar/venvs/yolo/bin/python
for s in 1 2; do
  $P scripts/train_fruitlet_yolo.py --data fruitlet_fem --model results/fruitlet/yolo11m_look2/train/weights/best.pt --epochs 100 --hours 0.6 --seed $s --out results/fruitlet/yolo11m_look2_fem_s$s
  $P scripts/count_blossom_fp.py results/fruitlet/yolo11m_look2_fem_s$s/train/weights/best.pt results/fruitlet/yolo11m_look2_fem_s$s/blossom_fp.json > /dev/null
done
for r in look2_fem_s1 look2_fem_s2; do echo "$r blossom $(python3 -c "import json;d=json.load(open('results/fruitlet/yolo11m_$r/blossom_fp.json'));print(d['total_conf025'],d['total_conf050'])")"; echo "$r FEM $(tr -d '\n ' < results/fruitlet/yolo11m_$r/test_fem/metrics.json)"; echo "$r CMU $(tr -d '\n ' < results/fruitlet/yolo11m_$r/test_cmu/metrics.json)"; done
