#!/bin/bash
# gpuq-gpu: 0
# gpuq-prio: 70
# gpuq-owner: synthetic_flowers
# gpuq-ram: 30
# gpuq-restart: no
# gpuq-after: sf98_004_fruitlet_crop_fem_seeds
# gpuq-blockedby: 
# Crop15: as sf98_003 but instances narrower than 15 px dropped (--min-width 15). sf98_003 crop zero-shot: FEM 2.9,
# CMU R50 27.1 (look 5.5); it fires on tiny dots, and 29 % of crop labels are <15 px vs 2 % in FEM.
# Fruitlet scale test. sf98_001 renders-only model: FEM AP 1.7 despite matched colour/view; rendered fruitlets
# are a median 1.1 % of image width vs 5.9 % in FEM. fruitlet_look_crop15_s61 = 6 crops per ds_look_s61 render,
# centred on a fruitlet at 4-12 % of crop width, 640x480 like FEM, saturation x0.4-0.8
# (scripts/crop_to_fruit_scale.py). Renders-only and crop->FEM, at FEM's 640 input size.
set -e
R=/home/workstation/oskar/synthetic_apple_flowers
cd $R
export YOLO_AUTOINSTALL=False
P=/home/workstation/oskar/venvs/yolo/bin/python
[ -d data/processed/yolo/fruitlet_look_crop15_s61/labels/val ] || { echo "missing crop dataset"; exit 1; }
$P scripts/train_fruitlet_yolo.py --data fruitlet_look_crop15_s61 --model yolo11m-seg.pt --imgsz 640 --batch 16 --epochs 80 --hours 1.2 --out results/fruitlet/yolo11m_crop15
$P scripts/train_fruitlet_yolo.py --data fruitlet_fem --model results/fruitlet/yolo11m_crop15/train/weights/best.pt --epochs 100 --hours 0.6 --out results/fruitlet/yolo11m_crop15_fem
for r in crop15 crop15_fem; do $P scripts/count_blossom_fp.py results/fruitlet/yolo11m_$r/train/weights/best.pt results/fruitlet/yolo11m_$r/blossom_fp.json > /dev/null; done
for r in crop15 crop15_fem; do echo "$r blossom $(python3 -c "import json;d=json.load(open('results/fruitlet/yolo11m_$r/blossom_fp.json'));print(d['total_conf025'],d['total_conf050'])")"; echo "$r FEM $(tr -d '\n ' < results/fruitlet/yolo11m_$r/test_fem/metrics.json)"; echo "$r CMU $(tr -d '\n ' < results/fruitlet/yolo11m_$r/test_cmu/metrics.json)"; done
