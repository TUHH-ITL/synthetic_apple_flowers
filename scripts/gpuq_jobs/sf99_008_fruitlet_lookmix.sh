#!/bin/bash
# gpuq-gpu: 0
# gpuq-prio: 70
# gpuq-owner: synthetic_flowers
# gpuq-ram: 30
# gpuq-restart: no
# gpuq-after: sf99_007_fruitlet_kshot_draws
# gpuq-blockedby: 
# Fruitlet pretrain on look (s61) + look2 (s62) FEM-scale crops together (data/processed/yolo/fruitlet_lookmix_crop15,
# 2160/240), then FEM fine-tune, seeds 0-2, blossom FPs. Aim: look2's few-shot gain with v1's low blossom FPs.
# New package only if it matches v1 on FEM AP (62.1) and blossom FP >= 0.5 (0.9/frame).
set -e
R=/home/workstation/oskar/synthetic_apple_flowers
cd $R
export YOLO_AUTOINSTALL=False
P=/home/workstation/oskar/venvs/yolo/bin/python
M=results/fruitlet/yolo11m_lookmix
[ -f $M/blossom_fp.json ] || { $P scripts/train_fruitlet_yolo.py --data fruitlet_lookmix_crop15 --model yolo11m-seg.pt --imgsz 640 --batch 16 --epochs 80 --hours 1.2 --out $M
  $P scripts/count_blossom_fp.py $M/train/weights/best.pt $M/blossom_fp.json > /dev/null; }
for s in 0 1 2; do
  O=results/fruitlet/yolo11m_lookmix_fem_s$s
  [ -f $O/blossom_fp.json ] && continue
  $P scripts/train_fruitlet_yolo.py --data fruitlet_fem --model $M/train/weights/best.pt --epochs 100 --hours 0.6 --seed $s --out $O
  $P scripts/count_blossom_fp.py $O/train/weights/best.pt $O/blossom_fp.json > /dev/null
done
for r in lookmix lookmix_fem_s0 lookmix_fem_s1 lookmix_fem_s2; do echo "$r blossom $(python3 -c "import json;d=json.load(open('results/fruitlet/yolo11m_$r/blossom_fp.json'));print(d['total_conf025'],d['total_conf050'])") FEM $(tr -d '\n ' < results/fruitlet/yolo11m_$r/test_fem/metrics.json)"; done
