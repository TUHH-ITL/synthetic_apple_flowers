#!/bin/bash
# gpuq-gpu: 0
# gpuq-prio: 70
# gpuq-owner: synthetic_flowers
# gpuq-ram: 30
# gpuq-restart: no
# gpuq-after: sf99_010_fruitlet_lookmix_neg
# gpuq-blockedby: 
# Seed repeat of the lookmix pretrain itself (sf99_008 used seed 0 for the pretrain; only the FEM fine-tune had
# 3 seeds), then FEM s0, ZED + Basler blossom FPs, CMU count: is the v2 candidate's pretrain stable?
set -e
R=/home/workstation/oskar/synthetic_apple_flowers
cd $R
export YOLO_AUTOINSTALL=False
P=/home/workstation/oskar/venvs/yolo/bin/python
M=results/fruitlet/yolo11m_lookmix_p1
[ -f $M/train/weights/best.pt ] || $P scripts/train_fruitlet_yolo.py --data fruitlet_lookmix_crop15 --model yolo11m-seg.pt --imgsz 640 --batch 16 --epochs 80 --hours 1.2 --seed 1 --out $M
O=results/fruitlet/yolo11m_lookmix_p1_fem_s0
[ -f $O/test_cmu/metrics.json ] || $P scripts/train_fruitlet_yolo.py --data fruitlet_fem --model $M/train/weights/best.pt --epochs 100 --hours 0.6 --seed 0 --out $O
$P scripts/count_blossom_fp.py $O/train/weights/best.pt $O/blossom_fp.json > /dev/null
$P scripts/eval_cluster_count.py $O/train/weights/best.pt $O/cluster_count.json --device 0
$P scripts/count_blossom_fp_basler.py $O/basler_blossom_fp.json $O/train/weights/best.pt --device 0
echo "FEM $(tr -d '\n ' < $O/test_fem/metrics.json)"; echo "CMU $(tr -d '\n ' < $O/test_cmu/metrics.json)"
