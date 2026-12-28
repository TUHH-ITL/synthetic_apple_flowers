#!/bin/bash
# gpuq-gpu: 0
# gpuq-prio: 70
# gpuq-owner: synthetic_flowers
# gpuq-ram: 30
# gpuq-restart: no
# gpuq-after: sf99_015_fruitlet_lookmix3_seeds
# gpuq-blockedby: 
# Scale experiment (oskar_mapping's variant): lookmix3 -> FEM + negatives at 640 with scale augmentation 0.7
# (default 0.5), fruitlets ~20-50 px around the ZED's ~30 px. Seed 0, same checks as sf99_014. ~1 h.
set -e
R=/home/workstation/oskar/synthetic_apple_flowers
cd $R
export YOLO_AUTOINSTALL=False
P=/home/workstation/oskar/venvs/yolo/bin/python
M=results/fruitlet/yolo11m_lookmix3
O=results/fruitlet/yolo11m_lookmix3_femneg_sc07_s0
[ -f $O/test_cmu/metrics.json ] || $P scripts/train_fruitlet_yolo.py --data fruitlet_fem_neg --model $M/train/weights/best.pt --epochs 100 --hours 0.6 --seed 0 --scale 0.7 --out $O
$P scripts/count_blossom_fp.py $O/train/weights/best.pt $O/blossom_fp.json > /dev/null
$P scripts/eval_cluster_count.py $O/train/weights/best.pt $O/cluster_count.json --device 0 > /dev/null
$P scripts/count_blossom_fp_basler.py $O/basler_blossom_fp.json $O/train/weights/best.pt --device 0
echo "FEM $(tr -d '\n ' < $O/test_fem/metrics.json)"
