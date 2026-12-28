#!/bin/bash
# gpuq-gpu: 0
# gpuq-prio: 70
# gpuq-owner: synthetic_flowers
# gpuq-ram: 30
# gpuq-restart: no
# gpuq-after: sf99_014_fruitlet_lookmix3
# gpuq-blockedby: 
# Seeds 1 and 2 of lookmix3 -> FEM + negatives (sf99_014 is seed 0), so lookmix3 vs v2's recipe is a 3-seed
# comparison (sf99_011 showed blossom FPs swing ~2x between seeds). ~1.6 h.
set -e
R=/home/workstation/oskar/synthetic_apple_flowers
cd $R
export YOLO_AUTOINSTALL=False
P=/home/workstation/oskar/venvs/yolo/bin/python
M=results/fruitlet/yolo11m_lookmix3
for s in 1 2; do
  O=results/fruitlet/yolo11m_lookmix3_femneg_s$s
  [ -f $O/test_cmu/metrics.json ] || $P scripts/train_fruitlet_yolo.py --data fruitlet_fem_neg --model $M/train/weights/best.pt --epochs 100 --hours 0.6 --seed $s --out $O
  $P scripts/count_blossom_fp.py $O/train/weights/best.pt $O/blossom_fp.json > /dev/null
  $P scripts/eval_cluster_count.py $O/train/weights/best.pt $O/cluster_count.json --device 0 > /dev/null
  $P scripts/count_blossom_fp_basler.py $O/basler_blossom_fp.json $O/train/weights/best.pt --device 0
  echo "s$s FEM $(tr -d '\n ' < $O/test_fem/metrics.json)"
done
