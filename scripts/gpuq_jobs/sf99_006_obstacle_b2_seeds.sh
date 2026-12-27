#!/bin/bash
# gpuq-gpu: 0
# gpuq-prio: 70
# gpuq-owner: synthetic_flowers
# gpuq-ram: 30
# gpuq-restart: no
# gpuq-after: sf99_005_fruitlet_kshot_look2
# gpuq-blockedby: 
source /home/workstation/oskar/synthetic_apple_flowers/scripts/gpuq_jobs/lib.sh
export PYTORCH_ALLOC_CONF=expandable_segments:True
# Seed repeats (43, 44) of the delivered obstacle SegFormer-B2 v1 recipe (sf93_001, seed 42; ~1.2 h each), so the
# real per-class IoU / wire recall of obstacle_segformer_b2_v1 gets a seed spread. Seed also redraws the synthetic val split.
R=data/real_wood/labelled
for s in 43 44; do
  O=results/obstacle/segformer_b2_v1_s$s
  [ -f $O/obstacle_segformer.yaml ] || $PY scripts/train_wood_segformer.py --classes obstacle \
      --data results/obstacle/ds_wrist_s51 --real $R/zedx_obstacle_train $R/basler_obstacle --real-repeat 20 \
      --real-val $R/zedx_obstacle_test --real-val-size 1920 1200 --size 1280 800 --batch 2 \
      --iters 24000 --eval-every 2000 --backdrop background --init results/wood/real_basler/ft_fold0/weights \
      --max-hours 1.6 --workers 6 --seed $s --out $O || exit 1
done
