#!/bin/bash
# gpuq-gpu: 0
# gpuq-prio: 70
# gpuq-owner: synthetic_flowers
# gpuq-ram: 30
# gpuq-restart: no
# gpuq-after: sf99_017_obstacle_b1_1280
# gpuq-blockedby: 
source /home/workstation/oskar/synthetic_apple_flowers/scripts/gpuq_jobs/lib.sh
export PYTORCH_ALLOC_CONF=expandable_segments:True
# Checkpoint picked on the real test frames at the deployed input size (as b2 v1, so slightly optimistic).
# Faster obstacle model for the Orin (oskar_mapping): b2 v1 recipe trained at 960x608 (multiple of 32), same wood-model init, seed 42.
R=data/real_wood/labelled
O=results/obstacle/segformer_b2_960_s42
[ -f $O/obstacle_segformer.yaml ] || $PY scripts/train_wood_segformer.py --classes obstacle \
    --data results/obstacle/ds_wrist_s51 --real $R/zedx_obstacle_train $R/basler_obstacle --real-repeat 20 \
    --real-val $R/zedx_obstacle_test --real-val-size 960 608 --batch 2 \
    --iters 24000 --eval-every 2000 --backdrop background \
    --max-hours 1.6 --workers 6 --seed 42 --out $O --size 960 608 --init results/wood/real_basler/ft_fold0/weights || exit 1
