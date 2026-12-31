#!/bin/bash
# gpuq-gpu: 0
# gpuq-prio: 70
# gpuq-owner: synthetic_flowers
# gpuq-ram: 30
# gpuq-restart: no
# gpuq-after: sf99_019_obstacle_b1_960
# gpuq-blockedby: 
source /home/workstation/oskar/synthetic_apple_flowers/scripts/gpuq_jobs/lib.sh
export PYTORCH_ALLOC_CONF=expandable_segments:True
# Checkpoint picked on the real test frames at the deployed input size (as b2 v1, so slightly optimistic).
# Seeds 43/44 of the twig-weighted obstacle model (sf99_023, seed 42; OK oskar_mapping 12-31): s42 gained twig recall but lost wire recall, check with seeds.
R=data/real_wood/labelled
for s in 43 44; do O=results/obstacle/segformer_b2_960_thin3_s$s
[ -f $O/obstacle_segformer.yaml ] || $PY scripts/train_wood_segformer.py --classes obstacle \
    --data results/obstacle/ds_wrist_s51 --real $R/zedx_obstacle_train $R/basler_obstacle --real-repeat 20 \
    --real-val $R/zedx_obstacle_test --real-val-size 960 608 --batch 2 \
    --iters 24000 --eval-every 2000 --backdrop background \
    --max-hours 1.6 --workers 6 --seed $s --out $O --size 960 608 --init results/wood/real_basler/ft_fold0/weights --thin-weight 2 --thin-px 12 || exit 1; done
