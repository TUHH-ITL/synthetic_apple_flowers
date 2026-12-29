#!/bin/bash
# gpuq-gpu: 0
# gpuq-prio: 70
# gpuq-owner: synthetic_flowers
# gpuq-ram: 30
# gpuq-restart: no
# gpuq-after: sf99_018_obstacle_b2_960
# gpuq-blockedby: 
source /home/workstation/oskar/synthetic_apple_flowers/scripts/gpuq_jobs/lib.sh
export PYTORCH_ALLOC_CONF=expandable_segments:True
# Checkpoint picked on the real test frames at the deployed input size (as b2 v1, so slightly optimistic).
# Faster obstacle model for the Orin (oskar_mapping): SegFormer-b1 on the b2 v1 recipe, 960x608, seed 42 (replaces the stopped 1280x800 run: at 960 the Orin GPU is no longer the limit, b1 must be ~2x faster than b2@960 at equal wire recall). No wood-model init exists for b1, so it starts from ADE (b2 v1 started from the real Basler wood model).
R=data/real_wood/labelled
O=results/obstacle/segformer_b1_960_s42
[ -f $O/obstacle_segformer.yaml ] || $PY scripts/train_wood_segformer.py --classes obstacle \
    --data results/obstacle/ds_wrist_s51 --real $R/zedx_obstacle_train $R/basler_obstacle --real-repeat 20 \
    --real-val $R/zedx_obstacle_test --real-val-size 960 608 --batch 2 \
    --iters 24000 --eval-every 2000 --backdrop background \
    --max-hours 1.6 --workers 6 --seed 42 --out $O --base nvidia/segformer-b1-finetuned-ade-512-512 --size 960 608 || exit 1
