#!/bin/bash
# gpuq-gpu: 0
# gpuq-prio: 70
# gpuq-owner: synthetic_flowers
# gpuq-ram: 30
# gpuq-restart: yes
# gpuq-after: sf97_003_treeab_sapling_seeds
# gpuq-blockedby: 
source /home/workstation/oskar/synthetic_apple_flowers/scripts/gpuq_jobs/lib.sh
# Tree A/B noise check: seeds 43/44 for the Sapling+cam arm (seed 42: 9.9).
C=experiments/configs/scenario_ab
train_and_test $C/train_basler_treeab_sapling_cam_s43.yaml $C/test_basler_treeab_sapling_cam_s43_on_real_interior.yaml || exit 1
train_and_test $C/train_basler_treeab_sapling_cam_s44.yaml $C/test_basler_treeab_sapling_cam_s44_on_real_interior.yaml || exit 1
