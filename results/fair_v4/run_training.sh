#!/bin/bash
# Two queues, one per GPU: procedural arms on GPU 0, artist arms on GPU 1.
# Each config says cuda:0; CUDA_VISIBLE_DEVICES picks the card.
cd /home/workstation/oskar/synthetic_apple_flowers
C=experiments/configs/scenario_ab
queue() {
  gpu=$1; shift
  for name in "$@"; do
    R=results/fair4_basler_$name; mkdir -p $R
    echo "$(date +%T) start $name gpu $gpu"
    CUDA_VISIBLE_DEVICES=$gpu .venv/bin/python -m experiments.training.maskrcnn.train --config $C/train_basler_fair4_$name.yaml > $R/train.log 2>&1 \
      && CUDA_VISIBLE_DEVICES=$gpu .venv/bin/python -m experiments.training.maskrcnn.test --config $C/test_basler_fair4_${name}_on_real_interior.yaml > $R/test.log 2>&1
    echo "$(date +%T) done $name rc=$?"
  done
}
queue 0 A_procedural B_procedural &
queue 1 A_artist B_artist &
wait; echo ALL_DONE
