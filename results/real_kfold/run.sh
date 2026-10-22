#!/bin/bash
# Real k-fold pretraining study (cheap grid): 3 folds x {coco, procedural,
# artist} x {1 frame twice, 3 frames, all frames}, plus the synthetic models
# untouched. One GPU only (GPU1 belongs to another session's recording);
# finished runs are skipped, so the script can be restarted.
# GPU=0 by default; override with GPU=n.
cd /home/workstation/oskar/synthetic_apple_flowers
C=experiments/configs/real_kfold
R=results/real_kfold
GPU=${GPU:-0}
run_test() {  # name
  for s in real_test_interior real_test; do
    [ -f $R/$1/test_$s/test_metrics.json ] && continue
    CUDA_VISIBLE_DEVICES=$GPU .venv/bin/python -m experiments.training.maskrcnn.test --config $C/test_$1_$s.yaml > $R/$1.test_$s.log 2>&1 \
      || echo "$(date +%T) test $1 $s FAILED"
  done
}
for f in 0 1 2; do
  for i in procedural artist; do run_test fold${f}_${i}_zeroshot; done
done
echo "$(date +%T) zeroshot done"
for subset in train_1f_a train_1f_b train_3f train_all; do
  for f in 0 1 2; do
    for i in coco procedural artist; do
      n=fold${f}_${i}_${subset}
      if [ ! -f $R/$n/train/model_final.pth ]; then
        mkdir -p $R/$n
        echo "$(date +%T) train $n"
        CUDA_VISIBLE_DEVICES=$GPU .venv/bin/python -m experiments.training.maskrcnn.train --config $C/train_$n.yaml > $R/$n.train.log 2>&1 \
          || { echo "$(date +%T) train $n FAILED"; continue; }
      fi
      run_test $n
      echo "$(date +%T) done $n $(grep -o "'segm', {'AP': [0-9.]*" $R/$n.test_real_test_interior.log | tail -1)"
    done
  done
done
echo ALL_DONE
