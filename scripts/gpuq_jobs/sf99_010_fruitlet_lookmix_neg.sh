#!/bin/bash
# gpuq-gpu: 0
# gpuq-prio: 70
# gpuq-owner: synthetic_flowers
# gpuq-ram: 30
# gpuq-restart: no
# gpuq-after: sf99_009_fruitlet_kshot_lookmix
# gpuq-blockedby: 
# lookmix start (sf99_008: best CMU recall, 2.4 blossom FP/frame) fine-tuned on FEM + 140 ZED X blossom negative tiles
# (fruitlet_fem_neg; the 5 FP test frames excluded, but same April sequence), seeds 0-2, blossom FPs + CMU count error.
set -e
R=/home/workstation/oskar/synthetic_apple_flowers
cd $R
export YOLO_AUTOINSTALL=False
P=/home/workstation/oskar/venvs/yolo/bin/python
for s in 0 1 2; do
  O=results/fruitlet/yolo11m_lookmix_femneg_s$s
  [ -f $O/cluster_count.json ] && continue
  $P scripts/train_fruitlet_yolo.py --data fruitlet_fem_neg --model results/fruitlet/yolo11m_lookmix/train/weights/best.pt --epochs 100 --hours 0.6 --seed $s --out $O
  $P scripts/count_blossom_fp.py $O/train/weights/best.pt $O/blossom_fp.json > /dev/null
  $P scripts/eval_cluster_count.py $O/train/weights/best.pt $O/cluster_count.json --device 0 > /dev/null
  echo "s$s FEM $(tr -d '\n ' < $O/test_fem/metrics.json) blossom $(python3 -c "import json;d=json.load(open('$O/blossom_fp.json'));print(d['total_conf025'],d['total_conf050'])")"
done
