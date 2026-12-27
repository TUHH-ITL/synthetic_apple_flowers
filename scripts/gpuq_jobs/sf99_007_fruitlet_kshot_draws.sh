#!/bin/bash
# gpuq-gpu: 0
# gpuq-prio: 70
# gpuq-owner: synthetic_flowers
# gpuq-ram: 30
# gpuq-restart: no
# gpuq-after: sf99_006_obstacle_b2_seeds
# gpuq-blockedby: 
# Few-shot curve, more draws (r3-r5) at k = 1 and 3 for all three starts: the k <= 3 spread across draws is
# as large as the gaps between starts (sf99_003-005). Short runs (~5 min each).
set -e
R=/home/workstation/oskar/synthetic_apple_flowers
cd $R
export YOLO_AUTOINSTALL=False
P=/home/workstation/oskar/venvs/yolo/bin/python
for k in 1 3; do for r in 3 4 5; do
  for arm in coco look look2; do
    case $arm in coco) M=yolo11m-seg.pt;; look) M=results/fruitlet/yolo11m_look/train/weights/best.pt;; look2) M=results/fruitlet/yolo11m_look2/train/weights/best.pt;; esac
    O=results/fruitlet/kshot/${arm}_k${k}_r${r}
    [ -f $O/blossom_fp.json ] && continue
    $P scripts/train_fruitlet_yolo.py --data fruitlet_fem_k${k}_r${r} --model $M --epochs 100 --hours 0.25 --out $O
    $P scripts/count_blossom_fp.py $O/train/weights/best.pt $O/blossom_fp.json > /dev/null
  done
done; done
python3 scripts/kshot_table.py
