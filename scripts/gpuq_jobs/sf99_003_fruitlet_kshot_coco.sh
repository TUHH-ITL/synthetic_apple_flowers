#!/bin/bash
# gpuq-gpu: 0
# gpuq-prio: 70
# gpuq-owner: synthetic_flowers
# gpuq-ram: 30
# gpuq-restart: no
# gpuq-after: sf99_002_fruitlet_look2_fem_seeds
# gpuq-blockedby: 
# Fruitlet few-shot curve (coco start): FEM train subsets of k = 1/3/10/30 images, 3 draws each
# (data/processed/yolo/fruitlet_fem_k<k>_r<r>, full FEM val), FEM test + CMU, blossom FPs. Compare COCO vs synthetic start.
set -e
R=/home/workstation/oskar/synthetic_apple_flowers
cd $R
export YOLO_AUTOINSTALL=False
P=/home/workstation/oskar/venvs/yolo/bin/python
for k in 1 3 10 30; do for r in 0 1 2; do
  O=results/fruitlet/kshot/coco_k${k}_r${r}
  [ -f $O/blossom_fp.json ] && continue
  $P scripts/train_fruitlet_yolo.py --data fruitlet_fem_k${k}_r${r} --model yolo11m-seg.pt --epochs 100 --hours 0.25 --out $O
  $P scripts/count_blossom_fp.py $O/train/weights/best.pt $O/blossom_fp.json > /dev/null
  echo "coco k$k r$r FEM $(tr -d '\n ' < $O/test_fem/metrics.json) blossom $(python3 -c "import json;d=json.load(open('$O/blossom_fp.json'));print(d['total_conf025'],d['total_conf050'])")"
done; done
