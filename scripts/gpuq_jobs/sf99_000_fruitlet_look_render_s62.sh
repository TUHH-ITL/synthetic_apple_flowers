#!/bin/bash
# gpuq-gpu: 0
# gpuq-prio: 70
# gpuq-owner: synthetic_flowers
# gpuq-ram: 48
# gpuq-restart: no
# gpuq-after: sf98_005_fruitlet_crop15_yolo11m
# gpuq-blockedby: 
source /home/workstation/oskar/synthetic_apple_flowers/scripts/gpuq_jobs/lib.sh
# Fruitlet renders v2 on orchard s62: stage drawn per cluster 5-16 mm (s61: per tree, 12.7/15.0 mm only;
# FEM medians 7-16 mm by date), camera 80-200 mm (s61 renders: fruitlets 1.1 % of width vs 5.9 % in FEM),
# fruitlet skin darker and less green (value x0.5-0.8, hue -0.10..0) and its near-white sheen 0.6 -> 0.15,
# exposure -0.25..+0.75 EV. Trained on FEM-scale crops with <15 px instances dropped (sf99_001).
O=results/fruitlet/orchard_fr_s62.blend
P=results/fruitlet/ds_look_s62
[ -f $O ] || { echo "missing $O"; exit 1; }
if [ ! -f $P/coco_annotations.json ]; then
  chunks=()
  for start in 0 50 100 150; do
    end=$((start + 50)); C=${P}_chunks/p$(printf %03d $start)
    mkdir -p ${P}_chunks; chunks+=($C)
    [ -f $C/coco_annotations.json ] && continue
    rm -rf $C; echo "$(date +%T) render look poses $start-$end"
    PYTHONUNBUFFERED=1 .venv/bin/blenderproc run scripts/generate_dataset.py -- --orchard $O --output $C --num-images 200 --pose-range $start $end --seed 164 \
      --scenario wrist --target fruitlet --wood-masks --obstacle-masks --bark-library assets/bark_library --leaf-dr --rosette-leaf-dr --young-wood \
      --hair-max-dist 400 --hair-children 0 --clip-start 5 --wrist-distance 80 200 --wrist-line-of-sight 30 \
      --wrist-elevation 25 75 --wrist-roll 180 --fruitlet-hsv 0.3 0.6 0.5 0.8 --fruitlet-hue -0.10 0.0 --fruitlet-sheen 0.15 --exposure-range -0.25 0.75 > $C.log 2>&1
    [ -f $C/coco_annotations.json ] || { echo "slice $C failed"; exit 1; }
  done
  $PY scripts/merge_render_chunks.py --out $P "${chunks[@]}" | tail -1
fi
