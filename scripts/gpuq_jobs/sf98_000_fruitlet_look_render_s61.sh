#!/bin/bash
# gpuq-gpu: 0
# gpuq-prio: 70
# gpuq-owner: synthetic_flowers
# gpuq-ram: 48
# gpuq-restart: no
# gpuq-after: sf97_004_treeab_sapling_cam_seeds
# gpuq-blockedby: 
source /home/workstation/oskar/synthetic_apple_flowers/scripts/gpuq_jobs/lib.sh
# Fruitlet renders matched to FEM appearance (results/fruitlet/appearance_stats.json; close render sf94_002
# was zero-shot FEM AP 1.6: fruitlets 4x too saturated, +0.5 EV too bright, camera horizontal into sky/meadow).
# Now: camera 100-300 mm, looking down 25-75 deg (FEM is hand-held over soil), any roll, fruitlet skin
# saturation x0.3-0.6 / value x0.8-1.1 per fruitlet, exposure 0..+1 EV. CPU test (3 poses): fruitlet HSV sat 48
# vs FEM 35 (close render 130). 200 poses in 50-pose slices.
O=results/fruitlet/orchard_fr_s61.blend
P=results/fruitlet/ds_look_s61
[ -f $O ] || { echo "missing $O"; exit 1; }
if [ ! -f $P/coco_annotations.json ]; then
  chunks=()
  for start in 0 50 100 150; do
    end=$((start + 50)); C=${P}_chunks/p$(printf %03d $start)
    mkdir -p ${P}_chunks; chunks+=($C)
    [ -f $C/coco_annotations.json ] && continue
    rm -rf $C; echo "$(date +%T) render look poses $start-$end"
    PYTHONUNBUFFERED=1 .venv/bin/blenderproc run scripts/generate_dataset.py -- --orchard $O --output $C --num-images 200 --pose-range $start $end --seed 163 \
      --scenario wrist --target fruitlet --wood-masks --obstacle-masks --bark-library assets/bark_library --leaf-dr --rosette-leaf-dr --young-wood \
      --hair-max-dist 400 --hair-children 0 --clip-start 5 --wrist-distance 100 300 --wrist-line-of-sight 30 \
      --wrist-elevation 25 75 --wrist-roll 180 --fruitlet-hsv 0.3 0.6 0.8 1.1 --exposure-range 0 1 > $C.log 2>&1
    [ -f $C/coco_annotations.json ] || { echo "slice $C failed"; exit 1; }
  done
  $PY scripts/merge_render_chunks.py --out $P "${chunks[@]}" | tail -1
fi
