#!/bin/bash
# CPU: the Basler camera model on the sapling arm's rendered chunks, then the
# same merge / batch / 1606-tile match as the sapling arm, so both arms train
# on identical tiles that differ only in their optics.
set -e
cd /home/workstation/oskar/synthetic_apple_flowers
export CUDA_VISIBLE_DEVICES=
PY=.venv/bin/python
SRC=results/tree_ab/ds_sapling_chunks
OUT=results/tree_ab/ds_sapling_cam_chunks
chunks=()
for c in p00 p10 p20 p30 p40 p50 p60; do
  [ -f $SRC/$c/coco_annotations.json ] || { echo "missing $SRC/$c"; exit 1; }
  chunks+=($OUT/$c)
  [ -f $OUT/$c/camera_model.json ] && continue
  echo "$(date +%T) camera model $c"
  $PY scripts/apply_camera_model.py --dataset $SRC/$c --out $OUT/$c --seed ${c#p} | tail -1
done
P=results/tree_ab/ds_sapling_cam
[ -f $P/coco_annotations.json ] || $PY scripts/merge_render_chunks.py --out $P "${chunks[@]}" | tail -1
B=data/processed/treeab_sapling_cam
[ -d $B ] || $PY scripts/build_ab_batch.py --dataset $P --out $B 2>&1 | tail -3
$PY scripts/match_ab_batch_size.py --batch-root $B --target-tiles 1606 2>&1 | tail -1
echo "$(date +%T) done"
