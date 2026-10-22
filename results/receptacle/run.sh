#!/bin/bash
# Hypanthium label test: fair v3 procedural re-rendered twice, receptacle
# 'none' and 'occluding', then trained side by side (one per GPU).
cd /home/workstation/oskar/synthetic_apple_flowers
C=experiments/configs/scenario_ab
for r in none occluding; do
  P=results/receptacle/ds_$r
  [ -f $P/coco_annotations.json ] && continue
  echo "$(date +%T) render $r"
  PYTHONUNBUFFERED=1 .venv/bin/blenderproc run scripts/generate_dataset.py -- --orchard results/fair_v3/orchard_procedural.blend --output $P --num-images 70 --seed 42 --scenario basler --full-resolution 5328 4608 --petal-tint results/colour/petal_tint_basler.json --receptacle-label $r > $P.log 2>&1
  echo "$(date +%T) render $r rc=$? $(grep -E 'Rendered [0-9]+ tiles' $P.log)"
  [ -f $P/coco_annotations.json ] || { echo "render $r failed"; exit 1; }
  .venv/bin/python scripts/analysis/find_redless_tiles.py $P
done
for r in none occluding; do
  B=data/processed/fair_basler_procedural_rec$r
  [ -d $B ] || .venv/bin/python scripts/build_ab_batch.py --dataset results/receptacle/ds_$r --out $B 2>&1 | tail -3
  .venv/bin/python scripts/match_ab_batch_size.py --batch-root $B --target-tiles 1830 2>&1 | tail -1
done
gpu=0
for r in none occluding; do
  R=results/fair_basler_procedural_rec$r; mkdir -p $R
  ( CUDA_VISIBLE_DEVICES=$gpu .venv/bin/python -m experiments.training.maskrcnn.train --config $C/train_basler_fair_procedural_rec$r.yaml > $R/train.log 2>&1 \
      && CUDA_VISIBLE_DEVICES=$gpu .venv/bin/python -m experiments.training.maskrcnn.test --config $C/test_basler_fair_procedural_rec${r}_on_real_interior.yaml > $R/test.log 2>&1
    echo "$(date +%T) trained $r rc=$?" ) &
  gpu=1
done
wait; echo ALL_DONE
