#!/bin/bash
# Build the two 2 x 8 Isaac Sim orchards: procedural flowers and artist flowers.
#
# Both have the same 16 tree shapes (a tree's shape is seeded by its index),
# so the two differ only in their flowers. The procedural orchard is one
# .blend. The artist one is generated in 2-tree chunks, because its flowers
# take ~2.3 GB of .blend per tree; each chunk is exported into the same
# directory and deleted.
#
#   scripts/build_isaac_orchards.sh [procedural|artist]...   # default: both
set -eo pipefail
cd "$(dirname "$0")/.."
B=/home/workstation/blender-4.2.1-linux-x64/blender
OUT=results/isaac_orchard_v2
ROWS=2 COLS=8 CLUSTERS=70 VARIANTS=35
mkdir -p $OUT

procedural() {
  local d=$OUT/procedural
  mkdir -p $d
  [ -f $d/orchard_2x8.blend ] || $B -b --python scripts/generate_orchard.py -- --rows $ROWS --cols $COLS \
    --clusters "$(printf "$CLUSTERS,%.0s" $(seq $((ROWS * COLS))) | sed 's/,$//')" --variants $VARIANTS --seed 11 \
    --output $d/orchard_2x8.blend > $d/generate.log 2>&1
  rm -rf $d/usd
  $B -b $d/orchard_2x8.blend --python scripts/export_isaac_orchard.py -- --out $d/usd > $d/export.log 2>&1
  $B -b --python scripts/check_isaac_orchard.py -- $d/usd/orchard.usda > $d/check.log 2>&1
  grep -E "^(OK|NOT OK|FAIL)" $d/check.log
}

artist() {
  local d=$OUT/artist
  mkdir -p $d/chunks
  rm -rf $d/usd
  for r in $(seq 0 $((ROWS - 1))); do
    for c in $(seq 0 2 $((COLS - 1))); do
      local id=$((r * COLS + c)) blend=$d/chunks/r${r}_c${c}.blend
      echo "$(date +%T) artist chunk row $r cols $c-$((c + 1))"
      $B -b --python scripts/generate_orchard.py -- --rows 1 --cols 2 --clusters $CLUSTERS,$CLUSTERS \
        --variants $VARIANTS --seed $((100 + id)) --artist-flowers --tree-shape-offset $id \
        --output $blend > $d/chunks/r${r}_c${c}.log 2>&1
      $B -b $blend --python scripts/export_isaac_orchard.py -- --out $d/usd \
        --tree-start $id --row $r --col-start $c >> $d/export.log 2>&1
      rm -f $blend
    done
  done
  $B -b --python scripts/check_isaac_orchard.py -- $d/usd/orchard.usda > $d/check.log 2>&1
  grep -E "^(OK|NOT OK|FAIL)" $d/check.log
}

for arm in "${@:-procedural artist}"; do
  for a in $arm; do $a; done
done
