#!/bin/bash
# Build two separate Isaac Sim orchards, 2 rows x 2 trees each: one with
# procedural flowers, one with artist flowers.
#
# Both have the same 4 tree shapes (a tree's shape is seeded by its index)
# and the same cluster layout seed, so they differ only in their flowers.
# 30 corymbs per tree give ~150 flowers.
#
#   scripts/build_isaac_orchards.sh [procedural] [artist]   # default: both
set -eo pipefail
cd "$(dirname "$0")/.."
B=/home/workstation/blender-4.2.1-linux-x64/blender
OUT=results/isaac_orchard_v2
ROWS=2 COLS=2 CLUSTERS=30 VARIANTS=35 SEED=11

build() {  # arm, extra generate_orchard.py flags
  local arm=$1 d=$OUT/$1; shift
  mkdir -p $d
  echo "$(date +%T) $arm: generate"
  [ -f $d/orchard.blend ] || $B -b --python scripts/generate_orchard.py -- --rows $ROWS --cols $COLS \
    --clusters "$(printf "$CLUSTERS,%.0s" $(seq $((ROWS * COLS))) | sed 's/,$//')" --variants $VARIANTS \
    --seed $SEED "$@" --output $d/orchard.blend > $d/generate.log 2>&1
  echo "$(date +%T) $arm: export"
  rm -rf $d/usd
  $B -b $d/orchard.blend --python scripts/export_isaac_orchard.py -- --out $d/usd > $d/export.log 2>&1
  $B -b --python scripts/check_isaac_orchard.py -- $d/usd/orchard.usda > $d/check.log 2>&1
  echo "$(date +%T) $arm: $(grep -E '^(OK|NOT OK)' $d/check.log)"
}

for arm in ${@:-procedural artist}; do
  case $arm in
    procedural) build procedural ;;
    artist) build artist --artist-flowers ;;
  esac
done
