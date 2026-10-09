#!/usr/bin/env bash
# Procedural vs artist meshes: build both arms under identical conditions.
#
# 500 variants, not the old 35: every placed flower is a straight copy of a
# library template, so the library size is the training set's entire geometric
# vocabulary. At 35 one template appeared up to 64 times on a single tree and
# 13k annotated instances came from 31 distinct shapes. 500 only pays off if at
# least 500 flowers are placed, which is why this uses two trees rather than
# one -- at the same 70 clusters per tree, so flower density is unchanged.
#
# Everything except the flower library is held fixed -- same orchard seed, same
# tree, same leaf parameters, same camera poses (--seed), same sky pool
# (--lighting diffuse, matching the overcast Basler images the model is scored
# against). The two arms therefore differ only in the blossom geometry, which
# is the thing being measured.
set -euo pipefail

ROOT=/home/workstation/oskar/synthetic_apple_flowers
BLENDER=/home/workstation/blender/blender-4.2.1-linux-x64/blender
OUT=${1:?usage: run_mesh_ab.sh <workdir>}
POSES=${2:-35}
SEED=${3:-42}
VARIANTS=${4:-500}
CLUSTERS=${5:-70,70}
ROWS=${6:-1}
COLS=${7:-2}
# Which real camera the build targets. Mask convention and sky follow from
# it, and the two domains disagree on both -- leaving it unset means ZED
# thresholds, which is wrong for a Basler evaluation.
SCENARIO=${8:-basler}
# No --pink-level here on purpose. The orchard draws one per tree and prints it,
# and the two arms do print different values for the same seed, but that value
# only reaches the deprecated petal_pink_level argument of assign_tree_materials,
# which ignores it. Petal colour is chosen per flower from its stage in
# flower_generator (pink_bud -> heavy, early_bloom -> light, else white), so the
# arms are colour-matched as long as their stage mix matches. Pinning the flag
# would look like a control and do nothing.

mkdir -p "$OUT"
cd "$ROOT"

for ARM in procedural artist; do
  FLAG=""
  [ "$ARM" = "artist" ] && FLAG="--artist-flowers"

  if [ ! -f "$OUT/orchard_$ARM.blend" ]; then
    echo "=== [$ARM] orchard ==="
    $BLENDER -b --python scripts/generate_orchard.py -- \
      --rows "$ROWS" --cols "$COLS" --clusters "$CLUSTERS" \
      --variants "$VARIANTS" --seed "$SEED" $FLAG \
      --output "$OUT/orchard_$ARM.blend" > "$OUT/orchard_$ARM.log" 2>&1
  fi

  if [ ! -f "$OUT/ds_$ARM/coco_annotations.json" ]; then
    echo "=== [$ARM] dataset ($POSES poses) ==="
    .venv/bin/blenderproc run scripts/generate_dataset.py -- \
      --orchard "$OUT/orchard_$ARM.blend" --output "$OUT/ds_$ARM" \
      --num-images "$POSES" --seed "$SEED" --scenario "$SCENARIO" \
      > "$OUT/ds_$ARM.log" 2>&1
  fi

  python3 - "$OUT/ds_$ARM/coco_annotations.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
print(f"  -> {len(d['images'])} tiles, {len(d['annotations'])} instances")
PY
done
echo "=== both arms built ==="
