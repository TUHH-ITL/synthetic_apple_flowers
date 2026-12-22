#!/bin/bash
# Tree A/B: Sapling vs laser-scan trees; same flowers (artist + AI petals), same leaves (rosettes + tufts).
cd /home/workstation/oskar/synthetic_apple_flowers
export CUDA_VISIBLE_DEVICES=
B=/home/workstation/blender/blender-4.2.1-linux-x64/blender
D=results/tree_ab
COMMON="--rows 1 --cols 2 --clusters 70,70 --variants 500 --seed 42 --artist-flowers --ai-petals --secondary-bud-weight 0.29"
for arm in sapling scan; do
  extra=""; [ $arm = scan ] && extra="--scan-trees"
  date; echo "== $arm"
  $B -b --python scripts/generate_orchard.py -- $COMMON $extra --output $D/orchard_${arm}_raw.blend > $D/orchard_$arm.log 2>&1
  echo "orchard rc=$?"; grep -E "Tree [0-9]/|: scan " $D/orchard_$arm.log
  $B -b $D/orchard_${arm}_raw.blend --python scripts/add_leaf_rosettes.py -- --out $D/orchard_$arm.blend > $D/leaves_$arm.log 2>&1
  echo "leaves rc=$?"; grep -E "hid|rosettes on|tufts" $D/leaves_$arm.log
done; date
