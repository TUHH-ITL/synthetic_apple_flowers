#!/bin/bash
# Scan-tree orchard (same as tree_ab scan arm: 2 scan trees, 70 clusters each) with fruiting
# spurs + bourses under every cluster (scripts/add_spurs.py), then leaf rosettes at the bourses.
cd /home/workstation/oskar/synthetic_apple_flowers
export CUDA_VISIBLE_DEVICES=
B=/home/workstation/blender/blender-4.2.1-linux-x64/blender
D=results/spurs
COMMON="--rows 1 --cols 2 --clusters 70,70 --variants 500 --seed 42 --artist-flowers --ai-petals --secondary-bud-weight 0.29 --scan-trees"
date
nice -n 10 $B -b --python scripts/generate_orchard.py -- $COMMON --output $D/orchard_scan_raw.blend > $D/orchard.log 2>&1
echo "orchard rc=$?"; grep -E "Tree [0-9]/|: scan " $D/orchard.log
nice -n 10 $B -b $D/orchard_scan_raw.blend --python scripts/add_spurs.py -- --out $D/orchard_scan_spur_raw.blend --seed 42 > $D/spurs.log 2>&1
echo "spurs rc=$?"; grep "^spurs:" $D/spurs.log
nice -n 10 $B -b $D/orchard_scan_spur_raw.blend --python scripts/add_leaf_rosettes.py -- --out $D/orchard_scan_spur.blend > $D/leaves.log 2>&1
echo "leaves rc=$?"; grep -E "rosettes on|tufts" $D/leaves.log
if [ -f $D/orchard_scan_spur.blend ]; then
  rm -f $D/orchard_scan_raw.blend $D/orchard_scan_spur_raw.blend
  echo "$(date -Is) deleted results/spurs/orchard_scan_raw.blend, orchard_scan_spur_raw.blend (intermediates, regenerable via results/spurs/build_spur_orchard.sh)" >> results/vacation_2026-12/deleted_files.log
fi
date
