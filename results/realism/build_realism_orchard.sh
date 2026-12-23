#!/bin/bash
# Realism A/B arm: the tree A/B scan arm's orchard (results/tree_ab/build_orchards.sh, seed 42,
# 2 scan trees) with every change from the 2026-12-23 botanical references and real frames:
# clusters per metre of spur wood 6-8 instead of 70 per tree, fruiting spurs + bourses,
# leaf rosettes, trellis with tied wires,
# yellow tree ties and an irrigation pipe. The render adds --young-wood.
# No bloom progress (browning, petal fall): the real validation frames have no such flowers,
# so that is a separate arm (BLOOM=1 -> orchard_realism_bloom.blend), not part of this one.
cd /home/workstation/oskar/synthetic_apple_flowers
export CUDA_VISIBLE_DEVICES=
B=/home/workstation/blender/blender-4.2.1-linux-x64/blender
D=results/realism
COMMON="--rows 1 --cols 2 --clusters 70,70 --variants 500 --seed 42 --artist-flowers --ai-petals --secondary-bud-weight 0.29 --scan-trees"
date
SCAN_CLUSTERS_PER_M=6,8 nice -n 10 $B -b --python scripts/generate_orchard.py -- $COMMON --output $D/raw0.blend > $D/orchard.log 2>&1
echo "orchard rc=$?"; grep -E "Tree [0-9]/|: scan |spur wood" $D/orchard.log
nice -n 10 $B -b $D/raw0.blend --python scripts/add_spurs.py -- --out $D/raw1.blend --seed 42 > $D/spurs.log 2>&1
echo "spurs rc=$?"; grep "^spurs:" $D/spurs.log
nice -n 10 $B -b $D/raw1.blend --python scripts/add_leaf_rosettes.py -- --out $D/raw2.blend > $D/leaves.log 2>&1
echo "leaves rc=$?"; grep -E "rosettes on|tufts" $D/leaves.log
nice -n 10 $B -b $D/raw2.blend --python scripts/add_trellis.py -- --out $D/orchard_realism.blend --seed 42 > $D/trellis.log 2>&1
echo "trellis rc=$?"; grep -E "row|trees" $D/trellis.log
if [ "${BLOOM:-0}" = 1 ]; then
  nice -n 10 $B -b $D/orchard_realism.blend --python scripts/add_bloom_progress.py -- --out $D/orchard_realism_bloom.blend --seed 42 > $D/bloom.log 2>&1
  echo "bloom rc=$?"; grep -E "progress" $D/bloom.log
fi
if [ -f $D/orchard_realism.blend ]; then
  rm -f $D/raw0.blend $D/raw1.blend $D/raw2.blend $D/raw3.blend
  echo "$(date -Is) deleted results/realism/raw0-3.blend (intermediates, regenerable via results/realism/build_realism_orchard.sh)" >> results/vacation_2026-12/deleted_files.log
fi
date
