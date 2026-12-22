#!/bin/bash
# Obstacle segmenter data: scan-tree orchard (2 rows x 3 trees) with posts + wires (add_trellis.py).
cd /home/workstation/oskar/synthetic_apple_flowers
export CUDA_VISIBLE_DEVICES=
B=/home/workstation/blender/blender-4.2.1-linux-x64/blender
D=results/obstacle
S=${1:-51}
date
nice -n 10 $B -b --python scripts/generate_orchard.py -- --rows 2 --cols 3 --clusters 70,70,70,70,70,70 --variants 500 --seed $S \
  --artist-flowers --ai-petals --secondary-bud-weight 0.29 --scan-trees --output $D/orchard_s${S}_raw.blend > $D/orchard_s$S.log 2>&1
echo "orchard rc=$?"; grep -E ": scan " $D/orchard_s$S.log
nice -n 10 $B -b $D/orchard_s${S}_raw.blend --python scripts/add_leaf_rosettes.py -- --out $D/orchard_s${S}_leaves.blend > $D/leaves_s$S.log 2>&1
echo "leaves rc=$?"
nice -n 10 $B -b $D/orchard_s${S}_leaves.blend --python scripts/add_trellis.py -- --out $D/orchard_s${S}.blend --seed $S > $D/trellis_s$S.log 2>&1
echo "trellis rc=$?"; tail -5 $D/trellis_s$S.log
[ -f $D/orchard_s${S}.blend ] && rm -f $D/orchard_s${S}_raw.blend $D/orchard_s${S}_leaves.blend && \
  echo "$(date -Is) deleted results/obstacle/orchard_s${S}_raw.blend and _leaves.blend (intermediate, regenerable via build_orchard.sh $S)" >> results/vacation_2026-12/deleted_files.log
date
