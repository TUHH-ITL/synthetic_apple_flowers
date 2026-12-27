#!/bin/bash
# Fruitlet scene: the scan orchard with spurs (results/spurs/build_spur_orchard.sh; 2 scan trees, 70 clusters, leaf rosettes)
# with fruitlet clusters (stage drawn per tree), fruitlet-stage foliage (grown spur leaves, bourse shoots)
# and posts + wires.
cd /home/workstation/oskar/synthetic_apple_flowers
export CUDA_VISIBLE_DEVICES=
B=/home/workstation/blender/blender-4.2.1-linux-x64/blender
D=results/fruitlet
S=${1:-61}
STAGE=${2:-6,18}
date
BASE=${BASE:-results/spurs/orchard_scan_spur.blend}
nice -n 10 $B -b $BASE --python scripts/add_fruitlets.py -- \
  --out $D/orchard_fr_s${S}_tmp.blend --stage-mm $STAGE --stage-per ${STAGE_PER:-tree} --seed $S > $D/fruitlets_s$S.log 2>&1
echo "fruitlets rc=$?"; grep "^fruitlets:" $D/fruitlets_s$S.log
nice -n 10 $B -b $D/orchard_fr_s${S}_tmp.blend --python scripts/add_fruitlet_foliage.py -- \
  --out $D/orchard_fr_s${S}_tmp2.blend --seed $S > $D/foliage_s$S.log 2>&1
echo "foliage rc=$?"; grep "^foliage:" $D/foliage_s$S.log
[ -f $D/orchard_fr_s${S}_tmp2.blend ] && mv $D/orchard_fr_s${S}_tmp2.blend $D/orchard_fr_s${S}_tmp.blend
nice -n 10 $B -b $D/orchard_fr_s${S}_tmp.blend --python scripts/add_trellis.py -- --out $D/orchard_fr_s${S}.blend --seed $S > $D/trellis_s$S.log 2>&1
echo "trellis rc=$?"; tail -3 $D/trellis_s$S.log
[ -f $D/orchard_fr_s${S}.blend ] && rm -f $D/orchard_fr_s${S}_tmp.blend && \
  echo "$(date -Is) deleted results/fruitlet/orchard_fr_s${S}_tmp.blend (intermediate, regenerable via build_fruitlet_orchard.sh $S)" >> results/vacation_2026-12/deleted_files.log
date
