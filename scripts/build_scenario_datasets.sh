#!/usr/bin/env bash
# Build all four scenario/arm datasets: {basler, zed} x {procedural, artist}.
#
# The two real camera domains are treated as separate scenarios, because their
# hand labels disagree on nearly everything -- fragment ceiling 6 against 3,
# speck floor 10px against 20px, and density 35.3 against 15.4 instances per
# megapixel of flower-bearing tile. Tuning one dataset between them produces
# masks that match neither.
#
# Canopy density is set by cluster count, and the two scenarios need different
# ones. Measured on 8-pose raw probes, 70 clusters per tree lands the arms at
# 31.0 and 35.7 /MP against Basler's 35.3, while 25 clusters lands them at 15.0
# and 15.6 against ZED's 15.4. At 70 clusters the artist arm overshoots ZED by
# 69%, so the count is picked per scenario rather than shared.
#
# Pose counts are sized to put roughly 2100 tiles in each training split, which
# is ~30 epochs at 8000 iterations and batch 8. The previous build's 459 tiles
# meant 139 epochs, and both arms' validation AP flattened two thirds of the
# way through the schedule -- the signature of too little data rather than too
# short a schedule. Basler yields ~43 raw tiles per pose at 90% retention, ZED
# ~31 at 60%, hence 70 and 140 poses.
#
# Orchards are reused: both cluster counts were already built during the density
# probes, and rebuilding them would cost an hour per arm for identical output.
set -euo pipefail

ROOT=/home/workstation/oskar/synthetic_apple_flowers
cd "$ROOT"

run_arm() {
  local scenario=$1 arm=$2 orchard=$3 poses=$4
  local out="$ROOT/results/ds_${scenario}_${arm}"

  if [ -f "$out/coco_annotations.json" ]; then
    echo "=== [$scenario/$arm] already built, skipping ==="
    return
  fi

  echo "=== [$scenario/$arm] $poses poses ==="
  .venv/bin/blenderproc run scripts/generate_dataset.py -- \
    --orchard "$orchard" --output "$out" \
    --num-images "$poses" --seed 42 --scenario "$scenario" \
    > "$ROOT/results/ds_${scenario}_${arm}.log" 2>&1
  echo "=== [$scenario/$arm] done ==="
}

# Paired per scenario so only two renders share the GPUs at a time.
echo "### BASLER: 70 clusters, 70 poses ###"
run_arm basler procedural "$ROOT/results/ab_mesh_v2/orchard_procedural.blend" 70 &
run_arm basler artist     "$ROOT/results/ab_mesh_v2/orchard_artist.blend"     70 &
wait

echo "### ZED: 25 clusters, 140 poses ###"
run_arm zed procedural "$ROOT/results/probe_c25/orchard_procedural.blend" 140 &
run_arm zed artist     "$ROOT/results/probe_c25/orchard_artist.blend"     140 &
wait

echo "### all four built ###"
for d in results/ds_basler_procedural results/ds_basler_artist \
         results/ds_zed_procedural results/ds_zed_artist; do
  if [ -f "$d/coco_annotations.json" ]; then
    .venv/bin/python - "$d/coco_annotations.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
print(f"  {sys.argv[1].split('/')[-2]:26s} {len(d['images']):5d} tiles {len(d['annotations']):6d} instances")
PY
  else
    echo "  $d MISSING"
  fi
done
