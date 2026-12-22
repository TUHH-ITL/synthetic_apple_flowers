#!/bin/bash
cd /home/workstation/oskar/synthetic_apple_flowers
PYTHONUNBUFFERED=1 .venv/bin/blenderproc run scripts/generate_dataset.py -- --orchard results/fair_v4/orchard_procedural.blend --output results/fair_v4/chunktest --num-images 70 --pose-range 5 7 --seed 42 --scenario basler --full-resolution 5328 4608 --hdri-pool basler --petal-tint results/colour/petal_tint_basler.json 2>&1 | while IFS= read -r l; do echo "$(date +%T) $l"; done > results/fair_v4/chunktest.log
.venv/bin/python - <<'PY'
import json
def keys(d, poses):
    t = json.load(open(f"{d}/tile_metadata.json"))
    t = t["tiles"] if isinstance(t, dict) else t
    return [(x["pose_idx"], x["x_start"], x["y_start"], x.get("hdri"), round(x.get("exposure", 0), 6)) for x in t if x["pose_idx"] in poses]
a = keys("results/fair_v4/ds_A_procedural", (5, 6)); b = keys("results/fair_v4/chunktest", (5, 6))
print("tiles", len(a), len(b), "identical", a == b)
PY
echo CHUNKTEST_DONE
