#!/bin/bash
# Artist arms of fair v4, rendered as 10-pose slices in fresh processes: the
# artist scene leaks host memory per pose and a 70-pose run died at pose 11
# (SIGSEGV) and hung at pose 54 (80 GB RSS). Slices are merged afterwards.
cd /home/workstation/oskar/synthetic_apple_flowers
for spec in A:basler B:basler_polyhaven; do
  IFS=: read v pool <<< "$spec"
  P=results/fair_v4/ds_${v}_artist
  chunks=()
  for start in 0 10 20 30 40 50 60; do
    end=$((start + 10)); C=${P}_chunks/p$(printf %02d $start)
    mkdir -p ${P}_chunks; chunks+=($C)
    [ -f $C/coco_annotations.json ] && continue
    rm -rf $C; date; echo "== $v artist $pool poses $start-$end"
    PYTHONUNBUFFERED=1 /usr/bin/time -f "maxrss_kb=%M elapsed=%E" .venv/bin/blenderproc run scripts/generate_dataset.py -- --orchard results/fair_v4/orchard_artist.blend --output $C --num-images 70 --pose-range $start $end --seed 42 --scenario basler --full-resolution 5328 4608 --hdri-pool $pool --petal-tint results/colour/petal_tint_basler_artist.json > $C.log 2>&1
    echo "rc=$? $(tail -1 $C.log)"; grep -E "Rendered [0-9]+ tiles" $C.log
    [ -f $C/coco_annotations.json ] || { echo "slice failed, stopping"; exit 1; }
  done
  .venv/bin/python scripts/merge_render_chunks.py --out $P "${chunks[@]}" | tail -1
  .venv/bin/python scripts/analysis/find_redless_tiles.py $P
  .venv/bin/python scripts/analysis/petal_colour_distribution.py --coco $P/coco_annotations.json --images $P --out results/colour/fair_v4_${v}_artist.json > /dev/null
  .venv/bin/python -c "
import json,collections;g=json.load(open('$P/petal_groups.json'));c=collections.Counter(x['petal_group'] for x in g);print('bud share',round(c['bud']/sum(c.values()),3),dict(c))"
done; date
