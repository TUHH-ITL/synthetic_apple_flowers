#!/bin/bash
# Fair v4 renders, one at a time: A = basler pool, B = basler_polyhaven pool.
cd /home/workstation/oskar/synthetic_apple_flowers
for spec in A:procedural:basler A:artist:basler B:procedural:basler_polyhaven B:artist:basler_polyhaven; do
  IFS=: read v arm pool <<< "$spec"
  T=results/colour/petal_tint_basler.json; [ $arm = artist ] && T=results/colour/petal_tint_basler_artist.json
  P=results/fair_v4/ds_${v}_$arm
  date; echo "== $v $arm $pool"
  .venv/bin/blenderproc run scripts/generate_dataset.py -- --orchard results/fair_v4/orchard_$arm.blend --output $P --num-images 70 --seed 42 --scenario basler --full-resolution 5328 4608 --hdri-pool $pool --petal-tint $T > $P.log 2>&1
  echo "rc=$?"; grep -E "Rendered [0-9]+ tiles|tints|Lighting" $P.log
  .venv/bin/python scripts/analysis/find_redless_tiles.py $P
  .venv/bin/python scripts/analysis/petal_colour_distribution.py --coco $P/coco_annotations.json --images $P --out results/colour/fair_v4_${v}_$arm.json > /dev/null
  .venv/bin/python -c "
import json,collections;g=json.load(open('$P/petal_groups.json'));c=collections.Counter(x['petal_group'] for x in g);print('bud share',round(c['bud']/sum(c.values()),3),dict(c))"
done; date
