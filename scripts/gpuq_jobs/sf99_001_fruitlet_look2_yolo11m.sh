#!/bin/bash
# gpuq-gpu: 0
# gpuq-prio: 70
# gpuq-owner: synthetic_flowers
# gpuq-ram: 30
# gpuq-restart: no
# gpuq-after: sf99_000_fruitlet_look_render_s62
# gpuq-blockedby: 
# Fruitlet YOLO11m-seg from the v2 renders (sf99_000): COCO split -> YOLO, FEM-scale crops (<15 px instances
# dropped, saturation x0.4-0.8), renders-only and ->FEM. Compare: look->FEM 62.1 (3 seeds), blossom FP>=0.5 0.9/frame.
set -e
R=/home/workstation/oskar/synthetic_apple_flowers
cd $R
export YOLO_AUTOINSTALL=False
P=/home/workstation/oskar/venvs/yolo/bin/python
DS=results/fruitlet/ds_look_s62
Y=data/processed/yolo/fruitlet_look_s62
C=data/processed/yolo/fruitlet_look2_crop15_s62
if [ ! -d $Y/labels/val ]; then
  $P -c "
import json,random
d=json.load(open('$DS/coco_annotations.json')); ids=[i['id'] for i in d['images']]
random.Random(0).shuffle(ids); val=set(ids[:max(1,len(ids)//10)])
for s,keep in (('train',lambda i:i not in val),('val',lambda i:i in val)):
    im=[i for i in d['images'] if keep(i['id'])]; k={i['id'] for i in im}
    json.dump(dict(d,images=im,annotations=[a for a in d['annotations'] if a['image_id'] in k]),open('$DS/'+s+'.json','w'))
"
  for s in train val; do $P scripts/coco_to_yolo_seg.py $DS/$s.json $DS $Y $s; done
fi
[ -d $C/labels/val ] || $P scripts/crop_to_fruit_scale.py $Y $C --crops 6 --target 0.04 0.12 --desat 0.4 0.8 --min-width 15
$P scripts/train_fruitlet_yolo.py --data fruitlet_look2_crop15_s62 --model yolo11m-seg.pt --imgsz 640 --batch 16 --epochs 80 --hours 1.2 --out results/fruitlet/yolo11m_look2
$P scripts/train_fruitlet_yolo.py --data fruitlet_fem --model results/fruitlet/yolo11m_look2/train/weights/best.pt --epochs 100 --hours 0.6 --out results/fruitlet/yolo11m_look2_fem
for r in look2 look2_fem; do $P scripts/count_blossom_fp.py results/fruitlet/yolo11m_$r/train/weights/best.pt results/fruitlet/yolo11m_$r/blossom_fp.json > /dev/null; done
for r in look2 look2_fem; do echo "$r blossom $(python3 -c "import json;d=json.load(open('results/fruitlet/yolo11m_$r/blossom_fp.json'));print(d['total_conf025'],d['total_conf050'])")"; echo "$r FEM $(tr -d '\n ' < results/fruitlet/yolo11m_$r/test_fem/metrics.json)"; echo "$r CMU $(tr -d '\n ' < results/fruitlet/yolo11m_$r/test_cmu/metrics.json)"; done
