#!/bin/bash
# gpuq-gpu: 0
# gpuq-prio: 70
# gpuq-owner: synthetic_flowers
# gpuq-ram: 30
# gpuq-restart: no
# gpuq-after: sf98_000_fruitlet_look_render_s61
# gpuq-blockedby: 
# Fruitlet YOLO11m-seg from the FEM-matched renders (sf98_000): synthetic-only (zero-shot; close render: FEM AP
# 1.6) and synthetic->FEM (close->FEM 61.1, COCO->FEM v0 61.3; CMU R50 66.4 for v0). Blossom FPs on ZED frames.
set -e
R=/home/workstation/oskar/synthetic_apple_flowers
cd $R
export YOLO_AUTOINSTALL=False
P=/home/workstation/oskar/venvs/yolo/bin/python
DS=results/fruitlet/ds_look_s61
Y=data/processed/yolo/fruitlet_look_s61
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
$P scripts/train_fruitlet_yolo.py --data fruitlet_look_s61 --model yolo11m-seg.pt --imgsz 1280 --batch 4 --epochs 60 --hours 1.5 --out results/fruitlet/yolo11m_look
$P scripts/train_fruitlet_yolo.py --data fruitlet_fem --model results/fruitlet/yolo11m_look/train/weights/best.pt --epochs 100 --hours 0.6 --out results/fruitlet/yolo11m_look_fem
for r in look look_fem; do $P scripts/count_blossom_fp.py results/fruitlet/yolo11m_$r/train/weights/best.pt results/fruitlet/yolo11m_$r/blossom_fp.json > /dev/null; done
for r in look look_fem; do echo "$r blossom $(python3 -c "import json;d=json.load(open('results/fruitlet/yolo11m_$r/blossom_fp.json'));print(d['total_conf025'],d['total_conf050'])")"; echo "$r FEM $(tr -d '\n ' < results/fruitlet/yolo11m_$r/test_fem/metrics.json)"; echo "$r CMU $(tr -d '\n ' < results/fruitlet/yolo11m_$r/test_cmu/metrics.json)"; done
