#!/bin/bash
# gpuq-gpu: 0
# gpuq-prio: 70
# gpuq-owner: synthetic_flowers
# gpuq-ram: 30
# gpuq-restart: no
# gpuq-after: sf99_013_fruitlet_look_render_s63_b
# gpuq-blockedby: 
# 3-orchard pretrain: look (s61) + look2 (s62) + look3 (s63) FEM-scale crops (<15 px dropped), then the v2 recipe
# (FEM + 140 ZED blossom negatives, seed 0), ZED + Basler blossom FPs, CMU count. v3 only if FEM AP within ~1 of
# v2 and Basler FP not above v2's (0.55/frame seed 0, 1.5 recipe mean).
set -e
R=/home/workstation/oskar/synthetic_apple_flowers
cd $R
export YOLO_AUTOINSTALL=False
P=/home/workstation/oskar/venvs/yolo/bin/python
DS=results/fruitlet/ds_look_s63
Y=data/processed/yolo/fruitlet_look_s63
C=data/processed/yolo/fruitlet_look3_crop15_s63
X=data/processed/yolo/fruitlet_lookmix3_crop15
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
if [ ! -d $X/labels/val ]; then
  for sp in train val; do for sub in images labels; do mkdir -p $X/$sub/$sp; done
    for src in fruitlet_look_crop15_s61:a fruitlet_look2_crop15_s62:b fruitlet_look3_crop15_s63:c; do s=data/processed/yolo/${src%%:*}; p=${src##*:}
      for f in $s/images/$sp/*; do n=$(basename $f); st=${n%.*}
        ln -sf $(readlink -f $f) $X/images/$sp/${p}_$n; ln -sf $(readlink -f $s/labels/$sp/$st.txt) $X/labels/$sp/${p}_$st.txt; done; done; done
fi
M=results/fruitlet/yolo11m_lookmix3
[ -f $M/train/weights/best.pt ] || $P scripts/train_fruitlet_yolo.py --data fruitlet_lookmix3_crop15 --model yolo11m-seg.pt --imgsz 640 --batch 16 --epochs 80 --hours 1.2 --out $M
O=results/fruitlet/yolo11m_lookmix3_femneg_s0
[ -f $O/test_cmu/metrics.json ] || $P scripts/train_fruitlet_yolo.py --data fruitlet_fem_neg --model $M/train/weights/best.pt --epochs 100 --hours 0.6 --seed 0 --out $O
$P scripts/count_blossom_fp.py $O/train/weights/best.pt $O/blossom_fp.json > /dev/null
$P scripts/eval_cluster_count.py $O/train/weights/best.pt $O/cluster_count.json --device 0 > /dev/null
$P scripts/count_blossom_fp_basler.py $O/basler_blossom_fp.json $M/train/weights/best.pt $O/train/weights/best.pt --device 0
echo "FEM $(tr -d '\n ' < $O/test_fem/metrics.json)"; echo "CMU $(tr -d '\n ' < $O/test_cmu/metrics.json)"
