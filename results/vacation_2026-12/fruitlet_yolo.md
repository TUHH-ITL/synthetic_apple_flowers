# Fruitlet YOLO11m-seg (sf94_001, 2026-12-24)

Segm metrics (pycocotools). FEM: real RealSense 640x480 test split, SAM 3 masks from the oriented
boxes. CMU: 132 labelled 1440x1080 frames, masks not exhaustive, so read recall (AR100/R50), not AP.
Synthetic: results/fruitlet/ds_wrist_s61 (240 wrist renders, 27,194 fruitlets, median 119 px area).

| model | FEM AP | FEM AP50 | FEM R50 | CMU AR100 | CMU R50 |
|---|---|---|---|---|---|
| synthetic only (zero-shot) | 2.1 | 3.4 | 10.0 | 1.0 | 3.4 |
| synthetic -> FEM fine-tune | 60.5 | 81.7 | 86.9 | 31.2 | 57.6 |
| COCO -> FEM fine-tune | 61.3 | 85.5 | 91.4 | 35.7 | 66.4 |

Synthetic pretraining does not help yet: it is level on FEM and costs 9 points of CMU recall.
Zero-shot transfer is near zero (as for the flower YOLO). Likely gap: synthetic fruitlets are
small and distant (wrist camera 0.25-1 m, 1920x1200), FEM fruitlets are close-ups at 640x480.

## Close-up renders and blossom negatives (sf94_002/003, 2026-12-25)

sf94_002: 200 close-up wrist renders (60-250 mm, aimed at a fruitlet with line of sight, near clip 5 mm),
9,213 fruitlets. Negatives: 140 ZED X blossom tiles (640x480, native scale, April 2026, no fruitlets) added
to FEM train with empty labels (scripts/build_fruitlet_negatives.py). Blossom FP: detections on the 5 ZED
obstacle test frames (full bloom, no fruitlets), native resolution (scripts/count_blossom_fp.py).

| model | FEM AP | FEM AP50 | FEM R50 | CMU AP | CMU AR100 | CMU R50 | blossom FP conf>=0.25 | >=0.5 |
|---|---|---|---|---|---|---|---|---|
| close-up synthetic only (zero-shot) | 1.6 | 2.6 | 7.1 | 0.0 | 1.0 | 2.5 | | |
| COCO -> FEM (v0, delivered) | 61.3 | 85.5 | 91.4 | 10.8 | 35.7 | 66.4 | 32 | 19 |
| close-up -> FEM | 61.1 | 81.5 | 87.0 | 9.2 | 28.2 | 52.5 | 4 | 3 |
| close-up -> FEM + negatives | 61.3 | 84.3 | 89.1 | 8.5 | 29.1 | 54.8 | 1 | 0 |
| COCO -> FEM + negatives | 61.4 | 82.7 | 87.0 | 7.3 | 25.7 | 47.2 | 0 | 0 |

- Close-up renders still do not transfer zero-shot. The labels are right (masks on fruitlets only); the
  renders are not: often overexposed, yellow-green fruitlets and translucent leaves, sparse young trees on
  park HDRIs. On FEM the zero-shot model marks leaves (close_zeroshot_fem.jpg, close_render_gt.jpg).
- FEM is saturated at ~61 AP for every start; FEM alone does not separate the models.
- Blossom negatives remove the blossom false positives (32 -> 0-1), and so does the synthetic start on
  its own (32 -> 4): the renders contain flowers-free scenes with buds and leaves as background.
- Both cost recall on CMU, the second real camera (R50 66.4 -> 47-55). CMU frames are field scenes
  with late flowers and buds next to fruitlets, so a model taught "pink/white bud = background" also drops
  some real fruitlets there. That is the trade-off: v0 for recall, close-up + negatives for precision.
- Recommendation: keep v0 as the fruitlet-stage default (the fruitlet model runs after bloom, when buds
  and open flowers are rare); close-up -> FEM + negatives is the blossom-safe alternative if the fruitlet
  model has to run during bloom.
