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
