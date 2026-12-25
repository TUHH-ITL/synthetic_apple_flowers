# YOLO11m-seg vs Mask R-CNN on the flower k-fold

Segmentation AP on each fold's real_test_interior (pycocotools, max 100 detections).
YOLO: scripts/train_yolo_seg.py, 1024 px, 1 h cap per fine-tune (sf92_010/011/012).
Mask R-CNN: results/real_kfold/fold{f}_{start}_train_{subset} (seed 42), model_final.pth.

## Checkpoint selection leak

The YOLO fold datasets (data/processed/yolo/fold{f}_train_*.yaml) use the fold's test frames
as their val split, and Ultralytics keeps the checkpoint with the best val fitness (best.pt).
best.pt was therefore picked on the test set. Mask R-CNN is scored with its final weights.
Re-scoring YOLO's last.pt (2026-12-24, CPU) gives the fair numbers; best.pt is 2.5-10 AP
optimistic. train_yolo_seg.py finetune now scores last.pt.

## mix4 start (pretrain on mix4 synthetic, fine-tune on real)

| fold | subset | YOLO best.pt (leaky) | YOLO last.pt | Mask R-CNN |
|---|---|---|---|---|
| 0 | 1f_a | 23.9 | 13.8 | 20.5 |
| 0 | 3f | 31.6 | 24.7 | 30.7 |
| 0 | all | 33.5 | 29.4 | 34.0 |
| 1 | 1f_a | 37.7 | 34.3 | 37.9 |
| 1 | 3f | 41.3 | 36.8 | 39.6 |
| 1 | all | 42.9 | 40.4 | 41.2 |
| 2 | 1f_a | 10.7 | 7.4 | 11.1 |
| 2 | 3f | 34.3 | 30.1 | 32.8 |
| 2 | all | 36.9 | 34.1 | 34.2 |
| mean | 1f_a | 24.1 | 18.5 | 23.2 |
| mean | 3f | 35.7 | 30.5 | 34.4 |
| mean | all | 37.8 | 34.6 | 36.5 |

## COCO start (sf92_012/013/014; folds 1-2 scored on last.pt directly)

| fold | subset | YOLO last.pt | Mask R-CNN |
|---|---|---|---|
| 0 | 1f_a | 9.5 | 13.6 |
| 0 | 3f | 23.4 | 28.2 |
| 0 | all | 28.7 | 32.2 |
| 1 | 1f_a | 31.5 | 31.6 |
| 1 | 3f | 35.9 | 34.3 |
| 1 | all | 39.4 | 38.1 |
| 2 | 1f_a | 4.6 | 8.4 |
| 2 | 3f | 29.5 | 30.5 |
| 2 | all | 33.4 | 32.6 |
| mean | 1f_a | 15.2 | 17.9 |
| mean | 3f | 29.6 | 31.0 |
| mean | all | 33.8 | 34.3 |

## Reading

- Fairly scored, YOLO11m-seg trails Mask R-CNN by about 2 AP with all real fields, 4 AP with
  three fields and 5 AP with one field. It stays the Orin path because Mask R-CNN does not
  build in TensorRT (data-dependent ROI shapes).
- mix4 pretraining helps YOLO as it helps Mask R-CNN. 3-fold mean, last.pt, mix4 minus COCO
  start: +3.3 / +0.9 / +0.8 AP (1f_a / 3f / all); Mask R-CNN +5.3 / +3.4 / +2.2.
- From COCO, YOLO is within 0.5-3 AP of Mask R-CNN; Mask R-CNN draws more from mix4.
- The gap is largest with little real data, where the 1 h fine-tune (100 epochs) likely
  overfits; an epoch count picked on held-out train frames, not on test, is the fair way to
  close it.
