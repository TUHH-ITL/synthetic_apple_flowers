# Flower model scale at deployment (2026-12-29, asked by oskar_mapping)

flower_yolo11m_v1 fine-tunes on 640 px native Basler tiles at imgsz 1024 (1.6x upscale): flowers at the model input
median 77 px (p10 27, p90 126; mix4 synthetic median 83). On the ZED at native 1920x1216 v1's detections have median
42 px (p10 18, p90 92; 15 labelled ZED X frames), so the ZED shows flowers ~1.8x smaller than training.

## Fine-tuning at the ZED scale does not help (sf99_021/022)

k-fold real test tiles (test_interior, segm AP, last.pt), mix4 pretrain -> train_all:

| fine-tune imgsz | test imgsz | fold 0 | fold 1 | fold 2 | mean |
|---|---|---|---|---|---|
| 1024 (v1 recipe) | 1024 | 33.5 | 42.9 | 36.9 | 37.7 |
| 1024 (v1 recipe) | 864 | 28.4 | 40.8 | 32.9 | 34.0 |
| 1024 (v1 recipe) | 640 | 26.2 | 38.1 | 30.5 | 31.6 |
| 640 | 640 | 25.7 | 38.1 | 29.4 | 31.1 |

The loss at small scale is not a train/test mismatch: the flowers have fewer pixels. The deploy model at 640 was
stopped (not needed).

## Upscaling the ZED input instead

Tile flower size at test imgsz X is ~48 * X / 640 px; ZED at input width W is ~42 * W / 1920 px. So ZED 1920 ~ tile
test at ~560 (below 31.6 AP), 2560 ~ ~750 (~33), 3072 ~ ~900 (~35). A rough proxy, not a ZED AP (no ZED flower labels).

v1 on the 15 ZED X frames (conf 0.25 / 0.5, box size in ZED px):

| input | det >= 0.25 | det >= 0.5 | size p10/50/90 |
|---|---|---|---|
| 1920x1216 | 241 | 195 | 18 / 42 / 92 |
| 2560x1632 | 237 | 201 | 17 / 43 / 103 |
| 3072x1952 | 252 | 219 | 18 / 43 / 102 |

Crop sheets (flower_scale/only_*.jpg; detections with no match at IoU 0.3 in the other input): at 3072 the 44
extra detections are mostly real flowers and buds (~3/4 by eye); the 41 that only 1920 finds are mostly leaves, sky,
trunks and blur (~1/3 flowers). Upscaling shifts precision more than the count; the small-flower count (< 30 px)
does not grow.

ONNX for Orin timing (oskar_assets/models/flower_yolo11m_v1/): flower_yolo11m_v1_2560x1632(_fp16).onnx and
_3072x1952(_fp16).onnx, same weights and I/O as the 1920x1216 files (Ultralytics letterbox). FP16 (onnx_to_fp16
--block Resize) vs FP32 on 3 ZED frames: same detections, box diff <= 0.58 px, score diff <= 0.009.

Orin (oskar_mapping, 773559d): GPU / detect() 1920 38 / 68 ms, 2560 66 / 118 ms, 3072 98 / 173 ms. 2560 at 5 Hz fits
the budget (~33 % GPU + ~18 % obstacles, ~200 ms latency); 3072 at 3 Hz borderline (~250 ms). 1920 stays default until
a live test. ZED X currently not detected on the Orin side ("No ZED detected" after reboot): needs the user, likely
physical.
