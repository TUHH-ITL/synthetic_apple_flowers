# Orin TensorRT 11.4 benchmarks (AGX Orin 64 GB, MAXN, JetPack 7.2.2, trtexec, 200 iterations; run by oskar_mapping)

| Date | Model | Precision | Input | Build | Mean latency | Peak host memory |
|---|---|---|---|---|---|---|
| 2026-12-22 | SegFormer-B2 | FP32 (TF32) | 960x600 | OK | 71.1 ms | 3.0 GB |
| 2026-12-22 | SegFormer-B2 | FP32 (TF32) | 1920x1200 | OK | 443 ms | 6.8 GB |
| 2026-12-22 | SegFormer-B2 | FP16 | 960x600 | OK | 33.9 ms | 4.3 GB |
| 2026-12-22 | SegFormer-B2 | FP16 | 1920x1200 | OK | 145.9 ms | 6.2 GB |
| 2026-12-22 | Mask R-CNN R50-FPN (Detectron2 traced) | FP32 | 1024x1024 | FAIL: roi_heads/box_pooler, data-dependent shapes (Equal/NonZero/Scatter) not allowed inside a subgraph | - | - |
| 2026-12-22 | YOLO11m-seg (COCO weights, no NMS in graph) | FP32 (TF32) | 1920x1216 | OK | 89.8 ms | 6.4 GB |
| 2026-12-22 | YOLO26m-seg (COCO weights, no NMS in graph) | FP32 (TF32) | 1920x1216 | OK | 100.5 ms | 4.8 GB |
| 2026-12-22 | YOLO11m-seg (COCO weights) | FP16 (ModelOpt autocast, on the Orin) | 1920x1216 | OK | 39.9 ms | 2.5 GB |
| 2026-12-22 | YOLO26m-seg (COCO weights) | FP16 (ModelOpt autocast, on the Orin) | 1920x1216 | OK | 52.5 ms (43-58) | 2.5 GB |
| 2026-12-24 | Obstacle SegFormer-B2 v1 (trained, 4 labels, uint8 out) | FP32 | 1920x1200 | OK | 447 ms | - |
| 2026-12-24 | Obstacle SegFormer-B2 v1 (trained, 4 labels, uint8 out) | FP16 (onnx_to_fp16.py, strongly typed) | 1920x1200 | OK | 147 ms (146.6-148.1) | 6.2 GB |
| 2026-12-24 | Obstacle SegFormer-B2 v1, 1280x800 input, labels 1920x1200 | FP16 | 1280x800 | OK | 61.1 ms | - |

Budgets (2026-12-22, revised): flowers/fruitlets <= 25 mm / scan speed (250 ms at 0.1 m/s); obstacles <= 500 ms at 2-3 Hz, accuracy first; both together <= ~70% Orin GPU time.
Obstacle model: SegFormer-B2 FP16 at 1920x1200 (146 ms) fits; keep full resolution for wire recall.

Ultralytics: always set YOLO_AUTOINSTALL=False (it installs a pip TensorRT 10.16 that shadows TRT 11.4 on the Orin). Deliver ONNX, never .engine; oskar_mapping builds engines on the Orin. Latency excludes NMS and mask assembly on the CPU.
FP16 for YOLO: deliver FP32 ONNX; oskar_mapping makes the FP16 engine on the Orin (ModelOpt). FP16 engines are about 1 GB (FP32 about 50 MB); to be rechecked with trained models.

Obstacle v1 FP16 engine on the 5 real ZED X test frames (trtexec, oskar_mapping): IoU wood 0.806, post 0.860, wire 0.866 = PyTorch numbers. Overlays: some false wood on distant treetops and grass blobs near post feet, outside arm reach.

Joint load 2026-12-24 (oskar_mapping; ZED depth + nvblox + YOLO11m-seg FP16 ~6 Hz + obstacles, MAXN):
- obstacles 1920x1200 FP16 at 2.8 Hz: GPU 79 % (over); at 1.7 Hz: 65 %, depth 18.4 Hz.
- obstacles 1280x800 FP16 at 2.3 Hz: GPU 47 %, YOLO 59 ms, obstacles 105 ms (p90 136), depth 19.4 Hz. At 5.3 Hz: 84 % (over).
Operating point: obstacle model 1280x800 FP16 at ~2 Hz (real test IoU wood 0.783, post 0.875, wire 0.844 on the Orin = PyTorch).
