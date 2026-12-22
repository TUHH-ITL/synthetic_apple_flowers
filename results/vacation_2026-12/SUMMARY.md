# Vacation 2026-12 — daily summary (synthetic_flowers agent)

Brief: PROMPTS.md (first block) + INPUTS.md. Visuals per day in `visuals/<date>/` (captions.txt).

## 2026-12-22 (pre-vacation, user reachable)

**Decisions / inputs**
- User answers recorded in INPUTS.md; both prompts approved (PROMPTS.md).
- Label convention: only visible post/wire parts, first row only (far rows auto-ignored by depth), ZED X first. 15 ZED X frames hand-labelled (test: 20, 22, 27, 34, 36).
- YOLO-seg (AGPL, internal research) and MMDetection (RTMDet-Ins) approved, separate venvs.

**Orin deployment (TensorRT 11.4, measured by oskar_mapping)** — see orin_benchmarks.md
- SegFormer-B2 FP16 1920x1200: 145.9 ms (fits 500 ms obstacle budget). Chosen obstacle model.
- Mask R-CNN: TensorRT build fails (data-dependent ROI shapes). Instance path is now YOLO-seg / RTMDet-Ins.
- YOLO11m-seg FP16 1920x1216: 39.9 ms; YOLO26m-seg FP16: 52.5 ms (budget 250 ms).
- FP16 conversion done on Orin (ModelOpt); I deliver FP32 ONNX opset 17.

**Data / models**
- Tree A/B scan render (sf91_001) done: 1606 train tiles, 26849 instances. Trainings sf91_002/003/004 queued.
- YOLO conversion of mix4 + k-fold datasets (data/processed/yolo); YOLO11m mix4 pretrain + 3 fold finetunes queued (sf92_000/010/011/012).

**Posts and wires (scripts/add_trellis.py)**
- One rectangular rough_wood post (Poly Haven, CC0) per tree at median tree height; 2 wires of 4 mm at 1.60/1.90 m with sag; dark coated steel, 25% galvanised.
- Fixed after user feedback: uses scanned (AppleQSM) trees, texture scaled uniformly (no stretch).
- Visual: visuals/2026-12-22/trellis_v1_scan_trees.jpg

**Infra**
- Disk: freed ~30 GB (deleted_files.log); 342 GB free at 20:22.
- Branch vacation-2026-12 pushed.

**Next**
- 4-class obstacle masks (wood/post/wire/ignore) + SegFormer-B2 full-res training.
- Post/wire classes in dataset generator masks; wire-height check from ZED X depth; leaf/branch collision.
- Isaac USD package v1 for oskar_mapping.
