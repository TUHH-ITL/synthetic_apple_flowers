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

**Update 22:25**
- Obstacle pipeline done: CVAT shapes dumped (scripts/dump_cvat_shapes.py), 4-class masks built (zedx train 10 / test 5, basler 20), SegFormer trainer `--classes obstacle` with per-class IoU, ONNX export uint8 labels. Generator writes `obstacle_masks/` (post/wire/tree). Render sf93_000 + SegFormer-B2 training sf93_001 queued after tree A/B.
- Wire heights: ZED X monocular depth not metric (2 posts usable), kept 1.60/1.90 m, added ±0.08 m jitter per row/wire.
- Leaf rosettes avoid wood (BVH test, stalk clearance 0.2): test 2594 redraws, 835 placed / 66 dropped.
- Isaac USD exporter to spec v1 (wood_trunk/thick/twig semantics, post box colliders, wire capsules ≤0.5 m, MANIFEST/README, check script). 2-tree test: check OK, 0.12 GB, re-import render OK (visuals/2026-12-22/usd_test_reimport.jpg). Commits 610891f, 61ea2de.
- 6-tree scan orchard (seed 51) building on CPU (feeds USD package v1 and obstacle render). Disk 339 GB free.

## 2026-12-23 (user leaving, reachable until evening)
**Models**
- Tree A/B (Mask R-CNN, real_test_interior segm AP): sapling 10.3, sapling+cam 9.9, scan trees 10.6. Differences under 1 AP = within noise; scan trees kept as default.
- YOLO11m-seg zero-shot from mix4 synthetic: 0.4 / 0.4 / 1.2 AP on folds 0-2 (Mask R-CNN mix4: 15.5 / 22.3 / 14.5). YOLO does not transfer zero-shot, but mix4 pretraining helps its real fine-tune.
- YOLO fold 0 fine-tune (sf92_010), segm AP, YOLO vs Mask R-CNN: mix4 start 1f_a 23.9 vs 20.5, 3f 31.6 vs 30.7, all 33.5 vs 34.0; COCO start 11.8/28.0/32.0 vs 13.6/28.2/32.2. YOLO matches Mask R-CNN and is the Orin path.
- sf92_010 took 6.0 h (> 4 h rule): folds 1/2 split into mix4 jobs (sf92_011/012) and COCO jobs (sf92_013/014), ~3 h each.
- Obstacle render sf93_000 done (120 tiles; wood 6.9 %, post 6.2 %, wire 0.29 % of pixels). SegFormer-B2 sf93_001 OOM at batch 4 full-res; requeued batch 2, 24k iters.

**Scene realism (from labelled real frames + reference images)**
- Fruiting spurs with bourse under every cluster; fruitlet stalks from spur point (bf8e7a9, e7738ab, 820ee60).
- Trellis: wires wrapped around posts, yellow trunk-post ties, irrigation pipe at 0.35-0.6 m (75 % of rows), posts against trunk (3969b9b, 68ee2e4).
- Fruitlet foliage: grown spur leaves + leafy bourse shoot (4f7f85a). Fruitlet orchard rebuilt; render sf94_000 queued.
- Cluster density per metre of spur wood, SCAN_CLUSTERS_PER_M (5ea0d0b); per-tree bud share, SCAN_BUD_SHARE (e7d77ce, test 11 % vs 39 % buds).
- Young wood reddish tint (src/wood_age.py, 770d24d); hook `--young-wood` in generate_dataset.py stays uncommitted per user.
- Bloom ageing (browned petals/anthers, petal fall; 43d0fa3) kept OUT of the realism arm: real val has no aged flowers (user). Optional separate arm, only if GPU idle.
- Realism orchard built (results/realism/orchard_realism.blend, 154 clusters, 6-8/m); render+train sf95_000/001 on hold until queue thins (80 GB RAM, ping oskar_mapping first).

**Isaac / Orin**
- Irrigation pipes exported to trellis.usdc as capsule colliders, class `pipe` (a9e0394); matches oskar_mapping's obstacle pattern.
- YOLO-seg ONNX packager + NumPy pre/post-processing for Orin (53476c9, 9778e88). Fruitlet YOLO trainer on FEM split, CMU scoring (548ae3b, c5ddbca); SAM 3 masks for FEM fruitlets (adc563c).

**Infra**
- Disk 297 GB free at 20:22. GPU0 queue 7 jobs (> 6 h).

**Next**
- sf93_001 SegFormer obstacle metrics + ONNX; sf94 fruitlet render/train; YOLO folds 1/2 then package best model.
- sf95 realism arm vs scan arm (needs ≥ 1 AP to be clear of noise).
