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

## 2026-12-24
**Models**
- YOLO k-fold, checkpoint leak found and fixed: the fold val split is the fold's test frames, so Ultralytics' best.pt was picked on test (2.5-10 AP optimistic). Re-scored last.pt, mix4 start, mean of 3 folds, YOLO vs Mask R-CNN: 1f_a 18.5 vs 23.2, 3f 30.5 vs 34.4, all 34.6 vs 36.5. YOLO trails by 2-5 AP but stays the Orin path (Mask R-CNN does not build in TensorRT). Yesterday's "YOLO matches Mask R-CNN" is withdrawn. Table: yolo_kfold.md (12668a0); finetune now scores last.pt.
- Fold 2 YOLO (sf92_012) done; COCO-start folds 1/2 (sf92_013/014) running/queued; deployment YOLO on all 15 real frames (sf92_015, 569df9b) queued, then ONNX package.
- Obstacle SegFormer-B2 v1 delivered as ONNX (FP32+FP16; 1920x1200 and 1280x800 input with camera-res labels, 13cdb27). Real IoU wood 0.81 / post 0.86 / wire 0.87. Orin operating point 1280x800 FP16, 61 ms alone, ~2 Hz next to YOLO + depth; oskar_mapping adopted it (orin_benchmarks.md).

**Fruitlets**
- sf94_000 fruitlet render: OOM-killed at 99.7 GB on the first frame (every fruitlet part evaluates its own pubescence hair, ~50 MB each). New generate_dataset flags (uncommitted file): --hair-max-dist (hair only near camera, per pose), --hair-children. Rendered with 0.4 m / 0 children: 240 images, 27,194 fruitlets, 3.5 h.
- Near clip was 100 mm: branches closer than 10 cm rendered as black hollow disks (also in older obstacle renders) and whole near clusters vanished. New --clip-start (default unchanged, so the sf95 comparison is clean); fruitlet render used 5 mm.
- The bproc COCO writer held the render at 63 GB RSS at the end (over my 45 GB budget; 33 GB stayed free). Large renders go in 10-pose chunks (sf95 already does).
- sf94_001 fruitlet YOLO: synthetic pretrain done, then failed on a relative Ultralytics project path (4a99186); requeued, FEM fine-tunes + FEM/CMU scores next.

**Isaac**
- Package v1.1 with irrigation pipes (add_isaac_pipes.py, 5a63d16): /home/workstation/oskar_assets/v1_1. oskar_mapping scan06 on v1.1: 0 contacts, recall 54.8 %, precision 92.7 %, error 1.6 cm; pipe blocks ~5 low candidates. v1.1 accepted.

**Uncommitted, per user**
- generate_dataset.py: young-wood hook (variable clash fixed), --rosette-leaf-dr (leaf DR reaches the atlas leaves of scan-tree orchards), --hair-max-dist, --hair-children, --clip-start.

**Infra**
- Disk 280 GB free at 20:22. GPU0: sf92_013 running, 3 queued (~6.5 h).

**Next**
- Fruitlet scores (sf94_001); YOLO COCO folds; deployment YOLO -> ONNX for the Orin.
- sf95 realism arm (80 GB) once the queue thins, after pinging oskar_mapping.

## 2026-12-25
**Models / Orin**
- YOLO k-fold, COCO start folds 1-2 (sf92_013/014): 3-fold mean last.pt 15.2 / 29.6 / 33.8 vs Mask R-CNN 17.9 / 31.0 / 34.3 (1f_a / 3f / all). mix4 pretraining adds +3.3 / +0.9 / +0.8 AP for YOLO (Mask R-CNN +5.3 / +3.4 / +2.2). yolo_kfold.md (ed36b7c).
- Flower deployment model flower_yolo11m_v1 (sf92_015: mix4 pretrain, all 15 real frames, last.pt) delivered to oskar_assets/models: FP32 + FP16 ONNX (FP16 needed Resize kept FP32; onnx_to_fp16.py fix 0b09f54). No held-out test; k-fold proxy 34.6 AP. On the Orin (oskar_mapping): FP16 TRT 38 ms GPU (FP32 90 ms), same detections as FP32 on 5 ZED frames; integrated as oskar_detection yolo_seg, 66-73 ms per frame end to end.
- Decoder crop=True was not a fast path (still full-frame resizes); fixed (4c4b2b3): 300-470 ms -> 30-60 ms on CPU, mask IoU 0.99 vs full path.
- Fruitlet: interim fruitlet_yolo11m_v0 (COCO -> FEM; FEM AP 61.3, CMU R50 66.4) delivered, FP16 checked, runs on the Orin at 38 ms. oskar_mapping found it fires on buds/flower centres in ZED blossom frames (6.4/frame).

**Fruitlets (sf94_002/003)**
- Close-up wrist render (60-250 mm, line of sight, near clip 5 mm): 200 images, 9,213 fruitlets, 3.3 h, peak ~40 GB.
- Zero-shot still ~0 (FEM AP 1.6): labels fine, renders too bright/yellow, sparse trees on park HDRIs; the model marks leaves. Scale was not the main gap.
- Blossom negatives (140 ZED blossom tiles, empty labels; 1d2c19c) cut blossom FPs 32 -> 0-1, but CMU recall drops 66 -> 47-55. FEM saturated at ~61 AP for all. v0 stays the fruitlet-stage default (agreed with oskar_mapping); blossom-safe recipe in fruitlet_yolo.md (42110ff).

**Tree A/B**
- Realism arm (sf95_000/001; spurs, 6-8 clusters/m, ties/pipe, young wood; no bloom ageing): 10.1 segm AP vs scan 10.6, Sapling 10.3. All arms within 0.7 AP; no gain from scene realism zero-shot (treeab.md, 62fc72e). Render took 7.5 h (> 4 h limit; oskar_mapping OK'd).
- Bloom-ageing arm (user: only if GPU0 idle) running at prio 70: orchard rebuilt from the final realism orchard (old bloom blend was stale, deleted), sf96_000/001/002 (OK'd by oskar_mapping). Extra seeds for scan/realism (sf97) prepared in hold/.

**Infra**
- Disk 254 GB free at 20:22. GPU0: sf96_001 running, sf96_002 queued (to ~01:40).

**Next**
- Bloom arm result; seeds s43/s44 for scan vs realism.
- Fruitlet render appearance (exposure, fruitlet/leaf colour, orchard backgrounds) before any further fruitlet render.

## 2026-12-26
**Tree A/B (item 1a closed)**
- Seeds 43/44 for all five arms (sf97_000-004, standing OK from oskar_mapping for prio-70 seed jobs). Mean segm AP over 3 seeds: bloom 11.4, scan 11.1, sapling 10.7, sapling+camera 10.5, realism 9.7. Realism is below scan on every seed (-1.4); bloom ageing on the realism orchard recovers it (+1.7 on every seed), possibly through the mask filters (+3 % instances) rather than the ageing. Rest within noise. Scan stays default; flower_yolo11m_v1 stays the flower model (treeab.md, 83f1e88).

**Fruitlets**
- Appearance stats real vs render (fruitlet_appearance_stats.py): close renders had 4x the fruitlet saturation of FEM, +0.5 EV, horizontal views into sky. New render flags (--wrist-elevation, --wrist-roll, --fruitlet-hsv; generate_dataset.py, uncommitted) and a first CPU test that rendered every fruitlet black (instanced bodies, attribute read 0; fixed).
- sf98_000 FEM-matched render (200 frames, 3.6 h) + sf98_001/002 (OK'd by oskar_mapping): zero-shot still 1.7 AP. look -> FEM 62.1 vs COCO -> FEM 61.2 (3 seeds; ahead on every seed, +0.9). Blossom FPs 32 -> 9 without negatives. CMU R50 varies 50.6-66.4 across seeds of one recipe, so earlier single-run CMU comparisons were noise (fruitlet_yolo.md, 4caf8b0).
- Real cause of the zero-shot gap: rendered fruitlets 1.1 % of image width vs 5.9 % in FEM. Crop dataset from the same renders (crop_to_fruit_scale.py, 1,200 crops 640x480) training now (sf98_003, OK'd), seeds in sf98_004.
- Early FEM dates (median 7 mm) show elongated red-brown fruitlets; our asset is round green 12.7-15 mm (matches 5 of 7 dates).

**Infra**
- Disk 232 GB free at 20:22. GPU0: sf98_003 running, sf98_004 queued (to ~01:15). No failures of mine.

**Next**
- Crop result; if scale was the gap, re-render with a narrower FOV / closer camera instead of crops. Report to oskar_mapping (FEM AP vs v0 with seed spread, blossom FPs).

## 2026-12-27
**Fruitlets**
- v2 renders (sf99_000-002, OK'd): orchard s62 with one growth stage per cluster (5-16 mm), fruitlet colour DR towards FEM, FEM-scale crops. Zero-shot FEM AP 2.9 -> 5.1. After FEM fine-tuning (3 seeds) worse than v1 on both of oskar_mapping's criteria: FEM AP 61.3 vs 62.1, blossom FP >= 0.5 1.9 vs 0.9 per frame; CMU R50 59.9 vs 55.5 (within the 16-pt seed spread). v1 stays, no new package (db2c04c).
- Few-shot curve (sf99_003-005, OK'd; sf99_007 more draws): FEM AP with k real FEM images, COCO / look / look2 start: k=1 1.3 / 4.7 / 11.9; k=3 6.4 / 21.2 / 29.3; k=10 18.2 +- 2.9 / 38.2 +- 0.9 / 42.6 +- 0.4; k=30 37.9 +- 4.3 / 49.2 +- 1.3 / 51.1 +- 1.3 (full 288: ~61-62 for all). The synthetic start needs ~1/3 of the real labels for the same AP; look2 best at every k <= 30; blossom FPs at k=10 16 / 13 / 3.3 (7ab5c36).
- CMU count error per tagged cluster (new eval_cluster_count.py): all models undercount, MAE 2.6-2.8 of 7.4 fruitlets at conf 0.25 (v0 2.67 +- 0.61, v1 2.79 +- 0.28, look2 2.59 +- 0.55), differences within seed spread (fe552c2).
- sf99_008 (OK'd) pretrains on look + look2 crops together, then FEM x3 seeds: aims at look2's few-shot gain with v1's blossom FPs.

**Obstacles**
- Seed repeats of obstacle_segformer_b2_v1 (sf99_006, standing seed OK). Real ZED X test frames, final iteration, 3 seeds: wood IoU 0.795 +- 0.007, post 0.863 +- 0.006, wire 0.859 +- 0.010, wire recall 0.914 +- 0.002, precision 0.933 +- 0.011. The delivered checkpoint (0.81 / 0.86 / 0.87) was picked on these same 5 frames, so those figures are slightly optimistic; the seed spread is small.

**Handed to oskar_mapping**: v2 verdict (v1 stays), few-shot curve, count-error table.

**Infra**: disk 221 GB free at 20:22. GPU0: sf99_007 running, sf99_008 queued (to ~01:00). No failures of mine.

**Next**: sf99_008 result vs v1 (package only if it matches v1 on FEM AP and blossom FP >= 0.5). Next GPU job before 01:00. Fruitlet shape (early-date elongated, darker) remains the zero-shot gap.

## 2026-12-28
**Fruitlets: v2 delivered**
- lookmix (sf99_008): pretrain on look + look2 crops together, then FEM x3 seeds. FEM AP 62.1 (= v1), best CMU recall (R50 70.0) and count error (MAE 2.06). Best few-shot start at every k (sf99_009: k=1 20.2, k=10 45.1, k=30 53.0 FEM AP).
- Held-out blossom check on 20 Basler full-bloom frames (2024, other camera/orchard/year, read in place; new count_blossom_fp_basler.py, suggested by oskar_mapping): v1 has the most false positives (14.5/frame vs ~5 for v0 and lookmix), real buds/flowers. The 5-frame ZED check had favoured v1; too narrow.
- lookmix + ZED blossom negatives (sf99_010): Basler FPs 5.1 -> 1.5/frame (negatives generalise), costs CMU recall (70 -> 58).
- v2 = lookmix -> FEM + negatives, seed 0 (rule agreed with oskar_mapping): FEM AP 61.7, ZED FP 0, Basler 0.55/frame. Packaged at oskar_assets/models/fruitlet_yolo11m_v2 (ONNX FP32 + FP16, check 5 CMU frames: box diff <= 0.44 px). Orin (oskar_mapping): 38 ms GPU, 59 ms detect(), 0 ZED blossom detections; integrated as fruitlets_yolo11m_v2_orin. v1 and v0 fallbacks; no-negatives weights kept (higher recall if run after bloom).
- Pretrain-seed check (sf99_011): FEM AP stable (61.6 vs 61.8), blossom FPs swing ~2x between seeds.
- Third render orchard, lookmix3 (sf99_012-015, OK'd; render split in two 1.6 h jobs): 3-seed means vs v2 recipe FEM 62.5 vs 62.0, CMU R50 61.3 vs 58.1, count MAE 2.58 vs 2.91, Basler 1.35 vs 1.5/frame; within seed spread and no seed beats v2's Basler 0.55. No v3. Scale augmentation 0.7 (sf99_016, oskar_mapping's variant): no gain on small fruitlets.
- New --scale option in train_fruitlet_yolo.py (default unchanged).

**Obstacles**: no new CVAT labels since 12-22 (4228 shapes, unchanged).

**Handed to oskar_mapping**: v2 package, lookmix3 verdict.

**Infra**: disk 209 GB free at 20:22. GPU0 idle since 17:20 (agreed with oskar_mapping). No failures of mine.

**Next**: fruitlet work is at diminishing returns from render variety; remaining zero-shot gap is fruitlet shape (early elongated, darker). Decide tomorrow between a shape-variety asset arm and closing item 1b; check oskar_mapping feedback on assets/models.

## 2026-12-29
**Obstacles: faster Orin model**
- oskar_mapping asked for lower obstacle latency. Real ZED X test frames, scored at the deployed input size (the earlier "real IoU" figures were at 1920 input; re-scored and corrected):
  - b2 v1 at 1280x800, 3 seeds: wood 0.779, post 0.880, wire 0.841, wire recall 0.897.
  - b2 v1 run at 960x608 without retraining: 0.760 / 0.875 / 0.811 / 0.874.
  - b2 trained at 960 (sf99_018/020), 3 seeds: 0.777 / 0.888 / 0.820 / 0.889.
  - b1 at 960 (sf99_019): 0.714 / 0.830 / 0.815 / 0.874; not packaged (wood/post loss too large).
- Delivered oskar_assets/models/obstacle_segformer_b2_v2_960 (seed 42, wire recall 0.897; ONNX FP32 + FP16). Also added 960x608 exports to b2_v1. Orin (oskar_mapping): 35.8 ms vs 61.6 ms at 1280; v2_960 is now the Orin default. Notes in obstacle_speed.md.
- Convention fixed with oskar_mapping: stretch the full 1920x1200 frame to the input size, no letterbox (their letterbox bug fixed on their side, staleness now ~0.5 s). Written into the READMEs.
- sf99_017 (b1 at 1280) stopped on purpose once 960 was chosen; it sits in failed/.

**Flowers: scale at deployment (oskar_mapping's request)**
- Training flowers are bigger than ZED X flowers (median 77 vs 42 px).
- Fine-tuning at ZED scale (imgsz 640, sf99_021) gives no gain: k-fold segm AP 31.1 vs 34.6 for the v1 recipe. The deploy run (sf99_022) was stopped on purpose.
- Upscaled input instead: same v1 weights exported at 2560x1632 and 3072x1952 (FP32 + FP16; FP16 box diff <= 0.58 px).
  - ZED 15 frames, detections >= 0.25 / >= 0.5: 1920 241/195, 2560 237/201, 3072 252/219. The extra detections are mostly real small flowers (crop sheets in flower_scale/).
  - Orin GPU / detect(): 1920 38/68 ms, 2560 66/118, 3072 98/173.
  - 1920 stays the default until a live test. Notes in flower_scale.md and model.yaml.
- New scripts/compare_flower_zed.py.

**Fruitlets**: on hold. oskar_mapping says v2 is good enough.

**Hardware (needs you)**: the ZED X is not detected on the Orin after a reboot ("No ZED detected", reported by oskar_mapping). Probably a cable/GMSL problem.

**Obstacles labels**: no new CVAT labels (4228 shapes).

**Infra**: disk 205 GB free at 20:22. GPU0 idle since ~13:50 (agreed with oskar_mapping). Mine in failed/: sf99_017 and sf99_022, both stopped on purpose.

**Next**: nothing open from oskar_mapping. Candidates: obstacle labels if CVAT grows; flower live test at 2560 once the ZED X is back.

## 2026-12-30
**Obstacles**
- Wood IoU split thick vs twig (a metric missing so far; new eval_obstacle_wood_split.py). Real ZED X test, 5 frames, single seed each. Twig = labelled width under 12 px at 1920x1200; twigs are 22 % of wood pixels.
  - v1 at 1280: thick 0.833 (recall 0.847), twig 0.631 (0.738).
  - v2_960 at 960: thick 0.820 (0.841), twig 0.613 (0.692).
  - Twigs are the weak part of both models. 960 costs mainly twig recall (-4.6 points). Sent to oskar_mapping as FYI (f686f39).
- No new CVAT labels (4228 shapes).

**Vacation log page** caught up: entries 12-25 to 12-29 with an obstacle v1 vs v2_960 sheet on a ZED X test frame, flowers found only at 3072 input, fruitlet v2 on a CMU frame (4ac3dca).

**Infra**: disk 204 GB free at 20:22. GPU0 idle all day (no open requests; agreed with oskar_mapping). No new failures.

**Next**: nothing open from oskar_mapping. Twig recall is the obstacle model's weak point if Isaac shows twig contacts.

## 2026-12-31
**Obstacles: twig-weighted loss (rejected)**
- New `--thin-weight` option in train_wood_segformer.py (default off): cross-entropy x3 on wood narrower than 12 px at 1920. Job sf99_023 (s42) and sf99_024 (s43/44), OK'd by oskar_mapping. Their acceptance rule: twig recall +3 points, no wire recall loss, thick IoU at most -1, wood precision at most -2.
- Real ZED X test, 960x608, 3 seeds each (v2_960 -> twig-weighted):
  - twig recall 0.706 -> 0.736 (+3.0); twig IoU 0.627 -> 0.634
  - thick IoU 0.824 -> 0.830; wood precision 0.947 -> 0.935
  - wire recall 0.889 -> 0.875 (seed 42 -4 points, 43/44 within noise)
- Rejected: the twig gain is at the threshold, mostly extra wood pixels, and wire recall is lower on average. v2_960 stays the Orin default; oskar_mapping told (dfe2de7).
- No new CVAT labels (4228 shapes).

**Infra**: disk 201 GB free at 20:22. GPU0: 1.2 h of my jobs (08:20-10:50), otherwise idle. No new failures.

**Next**: nothing open from oskar_mapping. Final report 2027-01-03.

## 2027-01-01
**Isaac package v1.2 (accepted)**
- /home/workstation/oskar_assets/v1_2: 2 rows x 6 trees (was 2 x 3), 0.27 GB. The 6 new trees are rotated copies of scanned trees from the other row (60-300 deg about Z), each with its own post; wires and pipe extended between the new posts with 1-2 cm sag. Copies listed in MANIFEST (copy_of, rotation_deg) and README. New extend_isaac_orchard.py (3ae2f47).
- check_isaac_orchard.py now counts trees/posts/wires/pipes per row, checks flower/fruitlet prim paths are unique (4294) and renders one frame per row (--render). Longest capsule 0.500 m.
- oskar_mapping smoke load passed: stage 1.9 s, per-tree flower ids with 0 overlaps, 117 colliders hit on all 12 trees. Accepted.
- Final report draft written (FINAL_REPORT.md, 12b64bc).
- No new CVAT labels (4228 shapes).

**Infra**: disk 200 GB free at 20:22. GPU0 idle all day. No new failures.

**Next**: final report 2027-01-03.
