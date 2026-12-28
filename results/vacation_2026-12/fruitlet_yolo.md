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

## FEM-matched renders and seed spread (sf98_000-002, 2026-12-26)

Appearance check before rendering (scripts/fruitlet_appearance_stats.py, results/fruitlet/appearance_stats.json):
in the close-up renders the fruitlet pixels had median HSV saturation 130 against 35 in FEM, the frames were
~0.5 EV brighter, and the camera looked horizontally into sky/meadow, where FEM is hand-held looking down
into the canopy over soil. sf98_000 ("look", 200 renders, 14,769 fruitlets, 3.6 h): camera 100-300 mm, looking
down 25-75 deg, any roll, per-fruitlet skin saturation x0.3-0.6 / value x0.8-1.1, exposure 0..+1 EV (new
generate_dataset flags --wrist-elevation, --wrist-roll, --fruitlet-hsv; uncommitted file). Fruitlet pixel
saturation now 51 (FEM 35).

Seeds 0/1/2 of the FEM fine-tune (Ultralytics seed; seed 0 = earlier runs):

| model | FEM AP s0 / s1 / s2 | mean | CMU R50 s0 / s1 / s2 | mean | blossom FP s0 (>=0.25 / >=0.5, 5 frames) |
|---|---|---|---|---|---|
| look renders only (zero-shot) | 1.7 | | 5.5 | | 12 / 1 |
| COCO -> FEM (v0 recipe) | 61.3 / 61.9 / 60.3 | 61.2 | 66.4 / 50.6 / 56.9 | 58.0 | 32 / 19 |
| look -> FEM | 61.6 / 62.4 / 62.4 | 62.1 | 56.6 / 54.9 / 54.9 | 55.5 | 9 / 3 |

- Zero-shot still fails (1.7). Colour and view were not the main gap: rendered fruitlets are a median 1.1 %
  of the image width against 5.9 % in FEM (close-up renders 1.3 %), five times too small. Crop test running
  (sf98_003/004: 640x480 crops sized so fruitlets span 4-12 % of the width).
- look -> FEM beats COCO -> FEM on FEM on every seed (paired +0.3 / +0.5 / +2.1, mean +0.9 AP). Small, but
  the first synthetic start that is ahead on all seeds.
- CMU R50 swings 50.6-66.4 between seeds of the same recipe: v0's 66.4 was its best seed. The earlier
  reading that negatives or the synthetic start "cost CMU recall" (66.4 -> 47-55) is within this spread
  and does not hold on single runs.
- Blossom FPs drop 32 -> 9 with the look start alone, no negatives.

### Crops at FEM scale (sf98_003/004) and blossom FPs for every seed

Blossom FPs of seeds 1/2 counted afterwards on CPU (same script; 5 ZED frames, totals). Crops: 6 per look render,
640x480, centred fruitlet at 4-12 % of the width, saturation x0.4-0.8 (scripts/crop_to_fruit_scale.py).

| model | FEM AP s0 / s1 / s2 (mean) | CMU R50 (mean) | blossom FP >=0.5 s0 / s1 / s2 (per frame) | >=0.25 (per frame) |
|---|---|---|---|---|
| crop renders only (zero-shot) | 2.9 | 27.1 | | |
| COCO -> FEM (v0 recipe) | 61.3 / 61.9 / 60.3 (61.2) | 58.0 | 19 / 8 / 12 (2.6) | 32 / 10 / 25 (4.5) |
| look -> FEM | 61.6 / 62.4 / 62.4 (62.1) | 55.5 | 3 / 7 / 4 (0.9) | 9 / 8 / 10 (1.8) |
| crop -> FEM | 62.5 / 62.8 / 62.0 (62.4) | 56.9 | 10 / 5 / 19 (2.3) | 13 / 10 / 33 (3.7) |

- Matching the scale lifts zero-shot CMU recall 5.5 -> 27.1 but FEM only 1.7 -> 2.9. On FEM the crop model fires
  on small dots and misses the real fruitlets, which at these dates are dark olive, pear-shaped, with a
  prominent dried calyx crown; ours are round and grey-green. 29 % of crop labels are far fruitlets under
  15 px (2 % in FEM, where they are not labelled): crop15 test in sf98_005.
- With FEM fine-tuning, all synthetic starts sit within ~1 AP. The look start is the only one that cuts
  blossom FPs on every seed (0.9 per frame at conf >= 0.5 against 2.6 for the v0 recipe). oskar_mapping weighs
  blossom FPs at conf >= 0.5 about equal to FEM AP (each one costs an arm move), so look -> FEM is the v1
  candidate unless crop15 beats it on both.

### v2 renders: per-cluster growth stage, colour DR (sf99_000-002)

Orchard s62 with one growth stage per cluster (5-16 mm, `add_fruitlets.py --stage-per cluster`), 200 look poses
(wrist 80-200 mm, elevation 25-75 deg), fruitlet colour randomised towards FEM (saturation x0.3-0.6, value
x0.5-0.8, hue -0.10..0, sheen 0.15), exposure -0.25..+0.75. Then FEM-scale crops without instances under 15 px
(as crop15), renders-only and -> FEM, 3 seeds.

| model | FEM AP s0 / s1 / s2 (mean) | CMU R50 (mean) | blossom FP >=0.5 (per frame) | >=0.25 (per frame) |
|---|---|---|---|---|
| crop15 renders only (s61) | 2.7 | 24.3 | 12 (2.4) | 33 (6.6) |
| crop15 -> FEM (s61, s0) | 62.1 | 71.7 | 4 (0.8) | 11 (2.2) |
| look2 renders only | 5.1 | 16.3 | 3 (0.6) | 7 (1.4) |
| look2 -> FEM | 61.0 / 61.9 / 61.1 (61.3) | 59.9 | 12 / 10 / 6 (1.9) | 17 / 16 / 11 (2.9) |
| look -> FEM (v1) | 61.6 / 62.4 / 62.4 (62.1) | 55.5 | 3 / 7 / 4 (0.9) | 9 / 8 / 10 (1.8) |

- Colour DR and per-cluster stages nearly double zero-shot FEM AP (2.7-2.9 -> 5.1), still far from useful.
- After FEM fine-tuning, look2 is worse than v1 on both criteria (-0.8 AP, twice the blossom FPs at >= 0.5);
  CMU R50 +4 is within the 16-pt seed spread. v1 (look -> FEM s2) stays.

### Count error per tagged cluster (CMU, scripts/eval_cluster_count.py)

CMU labels only the tagged clusters, so each frame's cluster region is the box around its labelled fruitlets
(+15 % pad); predictions with their centre inside count. 132 frames, mean 7.4 labelled fruitlets per cluster,
imgsz 1440, CPU. Mean +- std over seeds.

| model | seeds | MAE @0.25 | bias @0.25 | within +-1 @0.25 | MAE @0.5 | bias @0.5 | within +-1 @0.5 |
|---|---|---|---|---|---|---|---|
| COCO->FEM (v0) | 3 | 2.67 +- 0.61 | -2.13 +- 1.02 | 0.39 +- 0.12 | 3.15 +- 0.76 | -2.96 +- 0.89 | 0.32 +- 0.14 |
| look->FEM (v1) | 3 | 2.79 +- 0.28 | -2.52 +- 0.34 | 0.33 +- 0.07 | 3.23 +- 0.32 | -3.09 +- 0.34 | 0.25 +- 0.07 |
| look2->FEM | 3 | 2.59 +- 0.55 | -2.20 +- 0.78 | 0.40 +- 0.10 | 3.12 +- 0.72 | -2.93 +- 0.82 | 0.29 +- 0.08 |
| crop15->FEM | 1 | 2.11 | -1.44 | 0.48 | 2.76 | -2.50 | 0.33 |

- All models undercount (bias -1.4 to -3.1 of 7.4): misses, not false positives, as CMU R50 ~55-65 % says. The
  differences are within seed spread. CMU is another camera (1440x1080 stereo, flash); FEM fine-tuning only.
- The delivered v1 (look->FEM s2) misses ~2.7 fruitlets per cluster at conf 0.25 on CMU; for thinning counts on
  the ZED, a lower threshold or a few ZED-labelled frames would matter more than the pretraining choice.

### Few-shot curve: how many real FEM images each start needs (sf99_003-005)

FEM train subsets of k images (3 random draws each, 6 at k = 1 and 3 (sf99_007), `data/processed/yolo/fruitlet_fem_k<k>_r<r>`, full FEM val),
100 epochs, same test sets. Starts: COCO, look (v1's pretrain), look2 (v2 crop pretrain). Mean +- std over draws;
blossom FPs are totals over the 5 ZED frames. Full FEM train = 288 images (~61-62 AP, sections above).

| start | k | n | FEM AP | FEM AP50 | CMU R50 | blossom FP >=0.5 | >=0.25 |
|---|---|---|---|---|---|---|---|
| coco | 1 | 6 | 1.4 +- 0.8 | 4.0 +- 2.5 | 2.9 +- 2.7 | 11.8 +- 12.0 | 29.3 +- 25.5 |
| look | 1 | 6 | 5.4 +- 2.0 | 8.8 +- 3.8 | 7.8 +- 4.6 | 1.7 +- 2.3 | 9.0 +- 11.0 |
| look2 | 1 | 6 | 12.7 +- 4.4 | 19.5 +- 7.1 | 13.9 +- 12.5 | 4.7 +- 4.6 | 7.8 +- 7.1 |
| coco | 3 | 6 | 6.5 +- 3.8 | 14.6 +- 7.3 | 11.2 +- 8.3 | 11.3 +- 11.5 | 37.0 +- 34.0 |
| look | 3 | 6 | 23.1 +- 4.7 | 33.7 +- 5.2 | 16.8 +- 12.4 | 6.8 +- 4.0 | 15.8 +- 9.0 |
| look2 | 3 | 6 | 29.1 +- 2.7 | 41.1 +- 5.1 | 22.9 +- 17.0 | 16.2 +- 22.9 | 31.8 +- 46.2 |
| coco | 10 | 3 | 18.2 +- 2.9 | 34.4 +- 3.6 | 8.0 +- 3.1 | 16.0 +- 4.4 | 32.0 +- 8.5 |
| look | 10 | 3 | 38.2 +- 0.9 | 54.8 +- 1.7 | 26.4 +- 12.6 | 13.0 +- 3.6 | 23.0 +- 2.0 |
| look2 | 10 | 3 | 42.6 +- 0.4 | 59.3 +- 0.6 | 35.3 +- 9.1 | 3.3 +- 1.5 | 7.7 +- 0.6 |
| coco | 30 | 3 | 37.9 +- 4.3 | 57.1 +- 4.9 | 27.8 +- 11.4 | 9.7 +- 3.2 | 19.3 +- 2.9 |
| look | 30 | 3 | 49.2 +- 1.3 | 66.6 +- 2.5 | 44.2 +- 3.3 | 8.7 +- 1.2 | 12.7 +- 1.5 |
| look2 | 30 | 3 | 51.1 +- 1.3 | 70.1 +- 2.8 | 43.1 +- 2.4 | 9.0 +- 2.0 | 14.7 +- 2.1 |

- The synthetic start saves most of the real labelling: with 10 FEM images, look/look2 reach 38-43 AP, which
  COCO needs ~30 images for (37.9). At 30 images the synthetic starts are at 49-51 AP vs 38 for COCO.
- look2 (per-cluster stages, colour DR, FEM-scale crops) is best at every k <= 30, clearest at k = 1-3
  (12 vs 4 and 29 vs 21 AP); with 6 draws at k <= 3 the order holds (k=1: 1.4 / 5.4 / 12.7; k=3: 6.5 / 23.1 / 29.1); blossom FPs at k <= 3 vary too much across draws to rank. With all 288 images the
  starts converge and look2 loses slightly on blossom FPs (previous section).
- Blossom FPs at conf >= 0.5 stay lower with a synthetic start at k = 10-30.
- Next: sf99_008 pretrains on look + look2 crops together, then FEM (3 seeds), to keep both gains.

### lookmix pretrain (sf99_008) and a held-out blossom FP check

lookmix: pretrain on look (s61) + look2 (s62) FEM-scale crops together (2160 crops), then FEM, 3 seeds.
Zero-shot FEM AP 5.7, CMU R50 28.9 (best synthetic-only so far).

| model | FEM AP (mean) | CMU R50 (mean) | CMU count MAE @0.25 | ZED blossom FP >=0.5 (5 frames) | Basler blossom FP >=0.5 (20 frames) |
|---|---|---|---|---|---|
| COCO -> FEM (v0) | 61.3 / 61.9 / 60.3 (61.2) | 58.0 | 2.67 +- 0.61 | 19 / 8 / 12 | 60 / 137 / 101 (5.0/frame) |
| look -> FEM (v1) | 61.6 / 62.4 / 62.4 (62.1) | 55.5 | 2.79 +- 0.28 | 3 / 7 / 4 | 358 / 260 / 252 (14.5/frame) |
| lookmix -> FEM | 61.8 / 61.8 / 62.6 (62.1) | 70.0 | 2.06 +- 0.37 | 18 / 7 / 11 | 116 / 113 / 76 (5.1/frame) |

Basler check (scripts/count_blossom_fp_basler.py, suggested by oskar_mapping): 20 full-bloom Elstar frames,
2024-04-15, Esteburg A27, sensorbox 1 Basler left/right (4608x5328, read in place, imgsz 1920), another camera,
orchard and year than the ZED check. No fruitlets exist at that date, so every detection is a false positive.
Different scale from the robot's wrist view: read as a relative ranking only.

- The two blossom checks disagree. On the 5 ZED frames v1 has the fewest FPs (0.9/frame); on the 20 Basler
  frames it has the most (14.5/frame, ~3x v0 and lookmix), on every seed. The detections are real buds and open
  flowers (pink balloon-stage buds most often, results/fruitlet/basler_blossom_fp.json).
- 5 ZED frames from one sequence were too narrow a check to pick v1 on. lookmix matches v1 on FEM AP, has the
  best CMU recall and count error, and is level with v0 on Basler blossom FPs.
- sf99_010 adds the ZED blossom negatives to lookmix; its Basler count decides whether negatives generalise or
  only fit that sequence.

### Few-shot curve from the lookmix start (sf99_009)

| start | k | n | FEM AP | FEM AP50 | CMU R50 | blossom FP >=0.5 | >=0.25 |
|---|---|---|---|---|---|---|---|
| lookmix | 1 | 3 | 20.2 +- 4.1 | 31.7 +- 7.2 | 43.9 +- 15.1 | 10.0 +- 6.6 | 32.0 +- 11.0 |
| lookmix | 3 | 3 | 33.1 +- 1.7 | 46.0 +- 0.8 | 40.9 +- 16.9 | 11.3 +- 17.1 | 14.3 +- 22.3 |
| lookmix | 10 | 3 | 45.1 +- 1.1 | 61.8 +- 2.2 | 41.7 +- 4.4 | 4.7 +- 1.5 | 9.3 +- 4.9 |
| lookmix | 30 | 3 | 53.0 +- 1.6 | 71.5 +- 2.5 | 59.4 +- 9.3 | 7.7 +- 3.2 | 12.0 +- 4.0 |

- lookmix is the best start at every k (k=1 20.2 vs look2 12.7 / look 5.4 / COCO 1.4; k=10 45.1 vs 42.6 / 38.2 /
  18.2; k=30 53.0 vs 51.1 / 49.2 / 37.9), with much higher CMU recall at small k (R50 41-59 vs 14-44).

### lookmix + blossom negatives (sf99_010) and v2

| model | FEM AP s0 / s1 / s2 (mean) | CMU R50 (mean) | CMU count MAE @0.25 (mean) | ZED FP >=0.5 | Basler FP >=0.5 (per frame) |
|---|---|---|---|---|---|
| COCO -> FEM (v0) | 61.3 / 61.9 / 60.3 (61.2) | 58.0 | 2.67 | 19 / 8 / 12 | 60 / 137 / 101 (5.0) |
| look -> FEM (v1) | 61.6 / 62.4 / 62.4 (62.1) | 55.5 | 2.79 | 3 / 7 / 4 | 358 / 260 / 252 (14.5) |
| lookmix -> FEM | 61.8 / 61.8 / 62.6 (62.1) | 70.0 | 2.06 | 18 / 7 / 11 | 116 / 113 / 76 (5.1) |
| lookmix -> FEM + negatives | 61.7 / 61.8 / 62.4 (62.0) | 62.0 / 62.1 / 50.3 (58.1) | 2.60 / 2.58 / 3.56 (2.91) | 0 / 2 / 1 | 11 / 45 / 34 (1.5) |

- The ZED negatives also cut FPs on the held-out Basler blossoms (5.1 -> 1.5 per frame, every seed below v0),
  so they generalise beyond their own sequence. They cost CMU recall (70.0 -> 58.1, back to v0's level) and
  count accuracy: the old precision/recall trade-off.
- v2 = lookmix -> FEM + negatives, seed 0 (selection rule agreed with oskar_mapping: FEM AP within ~1 of v1,
  then fewest blossom FPs with Basler weighted more, CMU recall as tiebreak). Seed 0 has the fewest FPs on both
  checks (ZED 0, Basler 0.55/frame) and the better CMU recall of the recipe (62.0). Packaged as
  /home/workstation/oskar_assets/models/fruitlet_yolo11m_v2 (same format as v1; FP16 check on 5 CMU frames:
  same detections, box diff <= 0.44 px, score diff <= 0.007). v1 and v0 stay as fallbacks.
- If counting recall matters more than blossom FPs (fruitlet model run after bloom only), lookmix -> FEM without
  negatives is the better choice (CMU R50 70, count MAE 2.06).
- Orin (oskar_mapping): v2 FP16 38 ms GPU, 59 ms detect(), 0 detections on the ZED blossom frames; integrated as fruitlets_yolo11m_v2_orin (8e509db). No v2b: thinning runs with late blossoms on the tree. The no-negatives weights (yolo11m_lookmix_fem_s*) are kept, not to be deleted.

### Pretrain-seed check (sf99_011)

lookmix pretrain repeated with seed 1 (yolo11m_lookmix_p1), then FEM seed 0 (no negatives).

| pretrain | zero-shot FEM AP | zero-shot CMU R50 | -> FEM AP | CMU R50 | count MAE @0.25 | ZED FP >=0.5 | Basler FP >=0.5 |
|---|---|---|---|---|---|---|---|
| seed 0 (sf99_008, FEM s0) | 5.7 | 28.9 | 61.8 | 70.0 (3-seed mean) | 2.06 (3-seed mean) | 18 | 116 |
| seed 1 (sf99_011, FEM s0) | 6.6 | 32.0 | 61.6 | 64.2 | 2.34 | 7 | 49 (2.5/frame) |

- FEM AP is stable across pretrain seeds (61.6 vs 61.8). The blossom FP counts swing by 2x between pretrain seeds,
  as between fine-tune seeds: single-seed FP differences under ~2x are noise.

### Third render orchard: lookmix3 (sf99_012-015)

look3 = 200 poses on a new 2-tree orchard (s63, pose seed 165, same settings as look2), 10881 instances, cropped to
FEM scale. lookmix3 = look + look2 + look3 crops, pretrain, then the v2 recipe (FEM + ZED negatives).

| model | FEM AP | CMU R50 | count MAE @0.25 (bias) | ZED FP >=0.5 | Basler FP >=0.5 (per frame) |
|---|---|---|---|---|---|
| lookmix3 renders only | 6.9 | 31.0 | - | - | 20 (1.0) |
| lookmix renders only | 5.7 | 28.9 | - | 21 | - |
| lookmix3 -> FEM + neg, s0 | 62.7 | 69.7 | 1.98 (-0.84) | 2 | 36 (1.8) |
| v2 = lookmix -> FEM + neg, s0 | 61.7 | 62.0 | 2.60 | 0 | 11 (0.55) |
| v2 recipe, 3-seed mean | 62.0 | 58.1 | 2.91 | 1.0 | 30 (1.5) |

- Seed 0: best FEM AP and count error so far, and the negatives no longer cost CMU recall (69.7, as lookmix
  without negatives). Basler FPs above v2's seed 0 and near the recipe mean; v3 rule not met on one seed.
  Seeds 1/2 in sf99_015.

3 seeds (sf99_015):

| model | FEM AP s0/s1/s2 (mean) | FEM APs (mean) | CMU R50 (mean) | count MAE @0.25 (mean) | ZED FP >=0.5 | Basler FP >=0.5 (per frame, mean) |
|---|---|---|---|---|---|---|
| lookmix3 -> FEM + neg | 62.7 / 62.3 / 62.5 (62.5) | 50.0 | 69.7 / 56.7 / 57.4 (61.3) | 1.98 / 2.83 / 2.92 (2.58) | 2 / 0 / 0 | 36 / 19 / 26 (1.35) |
| lookmix -> FEM + neg (v2 recipe) | 61.7 / 61.8 / 62.4 (62.0) | - | 62.0 / 62.1 / 50.3 (58.1) | 2.60 / 2.58 / 3.56 (2.91) | 0 / 2 / 1 | 11 / 45 / 34 (1.5) |

- The third orchard improves the recipe slightly on every mean (FEM +0.5, CMU R50 +3, count MAE -0.3, Basler
  FPs -10 %), all within seed spread. No v3: every lookmix3 seed has more Basler FPs than v2's seed 0
  (0.55/frame; best lookmix3 seed 0.95), the agreed rule. More render variety has diminishing returns here.

Scale augmentation 0.7 (sf99_016, oskar_mapping's variant; 640, seed 0) vs default 0.5 (sf99_014, seed 0):
FEM AP 62.9 vs 62.7, APs 49.7 vs 50.5, CMU R50 69.3 vs 69.7, count MAE 2.52 vs 1.98, ZED FP 0 vs 2,
Basler FP 45 vs 36. No gain on small fruitlets; not pursued.
