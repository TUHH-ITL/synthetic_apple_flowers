# Faster obstacle model for the Orin (2026-12-29, asked by oskar_mapping)

Obstacle map budget 500 ms; v1 at 1280x800 ran 61.6 ms GPU on the Orin, ~1.8 masks/s beside the flower model.
All scores: 5 real ZED X test frames, full label resolution, frame stretched (INTER_AREA, no letterbox) to the
input size (scripts/eval_obstacle_sizes.py). Checkpoints are picked on these frames (slightly optimistic for all).

| model | input | wood IoU | post IoU | wire IoU | wire recall | Orin GPU FP16 |
|---|---|---|---|---|---|---|
| b2 v1, 3 seeds (sf93_001, sf99_006) | 1280x800 | 0.779 | 0.880 | 0.841 | 0.897 | 61.6 ms |
| b2 v1, 3 seeds, not retrained | 960x608 | 0.760 | 0.875 | 0.811 | 0.874 | 35.5 ms |
| b2 trained at 960x608, s42 (sf99_018) = v2_960 | 960x608 | 0.770 | 0.883 | 0.812 | 0.897 | 35.8 ms |
| b2 trained at 960x608, 3 seeds (s42/43/44, sf99_020) | 960x608 | 0.777 | 0.888 | 0.820 | 0.889 | - |
| b1 trained at 960x608, s42 (sf99_019) | 960x608 | 0.714 | 0.830 | 0.815 | 0.874 | - |

- obstacle_segformer_b2_v2_960 is the Orin default (oskar_mapping); with their rate caps raised, obstacle
  staleness ~0.5 s mean (from ~1.9 s). An Orin letterbox bug (4 px pad) had cost v2 wire IoU 0.81 -> 0.68, fixed
  on their side (9443bca); exports keep the stretch convention.
- b1: ORT CPU 380 vs 992 ms for b2 at 960x608 (2.6x; GPU ratio likely lower). Wood and post -0.05, wire recall
  -0.02 against b2@960. No ADE->wood init exists for b1 (b2 starts from the real Basler wood model), part of the
  gap. Not packaged: the GPU is no longer the limit at 960 and wire recall does not hold.
- Seeds (sf99_020): wire recall 0.897 / 0.888 / 0.881, wire IoU 0.812 / 0.822 / 0.825, wood 0.770 / 0.772 / 0.788.
  Training at 960x608 recovers wood and post fully and most of the wire recall (0.889 vs 0.874 untrained-for-size,
  0.897 at 1280x800); wire IoU stays ~0.02 below 1280x800. The delivered s42 has the highest wire recall of the
  three; it stays.

## Wood split: thick vs twig (2026-12-30)
Real ZED X test (5 frames), scripts/eval_obstacle_wood_split.py. Labels have one wood class; a labelled wood pixel is twig when its local branch width is < 12 px at 1920x1200, and every pixel is assigned to the part of the nearest labelled wood pixel. Twigs are 22 % of labelled wood pixels.

| Model | Input | Thick IoU | Thick recall | Twig IoU | Twig recall |
|---|---|---|---|---|---|
| b2 v1 (s42) | 1280x800 | 0.833 | 0.847 | 0.631 | 0.738 |
| b2 v2_960 (s42, Orin default) | 960x608 | 0.820 | 0.841 | 0.613 | 0.692 |

Twigs are the weak part of both models (IoU ~0.62 vs ~0.83). The 960 input loses mainly twig recall (-4.6 points); thick wood is almost unchanged. Single seed each; the 3-seed wood spread is about +-0.01.

## Twig-weighted loss (sf99_023/024, 2026-12-31)
Same recipe as v2_960 with `--thin-weight 2 --thin-px 12` (cross-entropy x3 on wood narrower than 12 px at 1920, found by a 7 px opening at 960 input). Real ZED X test, 960x608, 3 seeds each (42/43/44); acceptance rule agreed with oskar_mapping: twig recall +3 points, no wire recall loss, thick IoU at most -1, wood precision at most -2.

| | v2_960 (3 seeds) | twig-weighted (3 seeds) | change |
|---|---|---|---|
| Twig recall | 0.706 (0.692/0.694/0.732) | 0.736 (0.746/0.736/0.725) | +3.0 |
| Twig IoU | 0.627 | 0.634 | +0.7 |
| Thick IoU | 0.824 | 0.830 | +0.6 |
| Wood precision | 0.947 | 0.935 | -1.2 |
| Wire recall | 0.889 (0.897/0.888/0.881) | 0.875 (0.856/0.882/0.886) | -1.4 |
| Wire IoU | 0.820 | 0.817 | -0.3 |

Verdict: rejected. The twig recall gain is exactly at the threshold, mostly bought with extra wood pixels (precision down, twig IoU almost unchanged), and wire recall is lower on average (seed 42 lost 4 points; 43/44 within noise). v2_960 stays the Orin default.
