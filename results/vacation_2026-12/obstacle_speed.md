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
