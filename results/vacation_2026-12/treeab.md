# Tree A/B arms (Mask R-CNN, synthetic only, zero-shot on real)

Mask R-CNN R50 trained on 1606 synthetic Basler tiles per arm (same recipe, seed and tile count), scored
on real_test_interior (segm, pycocotools). Single seed; earlier seed repeats put the noise at about 1 AP.

| arm | what changes | segm AP | AP50 | AP75 | APs | APm |
|---|---|---|---|---|---|---|
| sapling (sf91_002) | Sapling procedural trees | 10.3 | 28.1 | 6.3 | 3.4 | 20.6 |
| sapling + camera model (sf91_003) | + Basler camera model | 9.9 | | | | |
| scan (sf91_004) | AppleQSM laser-scan trees | 10.6 | 29.3 | 6.1 | 4.2 | 20.3 |
| realism (sf95_000/001) | scan + spurs, 6-8 clusters/m, ties and pipe, young-wood tint; no bloom ageing | 10.1 | 28.6 | 5.3 | 3.7 | 20.0 |
| bloom (sf96_000-002) | realism + bloom ageing (125 flowers browned, 37 lost 74 petals); same render seed and poses | 11.5 | 30.6 | 6.7 | 3.5 | 23.8 |

All four arms are within 0.7 AP of each other: none of the scene changes moves zero-shot transfer
beyond noise. Scan trees stay the default (they carry the Isaac package geometry); the realism additions
are kept because they match the real orchard and cost nothing at train time, not because they score.
The gap to real-trained models (34-37 AP with all real fields) is not in tree geometry or scene
dressing; synthetic data pays off as pretraining (mix4 start, yolo_kfold.md), not zero-shot.

## Three seeds (sf97_000-004, 2026-12-26)

Same training data per arm, Mask R-CNN seeds 42/43/44 (seed 42 = table above). segm AP on real_test_interior.

| arm | s42 | s43 | s44 | mean | sd |
|---|---|---|---|---|---|
| sapling | 10.3 | 10.9 | 11.0 | 10.7 | 0.4 |
| sapling + camera model | 9.9 | 11.2 | 10.3 | 10.5 | 0.7 |
| scan | 10.6 | 11.8 | 11.0 | 11.1 | 0.6 |
| realism | 10.1 | 9.7 | 9.3 | 9.7 | 0.4 |
| bloom | 11.5 | 11.1 | 11.5 | 11.4 | 0.2 |

Seed-paired differences (same seed, s42/s43/s44):
- realism - scan: -0.5 / -2.1 / -1.7 (mean -1.4). The realism dressing costs zero-shot AP on every seed.
- bloom - realism: +1.4 / +1.4 / +2.2 (mean +1.7). Bloom ageing on top of realism wins it back on every seed.
- bloom - scan: +0.9 / -0.7 / +0.5 (mean +0.2): within noise.
- scan - sapling: +0.3 / +0.9 / 0.0 (mean +0.4); camera model - sapling: -0.4 / +0.3 / -0.7 (mean -0.3).

Reading:
- Sapling, scan, camera model and bloom are not separable at three seeds (spread 0.9 AP of the means,
  sd 0.2-0.7 per arm). Scan trees stay the default, for the Isaac geometry, not for the score.
- Realism alone is the one arm reliably below the rest (-1.4 vs scan). Bloom is the realism orchard with a
  few aged flowers and recovers all of it, which is larger than the change looks: the bloom train set has
  26,677 instances against realism's 25,851 (+3 %, scan 26,849), so ageing also changed which masks pass the
  fragment/size filters. The realism loss may come from the filter interaction rather than the dressing;
  not chased further, because neither arm beats plain scan trees.
- Real val has no aged flowers (user 12-23), so bloom ageing stays a separate arm, not a default.
- Conclusion for item 1a: no tree/scene arm improves zero-shot transfer beyond scan trees; the final flower
  model stays flower_yolo11m_v1 (mix4 pretrain + all real frames).
