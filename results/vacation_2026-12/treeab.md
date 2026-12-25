# Tree A/B arms (Mask R-CNN, synthetic only, zero-shot on real)

Mask R-CNN R50 trained on 1606 synthetic Basler tiles per arm (same recipe, seed and tile count), scored
on real_test_interior (segm, pycocotools). Single seed; earlier seed repeats put the noise at about 1 AP.

| arm | what changes | segm AP | AP50 | AP75 | APs | APm |
|---|---|---|---|---|---|---|
| sapling (sf91_002) | Sapling procedural trees | 10.3 | 28.1 | 6.3 | 3.4 | 20.6 |
| sapling + camera model (sf91_003) | + Basler camera model | 9.9 | | | | |
| scan (sf91_004) | AppleQSM laser-scan trees | 10.6 | 29.3 | 6.1 | 4.2 | 20.3 |
| realism (sf95_000/001) | scan + spurs, 6-8 clusters/m, ties and pipe, young-wood tint; no bloom ageing | 10.1 | 28.6 | 5.3 | 3.7 | 20.0 |

All four arms are within 0.7 AP of each other: none of the scene changes moves zero-shot transfer
beyond noise. Scan trees stay the default (they carry the Isaac package geometry); the realism additions
are kept because they match the real orchard and cost nothing at train time, not because they score.
The gap to real-trained models (34-37 AP with all real fields) is not in tree geometry or scene
dressing; synthetic data pays off as pretraining (mix4 start, yolo_kfold.md), not zero-shot.
