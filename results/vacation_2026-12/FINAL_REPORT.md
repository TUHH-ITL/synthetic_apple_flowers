# Vacation 2026-12-22 to 2027-01-04: final report

DRAFT 2027-01-01. Final version on 2027-01-03.

## Needs you
- **ZED X not detected on the Orin** since a reboot on 12-29 ("No ZED detected", reported by oskar_mapping). Probably a cable or GMSL connector. It blocks the live flower test at larger input sizes.
- **Uncommitted files**: see the last section.

## Delivered models
All in /home/workstation/oskar_assets/models/<name>/ with ONNX (FP32 + FP16), config, class map, real-data metrics and NumPy pre/post-processing. All build TensorRT 11.4 engines on the Orin (oskar_mapping).

| Task | Model (Orin default) | Real-data quality | Orin latency |
|---|---|---|---|
| Flowers | flower_yolo11m_v1 (YOLO11m-seg, mix4 synthetic pretrain, all 15 real frames), 1920x1216 | k-fold proxy (3 folds, real test tiles): segm AP 34.6 (29.4/40.4/34.1), AP50 65.3, AP75 33.7, APs 24.8, APm 47.2 | FP16 38 ms GPU, 66-73 ms per frame end to end |
| Fruitlets | fruitlet_yolo11m_v2 (look+look2 synthetic pretrain, FEM fine-tune + ZED blossom negatives) | FEM test segm AP 61.7, AP50 82.2; ZED blossom false detections 0; Basler bloom 0.55/frame | 38 ms GPU, 59 ms detect() |
| Obstacles | obstacle_segformer_b2_v2_960 (SegFormer-B2 at 960x608, output 1920x1200 uint8) | 5 ZED X test frames, 3 seeds: wood 0.777, post 0.888, wire IoU 0.820, wire recall 0.889 (delivered seed 0.897); thick wood 0.820, twigs 0.613 | FP16 35.8 ms |

Fallbacks kept: obstacle_segformer_b2_v1 (1280x800: 61 ms, wire recall 0.897 over 3 seeds, twig IoU 0.631); flower v1 exports at 2560x1632 and 3072x1952 (more small flowers, 118 / 173 ms per frame); fruitlet v0/v1 and the no-negatives weights (higher recall if run after bloom).

Mask R-CNN (Detectron2) does not build in TensorRT (ROIAlign data-dependent shapes); YOLO-seg is the Orin path. Fairly scored, YOLO trails Mask R-CNN by 2-5 AP on flowers (yolo_kfold.md).

## What the experiments showed
- **Flowers**: scanned trees vs Sapling trees vs scene realism vs bloom ageing: 9.7-11.4 zero-shot segm AP over 3 seeds, no arm clearly better (treeab.md). Synthetic pretraining helps YOLO most when real data is scarce (+3.3 AP with one field). Training at ZED scale (640) did not help; enlarging the ZED input finds more small flowers at a latency cost (flower_scale.md).
- **Fruitlets**: zero-shot stays near 0 AP (the renders' fruitlets are small, round and green; early real fruitlets are elongated and red-brown). Synthetic pretraining pays off in few-shot: with 10 real FEM images FEM AP 38-45 vs 18 from COCO. Blossom negatives remove false detections on bloom frames. All models undercount clusters by ~2.6 of 7.4 fruitlets (fruitlet_yolo.md).
- **Obstacles**: 960 input costs ~2 points of wire IoU and mostly twig recall, for 1.7x speed. A twig-weighted loss raised twig recall by 3 points but lowered wire recall and wood precision; rejected (obstacle_speed.md).

## Isaac assets
- Package v1.1 at /home/workstation/oskar_assets/v1_1: 6 scanned AppleQSM trees in 2 rows x 3 (2.85-3.33 m), posts (3.14 m), 2 wires per row (1.55-1.66 m and 1.95-1.97 m), irrigation pipes, spec colliders. 0.27 GB, 45 files, check script 0 unresolved references.
- oskar_mapping scan on v1.1: 0 contacts, recall 54.8 %, precision 92.7 %, error 1.6 cm. Accepted.
- Package v1.2 at /home/workstation/oskar_assets/v1_2 (2027-01-01, scripts/extend_isaac_orchard.py): 2 rows x 6 trees as the brief asks. AppleTree_06..11 are rotated copies of the 6 scanned trees (source and angle in MANIFEST/README), each in the other row from its source; own posts; wires (5.9-6.4 m) and pipes rebuilt end to end. 0.27 GB, check OK (per-row counts, unique flower paths, one render per row).
- oskar_mapping smoke load of v1.2 (Isaac 6.0.1 headless): stage load 1.9 s, 4294 flowers, every tree its own flower instance ids (no overlaps, none 0/1), 117 collision prims hit on all 12 trees. Accepted.
- Wire heights could not be measured from ZED X depth (monocular depth not metric on the labelled frames); set to 1.60/1.90 m +- 0.08 m.

## Open problems
- Fruitlet zero-shot gap: needs a fruitlet shape/colour variety arm (early elongated, darker stages).
- Obstacle twigs: IoU ~0.62, recall ~0.70; more real twig labels are the likely fix (CVAT unchanged since 12-22, 4228 shapes).
- No held-out real test for the deployed flower model (all 15 frames used in training); k-fold is the proxy.
- No ZED X flower labels: the 2560/3072 gain is counted by eye, not scored.

## Resources
GPU0 only, through gpuq; no failures of mine left unhandled (sf99_017 and sf99_022 stopped on purpose). Disk 200 GB free on 2027-01-01.

## Uncommitted files
Left uncommitted on purpose; your call. `git diff --stat` on 2027-01-02:
- scripts/generate_dataset.py (+379): wrist-camera flags (`--wrist-distance`, `--wrist-line-of-sight`, `--wrist-elevation`, `--wrist-roll`), `--fruitlet-sheen` and the young-wood/render options used for the fruitlet and obstacle datasets. Worth committing: the delivered fruitlet and obstacle models were trained on data made with them.
- scripts/generate_orchard.py (+67): `--scan-trees` (scanned skeleton wood, used for the Isaac package) and `--ai-petals`. Worth committing with the above.
- src/artist_flower_library.py (+73), src/material_setup.py (+210): AI-petal textures (`ai_petals`, `create_ai_petal_material`). Only needed with `--ai-petals`; commit together with generate_orchard.py if you keep that option.
- results/vacation_2026-12/INPUTS.md (+6): contains Drive links; keep out of git.
- Yours, not touched by me: README.md, pyproject.toml, src/branch_placement.py, src/cluster_generator.py, src/__pycache__, experiments/.
