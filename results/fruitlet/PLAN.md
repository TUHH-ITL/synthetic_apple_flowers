# Fruitlets in the synthetic pipeline: plan (2026-12-16)

Goal: detect, segment and size apple fruitlets for robotic fruitlet thinning, with the
same recipe that worked for blossoms: synthetic pretraining + a few real images.

## Real data we now have

| Set | Use | Labels | Notes |
|---|---|---|---|
| FEM (Zenodo 14844598, CC BY 4.0) `data/fruitlet_fem` | main test + few-shot | 481 imgs, 3892 oriented boxes, 60/20/20 split | RealSense D435i 640x480, daylight, hands in frame; 1075 caliper diameters (2.4–43.6 mm, 7 dates) + king-fruit flag; 12.7 GB RGB-D bags for sizing |
| CMU fruitlet sizing (shared drive) `data/fruitlet_cmu` | second test set (other camera) | 974 polygon masks on 132 imgs | 1440x1080 stereo with flash; masks not exhaustive (tagged clusters); licence unknown |
| AppleGrowthVision (HHI) | not for fruitlets | apple boxes only on mid/late fruit | blossom/small-fruit images unlabelled; usable only for qualitative tests in German orchards |

## Geometry (Blender, reuse `assemble_blossom.py`)

A fruitlet is the blossom after petal fall: the receptacle (hypanthium) swells into the fruit.

1. `assemble_fruitlet(parts, diameter_mm, stage, seed)`: pedicel (longer, thicker with size),
   receptacle replaced by a fruitlet body: slightly oblong sphere, flattened top, shallow calyx
   cavity; diameter from a per-cluster size distribution.
2. Calyx crown: 5 sepals, dried/curled inward, reuse `sepal_base_01` with shape keys; withered
   stamens/style remnants as small dark bits in the cavity at early stages (<10 mm).
3. Cluster: 4–6 fruitlets per corymb, king (central) one larger (+15–40 %); random drop of
   1–3 (natural drop). Size stages matched to FEM dates: 5, 8, 12, 18, 25 mm medians.
4. Leaves larger and more numerous than at bloom (spur leaves + shoot growth).
5. Ground truth from the scene: per-fruitlet instance mask, true diameter (mesh bbox in the
   equatorial plane), king flag, 3D centre. Diameter label is free -> sizing can be trained
   and checked in simulation before the field.

## Materials (Blender MCP can help iterate these interactively)

- Fruitlet skin: light green -> yellow-green, fine pubescence early (sheen / fuzz via
  low-roughness coat + noise), lenticels as small light dots, red blush on the sun side later.
- Calyx: brown-grey dried sepals, darker tips.
- Fitted to real colour like the petal tint (`petal_colour_distribution.py` analogue on FEM/CMU
  masks: hue/saturation of real fruitlet pixels per size stage).

## Labels

Fruitlet mask = fruit body + calyx crown (matches CMU masks). Pedicel not included.
Leaves/branches occluding the fruit cut the mask (same occlusion logic as flowers).

## Evaluation

1. FEM test split (96 imgs): convert oriented boxes to masks with SAM 3 box prompts
   (`sam3_click_server.py`), spot-check in CVAT; report box AP50 (comparable with FEM's paper)
   and mask AP.
2. CMU 132 masked imgs: score only near labelled clusters (or relabel exhaustively with SAM 3
   in CVAT) because unlabelled background fruitlets would count as false positives.
3. K-shot curve: synthetic-only, +1/3/6/all FEM train images, vs COCO-only start, 3 seeds.
4. Sizing: our detector + RealSense depth on FEM bags vs caliper (MAE mm), FEM's own pipeline
   as baseline; later ZED X in the field.

## Order of work (estimates)

1. Fruitlet mesh + cluster assembly, 5 size stages, render preview sheet (2–3 days).
2. Materials fitted to FEM/CMU colour (1–2 days, Blender MCP for fast iteration).
3. Orchard build with fruitlet trees (procedural + artist), render 70 poses x 2 (1 day + ~12 h GPU).
4. FEM boxes -> masks (SAM 3), test sets ready (1 day, can run in parallel with 1–2).
5. Train + k-shot grid (~2 days GPU).
6. Sizing on FEM bags (2–3 days).

Open: CMU licence/permission; whether thinning needs only "which fruitlet" (king vs lateral,
size rank within cluster) or absolute size.
