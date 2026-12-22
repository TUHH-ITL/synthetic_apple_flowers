# Visit Johannes, Wed 2026-12-16, 9:30–12:00: simulation & image processing

Material in this folder. Per slide: **title**, bullets for the slide, *talking
points* (what to say). 5–7 slides, about 10–15 min, then video / live demo.

---

## Slide 1: Blossom thinning in apple orchards

- Apple trees set far more blossoms than they can carry: thinning decides yield and fruit quality
- Today: chemical or by hand, in a short window of 2–3 weeks per year
- Goal: a robot that recognises blossoms and wood and thins selectively

Images: `images/real_0.jpg`, `images/real_1.jpg` (real blossom clusters, Basler camera)

*Talking points:* Bloom lasts only a few weeks a year. That is also the problem
for vision: real images can only be taken in that window, and labelling one
photo by hand takes hours.

---

## Slide 2: Why simulation?

- Real data: one capture window per year, labelling one photo ≈ hours (hundreds of blossoms)
- Synthetic data: unlimited images, pixel-perfect labels for free
- Question: how much real labelling does simulation save?

Images side by side: `images/real_0.jpg` | `images/procedural_0.jpg` | `images/artist_0.jpg`
(real | procedurally generated | modelled by a 3D artist)

Optional: `images/synthetic_labels_pair.jpg` (top: render, bottom: the automatic flower masks)

*Talking points:* We generate apple trees with blossoms in Blender, once fully
procedurally and once from a 3D artist's models. Every rendered blossom comes
with an exact mask automatically.

---

## Slide 3: The synthetic pipeline

- Trees, blossom clusters, buds, bark: procedural + artist assets
- Variation: sky, lighting, bark textures, real backgrounds, camera profile
- Best recipe "mix4": procedural and artist trees mixed, 4× data volume

Image: `images/mix4_sheet.jpg` (12 random mix4 training images: procedural and artist trees, varied backgrounds and light)

*Talking points:* What mattered was not one photorealistic tree but variety.
Mixing both tree sources worked best.

---

## Slide 4: Blossom detection results

Plot: `plots/flower_ap_vs_frames.png`

- Without a single real image the model already finds blossoms (17.5 AP)
- With 1–3 real photos: about +5 AP over starting without simulation
- Synthetic pre-training stays ahead at every amount of real data (36.5 vs 34.2 AP)

Images: `images/detect_basler_003717_zoom.jpg` (best), or full frame `images/detect_basler_003717.jpg`; same without markings: `images/raw_basler_003717*.jpg`. All 15 photos in `basler/mix4_finetuned/` (each scored by a model that never saw it).

*Talking points:* Measured on real photos the model never saw, across three
test splits. The biggest gain is with few real images, which is exactly the
situation when starting in a new orchard or with a new camera. AP is a strict
metric and blossom clusters are dense and overlapping; the images show that
the large majority of blossoms are found.

---

## Slide 4b: Simulation only, on the robot camera

Video: `videos/zed_x_flower_detection.mp4` (25 s, recording at 2× speed)

- ZED X wrist camera, real orchard, April 2026
- Detector trained **only on synthetic images**, never saw a real labelled one
- Renders imitate the camera: resolution, noise, colour
- 23.5 mask AP zero-shot on hand-labelled ZED frames (older ZED camera, 2024)

*Talking points:* This is what the robot's own camera sees. The model has
never seen a real labelled image, only our renders made to look like this
camera. It already finds the blossoms close to the camera reliably; the
Basler results show that a few real images on top add another clear jump.

---

## Slide 5: Wood segmentation for mapping & thinning

Plot: `plots/wood_iou_folds.png`; images (real crop the models never saw): `images/wood_real_simulation_only.jpg` vs `images/wood_real_finetuned.jpg` (raw: `images/wood_real_raw.jpg`)

- The robot needs to know branches and trunk (collisions, assigning blossoms to branches)
- Trained in simulation only: IoU 0.55 on real images
- Fine-tuned on 12–14 hand-corrected real images: 0.79 (precision 0.58 → 0.89)
- Labelling with SAM 3 proposals in CVAT: correcting instead of drawing

*Talking points:* The same pattern: simulation provides the start, a few real
images close the gap. SAM 3 proposes labels, we only correct them.

---

## Slide 6: From image to robot: Isaac Sim

Video: `videos/isaac_thinning_mission.mp4` (74 s, key phases, about 20× faster)
Stills: `from_mapping/stills/isaac_hero.png`, `isaac_arm_at_cluster.png`; map: `from_mapping/flower_map_front.png`

- Full orchard row in NVIDIA Isaac Sim, same tree models as in training
- Robot drives, scans each tree with the wrist camera, detects blossoms + wood live
- Flower map: 94 % of blossoms found, 95 % correct, 1.1 cm position error
- All 60 of 60 blossom clusters located; arm plans and reaches targets around the wood

*Talking points:* Everything here runs as on the robot: the same blossom
detector as on the real images, placed in 3D with the depth camera, and a
wood mask that keeps the arm's collision map to branches and trunk. The
simulation lets us test the whole chain (perception, mapping, thinning) in
winter. A "removal" in simulation is the tool reaching the flower; there is
no cutting physics. Reaching every target is still being tuned: the map is
the solid part. Target with a tuned arm: a few seconds per flower, a few
minutes per tree.

---

## Slide 7: Outlook

- Bloom 2027: field test on the platform with the ZED X wrist camera
- More real labels for ZED X (in progress), then training ZED / Basler / combined
- Thinning strategy: which blossoms to remove, evaluated in simulation

---

## Suggested run order

1. Robots live (fleet), 30–60 min, with Manav
2. Slides 1–5 (10 min)
3. Video: detection on real footage, `videos/`
4. Video: Isaac, `from_mapping/…`
5. Questions

Backup: all videos stored locally on the laptop, not only on the network.
