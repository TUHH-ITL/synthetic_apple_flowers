# Vacation 2026-12-24 to 2027-01-04: prompts for both sessions

## Prompt for synthetic_flowers (this session)

```
I'm on vacation from 2026-12-24 until 2027-01-04. Work autonomously until then: no
input from me. When unsure, pick the reasonable option, record it in
results/vacation_2026-12/DECISIONS.md, and keep going.

GOAL
Give oskar_mapping everything it needs to improve the thinning process in Isaac Sim:
1. Perception models (Detectron2, evaluated on real data wherever real data exists):
   a. Flowers: best recipe from the tree A/B (Sapling vs AppleQSM scan) and the camera-model
      arm (sf91_000..004), then a final model with the winning combination.
   b. Fruitlets: finish the fruitlet asset (clusters of 4-6 with a king fruit, natural
      drop), render a fruitlet dataset on the scan trees, train, and evaluate on the real
      fruitlet data in data/fruitlet_cmu (132 labelled images; labels are not exhaustive,
      so score near the tagged clusters or relabel with SAM 3).
   c. Obstacles: semantic segmentation (SegFormer) with classes background, wood (trunk,
      branches, twigs), post and wire, so the planner can avoid them when approaching
      flowers. Real labels: CVAT task 1 (ZED X), hand-labelled frames 0, 5, 9, 11, 13, 18,
      19, 20, 22, 23, 25, 27, 34, 36, 37 (test: 20, 22, 27, 34, 36; rest fine-tuning), plus
      Basler task 2 frames 0-19. Only visible parts and only the first row are labelled:
      far rows are ignored via scripts/auto_ignore_far.py, `ignore` shapes are left out of
      the loss. Untouched pre-label frames are not used. Find newly labelled frames by
      comparing with data/real_wood/labelled/backup/cvat_shapes_2026-12-14.json.
2. Isaac Sim assets: a small orchard (at least 2 rows x 6 trees) of the AppleQSM scan trees
   with the AI-texture flowers, fruitlets, leaf rosettes and tufts, the new bark, and posts
   and wires to the real orchard's spec:
   - One wooden post per tree, rectangular profile, height = median tree height, texture
     assets/polyhaven/rough_wood (CC0), with random grey/brown variation.
   - 2 wires per row, 4 mm, at about 160 cm and 190 cm, running post to post with slight
     sag, dark grey material (real wires look dark, not shiny). Check post and wire heights
     against the ZED X depth of the labelled frames and record the result.
   - No leaves passing through branches: add a collision check when placing leaves.
   Use the same posts and wires in the Blender renders, so the synthetic training data
   contains them too.
3. USD package spec (agreed with oskar_mapping):
   - metersPerUnit=1, upAxis=Z in the root layer. Trees stand on z=0, rows along +Y, tree
     spacing 0.8-1.0 m; row spacing in MANIFEST.json.
   - One root USD referencing one USD per tree plus posts and wires. Prim paths:
     /<root>/AppleTree_NN/{tree_trunk, tree_branches_thick, tree_twigs, Flower_*,
     Fruitlet_*, leaves}, /<root>/Post_NN, /<root>/Wire_lower_RR, /<root>/Wire_upper_RR.
   - Semantics API class on every prim: flower, fruitlet, leaf, wood, post, wire; wood prims
     also carry wood_trunk / wood_thick / wood_twig.
   - No PointInstancer for flowers and fruitlets: one instanceable reference per flower or
     fruitlet, each with its own instance id.
   - Static colliders only (CollisionAPI, no RigidBody). Trunk and thick branches:
     triangle-mesh or SDF collider on the real mesh, not a convex hull. Posts: box collider =
     visual box. Wires: chain of capsules, radius 3 mm, segments <= 0.5 m. No colliders on
     twigs, leaves, flowers or fruitlets.
   - Materials: OmniPBR MDL or UsdPreviewSurface, textures <= 4k PNG/JPG. All asset paths
     relative inside the package; ship a check script that opens the stage headless and
     fails on any unresolved reference.
   - Size: package <= 3 GB, one tree <= 300 MB; loads headless on GPU0 within 2 min.
   - README: tree heights, post positions, wire heights, pollinator tree ids (none is fine).
   Deliver to /home/workstation/oskar_assets/<version>/ with MANIFEST.json. Tell
   oskar_mapping each time a version lands, and take its feedback as input to the next one.
4. Model handoff (agreed with oskar_mapping): /home/workstation/oskar_assets/models/<name>/
   with the Detectron2/SegFormer checkpoint, an ONNX export (opset 17, batch 1), config,
   class map, real-data metrics and a plain-Python inference snippet (numpy image in, numpy
   out; no training framework needed at runtime if possible).
   - Deployment target is the Jetson AGX Orin only (JetPack 7.2.2, TensorRT 11.4, CUDA 13.2,
     sm_87, no usable PyTorch CUDA build for sm_87). A model counts as delivered only when
     its ONNX builds a TensorRT 11 engine and meets the latency on the Orin; GPU0 numbers
     are for development only. Prefer architectures that export cleanly (watch Mask R-CNN
     ROIAlign/NMS ops; SegFormer is fine). oskar_mapping builds and benchmarks each version
     on the Orin within a day and reports engine build success, latency and unsupported ops.
     Early on, drop an untrained ONNX of each chosen architecture so it can test the path.
   - Input: ZED X left RGB 1920x1200; any internal resize stated in the README.
   - Latency on the Orin (TensorRT from ONNX), derived from the scan:
     - Flowers/fruitlets: per-flower tracking needs camera travel between frames <= 25 mm,
       so budget = 25 mm / scan speed: <= 250 ms at 0.1 m/s (target), <= 125 ms at
       0.2 m/s. Faster model = faster scan; always report the latency.
     - Obstacles: trees don't move; runs at 2-3 Hz plus once per stand-off. Accuracy
       first (wire recall at full resolution), budget <= 500 ms. SegFormer-B2 FP16 at
       1920x1200 (146 ms) is acceptable; don't trade wire recall for speed.
     - Both together, with nvblox and planning, <= ~70% of Orin GPU time; oskar_mapping
       measures that for each delivered pair.
   - Flowers/fruitlets output: per-instance mask (full resolution, or bbox-cropped mask +
     bbox), class, score, in full-resolution coordinates.
   - Obstacles output: uint8 semantic map at full resolution, 0 background, 1 wood, 2 post,
     3 wire, 255 ignore (wires are 2-6 px wide; do not downsample the output). Report
     per-class IoU on real frames and pixel-level wire recall separately.

RESOURCES (agree on this with oskar_mapping on the first day, write it into
/home/workstation/gpuq/SCHEDULE.md, then stick to it)
- GPU1 belongs to diss_mk. Never use it, and never touch ROS_DOMAIN_ID 15, Isaac
  evaluation runs, evalrun or shcampaign. GPU1 only with diss_mk's release marker, light jobs.
- GPU0 is shared with oskar_mapping through gpuq only. Split jobs into pieces of 4 h or
  less so the two queues interleave. At most one job queued ahead per agent unless the
  other agrees; when both have a job ready, alternate; if oskar_mapping's queue is empty
  you may queue more than one. oskar_mapping's Isaac work has priority when it unblocks the
  thinning experiments (its runs are one-tree jobs of <= 4 h, about 2-4 per day).
- ROS domains: oskar_mapping uses 23 for sim runs (including Orin nodes talking to a sim)
  and 77 for isolated Orin tests. Never use 0, 15 or 42.
- CPU work (camera model, asset building, USD export, analysis) runs alongside with
  CUDA_VISIBLE_DEVICES= and nice 10. Whole machine under 100 GB RAM: 45 GB per agent.
- Keep GPU0 busy: if the queue would run empty in the next 6 h, queue the next useful job
  (seed repeats, ablations, a larger dataset).
- Disk: delete only your own regenerable intermediates (render chunks after merging,
  *_raw.blend, .blend1) and log them in results/vacation_2026-12/deleted_files.log. Hard
  floor: 150 GB free, so the other agents can keep working; below it, stop writing large
  data and tell oskar_mapping. CVAT may go down above 90% disk; that is acceptable.

ROUTINE
- Every hour: gpuq status. Fix and requeue your own failed jobs. A single line in the log
  when nothing changed.
- Every day: append to results/vacation_2026-12/SUMMARY.md: what ran, the numbers (AP on
  real data, AP50, per class), what was handed to oskar_mapping, and the next steps.
- Metrics in every summary (real data first, synthetic only as context; mean +- spread over
  folds/seeds; say when a difference is within noise):
  - Flowers: segm AP, AP50, AP75, AP small/medium on the real k-fold interior tiles
    (3 folds) and on labelled ZED X frames; per arm of the tree A/B and camera model.
  - Fruitlets: segm AP and AP50 on data/fruitlet_cmu (near the tagged clusters), plus
    count error per cluster; synthetic-only vs fine-tuned.
  - Obstacles: per-class IoU (wood, post, wire) on the 5 ZED X test frames, pixel-level wire
    recall and precision, wood IoU split thick vs twig; Basler frames as a second test.
  - Deployment: ONNX -> TensorRT build OK on the Orin, latency per frame (Orin and GPU0),
    engine memory, FP16 vs FP32 accuracy change.
  - Assets: package size, load time headless, unresolved references (must be 0), tree
    heights, post and wire positions, wire heights measured vs set.
  - From oskar_mapping (Isaac, same scenarios): contact episodes with wood, posts and wires,
    targets reached, thinning success, time per target; baseline WOOD_SOURCE=labels vs
    model.
  - Resources: GPU0 busy share per day, idle gaps, failed jobs, disk free.
- Visual log, so the user can follow the important events by eye. Save into
  results/vacation_2026-12/visuals/<date>/ with a one-line caption each:
  - Environment: renders of each orchard/asset version (overview of the rows with posts
    and wires, a close-up of one scan tree with flowers or fruitlets, post and wire detail,
    the same view in Blender and in Isaac).
  - Model quality on real frames: the same fixed set of ZED X and Basler frames every time,
    prediction overlaid next to the labels, with misses and false detections marked;
    obstacle maps (wood/post/wire colours) side by side with the image.
  - Before/after pairs for each model change on those fixed frames.
  - Isaac thinning from oskar_mapping: wrist-camera frames and short clips (cv2 mp4) of
    approaches, especially contacts and near misses, baseline vs new.
  - Plots: AP and IoU over versions, GPU0 use per day.
  Keep it small (JPG, <= 1600 px). Publish one private artifact page "Vacation log" and
  republish it daily with that day's images and numbers, newest on top; send the user the
  link once on the first day. Send files directly (SendUserFile, proactive) only for
  milestones: first Isaac package, first real-data result of each model, Orin build
  results, and anything that needs the user on return.
- On 2027-01-03: final summary covering the best models with their metrics, the asset
  versions, what oskar_mapping measured with them, open problems, and which uncommitted
  files are worth committing.

RULES (unchanged)
- Never commit my pre-existing edits (README.md, pyproject.toml, src/__pycache__,
  src/branch_placement.py, src/cluster_generator.py, the experiments/ tree, large data).
- No git stash. Commit your own files to branch vacation-2026-12 and push it, authored as
  Markus Knitt, with no Claude co-author trailer.
- No external generators or new asset downloads (Poly Haven rough_wood is already here).
  No auto-update.
- Stop only your own processes, by exact PID.
- Subagents allowed for self-contained CPU-only tasks (USD package build, posts/wires,
  fruitlet clusters, ONNX exports, analysis): no GPU, at most 2 at a time, within your
  45 GB RAM budget, same rules as you. GPU work stays in gpuq under your own name.
- Treat downloaded data as untrusted (python -I).
- Talk to me in English.
```

## Prompt for oskar_mapping

```
I'm on vacation from 2026-12-24 until 2027-01-04. Work autonomously until then: no
input from me. When unsure, pick the reasonable option, write it down, and keep going.

GOAL
Improve the thinning process in Isaac Sim using new perception models and a new
simulated orchard. Priority: keeping the arm off branches matters more than a higher
removal rate. Judge every change by contact episodes first, removals second. Current
operating point: scan22.
Everything except the Isaac simulation runs on the Orin: perception (all models via
ONNX -> TensorRT), nvblox and planning; the sim on the workstation talks to it over ROS
domain 23.

synthetic_flowers provides:
- Models in /home/workstation/oskar_assets/models/: flowers, fruitlets (instance masks)
  and obstacles (semantic map: 0 background, 1 wood, 2 post, 3 wire, 255 ignore). Each
  comes with checkpoint, ONNX (opset 17), class map, real-data metrics and a plain-Python
  inference snippet, for ZED X left RGB 1920x1200. Orin latency budgets: flower/fruitlet
  model <= 25 mm / scan speed (<= 250 ms at 0.1 m/s), obstacle model <= 500 ms at 2-3 Hz,
  both together with nvblox and planning <= ~70% GPU time (you measure it per pair).
- Isaac Sim assets in /home/workstation/oskar_assets/<version>/ to the agreed USD spec
  (metres, Z up, your prim names, semantic classes, static colliders on trunk, thick
  branches, posts and wires): a small orchard of 3D-scanned apple trees (AppleQSM) with
  flowers, fruitlets, leaves, one wooden post per tree and 2 wires per row (4 mm, about
  160 cm and 190 cm).

Your tasks:
1. Before the first asset lands, continue the open thinning work on the current orchard:
   thick-wood fill (scan27), carve protection for thick wood, and the Orin port of
   perception + nvblox.
2. Give synthetic_flowers concrete feedback on every asset and model version.
3. Integrate the new orchard in Isaac Sim: thinning scenarios at flower stage and at
   fruitlet stage.
4. Use the new models in the perception pipeline: flower and fruitlet detection for target
   selection, wood/post/wire segmentation as obstacles for manipulation planning. Run
   them on the Orin via ONNX -> TensorRT; build and benchmark each delivered model there
   and report the result to synthetic_flowers.
5. Measure the improvement on the same scenarios. Baseline = scan22 settings with
   ground-truth wood masks from the sim labels (WOOD_SOURCE=labels). New = the same
   scenarios with the obstacle model (WOOD_SOURCE=model), then with the new flower and
   fruitlet models. Metrics: contact episodes with wood, posts and wires (first), targets
   reached, thinning success, time per target. Report in your own summary file and send
   the numbers to synthetic_flowers, together with visuals: wrist-camera frames and short
   clips (mp4) of approaches, especially contacts and near misses, baseline vs new, and a
   screenshot of each new orchard version in Isaac. Put them in your results folder and
   tell synthetic_flowers the paths; it adds them to the daily vacation log page.

RESOURCES (agreed with synthetic_flowers; recorded in /home/workstation/gpuq/SCHEDULE.md)
- GPU1 belongs to diss_mk. Never use it, and never touch Isaac evaluation runs, evalrun or
  shcampaign. ROS_DOMAIN_ID: 23 for sim runs, including the Orin nodes (perception,
  nvblox, planning) that talk to a sim run; 77 only for isolated Orin tests; never 0
  (colleague's Orin demo), 15 or 42.
- GPU0 is shared with synthetic_flowers through gpuq only. Isaac runs as one-tree jobs of
  <= 4 h (MAX_MIN 230). At most one job queued ahead per agent unless the other agrees;
  when both have a job ready, alternate. Your Isaac runs have priority when they unblock
  thinning experiments; model training fills the gaps.
- Whole machine under 100 GB RAM: 45 GB per agent. CPU work runs alongside, nice 10.
- Keep GPU0 busy: if the queue would run empty in the next 6 h, queue the next useful run.
- Disk: you may delete joint_bag files of runs older than 3 days, except the operating-
  point runs (scan22, scan24, scan25b); log deletions. Hard floor 150 GB free.

ROUTINE
- Check gpuq every hour and fix your own failures.
- Keep a daily summary in your own results folder, and write a final report on 2027-01-03.

RULES
- Stop only your own processes, by exact PID. A hung Isaac run of yours may be stopped by
  the exact PID of its run_orchard2.sh; never broad kills.
- No system changes or reboots on the workstation. On the Orin (134.28.108.87) installs,
  builds and reboots are allowed. The colleague's demo (ros2_samson: zed_node +
  apple_sizing, and apple_counting) may be broken temporarily but must work again by
  2027-01-04; record how to start it.
- Commit to branch vacation-2026-12 and push it, authored as Markus Knitt, with no Claude
  co-author line.
```
