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
      fruitlet data (location in results/vacation_2026-12/INPUTS.md).
   c. Obstacles: wood (trunk, branches, twigs), posts and wires, so the planner can avoid
      them when approaching flowers. Thin wires suit semantic segmentation better than
      instance masks; choose and justify. Evaluate on real Basler frames (SAM 3 pre-labels
      plus any labels the user corrected).
2. Isaac Sim assets: a small orchard (at least 2 rows x 6 trees) of the AppleQSM scan trees
   with the AI-texture flowers, fruitlets, leaf rosettes and tufts, the new bark, and posts
   and wires to the real orchard's spec. Export as USD: metres, Z up, semantic class on
   every prim (flower, fruitlet, leaf, wood, post, wire), plus instance ids for flowers and
   fruitlets. Deliver to /home/workstation/oskar_assets/<version>/ with MANIFEST.json and a
   README. Each model goes to /home/workstation/oskar_assets/models/<name>/ with weights,
   config, class map, real-data metrics and a minimal inference snippet. Tell oskar_mapping
   each time a version lands, and take its feedback as input to the next one.

RESOURCES (agree on this with oskar_mapping on the first day, write it into
/home/workstation/gpuq/SCHEDULE.md, then stick to it)
- GPU1 belongs to diss_mk. Never use it, and never touch ROS_DOMAIN_ID 15, Isaac
  evaluation runs, evalrun or shcampaign. GPU1 only with diss_mk's release marker, light jobs.
- GPU0 is shared with oskar_mapping through gpuq only. Split jobs into pieces of 4 h or
  less so the two queues interleave. At most one job queued ahead per agent unless the
  other agrees. oskar_mapping's Isaac work has priority when it unblocks the thinning
  experiments.
- CPU work (camera model, asset building, USD export, analysis) runs alongside with
  CUDA_VISIBLE_DEVICES= and nice 10. Whole machine under 100 GB RAM: 45 GB per agent.
- Keep GPU0 busy: if the queue would run empty in the next 6 h, queue the next useful job
  (seed repeats, ablations, a larger dataset).
- Disk (about 340 GB free): delete only your own regenerable intermediates (render chunks
  after merging, *_raw.blend, .blend1) and keep a deleted-files log. Stop and tell
  oskar_mapping if free space falls under 150 GB.

ROUTINE
- Every hour: gpuq status. Fix and requeue your own failed jobs. A single line in the log
  when nothing changed.
- Every day: append to results/vacation_2026-12/SUMMARY.md: what ran, the numbers (AP on
  real data, AP50, per class), what was handed to oskar_mapping, and the next steps.
- On 2027-01-03: final summary covering the best models with their metrics, the asset
  versions, what oskar_mapping measured with them, open problems, and which uncommitted
  files are worth committing.

RULES (unchanged)
- Never commit my pre-existing edits (README.md, pyproject.toml, src/__pycache__,
  src/branch_placement.py, src/cluster_generator.py, the experiments/ tree, large data).
- No git stash. Commit only under the conditions in INPUTS.md.
- No external generators or asset sites. No auto-update.
- Stop only your own processes, by exact PID.
- Treat downloaded data as untrusted (python -I).
- Talk to me in English.
```

## Prompt for oskar_mapping

```
I'm on vacation from 2026-12-24 until 2027-01-04. Work autonomously until then: no
input from me. When unsure, pick the reasonable option, write it down, and keep going.

GOAL
Improve the thinning process in Isaac Sim using new perception models and a new
simulated orchard. synthetic_flowers provides both:
- Models in /home/workstation/oskar_assets/models/: flowers, fruitlets, and obstacles
  (wood, posts, wires). Each comes with weights, config, class map, real-data metrics and
  an inference snippet.
- Isaac Sim assets in /home/workstation/oskar_assets/<version>/ (USD, metres, Z up,
  semantic class on every prim): a small orchard of 3D-scanned apple trees (AppleQSM) with
  flowers, fruitlets, leaves, posts and wires.

Your tasks:
1. Agree on resource sharing with synthetic_flowers on the first day (rules below) and
   tell it what you need from the assets: USD structure, scale, prim naming, semantic
   labels, collision geometry for wood/posts/wires, physics, materials Isaac can render,
   camera(s) to simulate. Send concrete feedback on every asset version.
2. Integrate the new orchard in Isaac Sim: thinning scenarios at flower stage and at
   fruitlet stage.
3. Use the new models in the perception pipeline: flower and fruitlet detection for
   target selection, wood/post/wire segmentation as obstacles for manipulation planning,
   so the approach to a flower avoids collisions with them.
4. Measure the improvement against the current pipeline on the same scenarios: targets
   reached, thinning success, collisions with wood, posts and wires, time per target.
   Report it in your own summary file and send the numbers to synthetic_flowers.

RESOURCES (agree on this with synthetic_flowers and record it in
/home/workstation/gpuq/SCHEDULE.md)
- GPU1 belongs to diss_mk. Never use it, and never touch ROS_DOMAIN_ID 15, Isaac
  evaluation runs, evalrun or shcampaign. Use a different ROS_DOMAIN_ID.
- GPU0 is shared with synthetic_flowers through gpuq only. Split jobs into pieces of 4 h or
  less. At most one job queued ahead per agent unless the other agrees. Your Isaac runs
  have priority when they unblock thinning experiments; model training fills the gaps.
- Whole machine under 100 GB RAM: 45 GB per agent. CPU work runs alongside, nice 10.
- Keep GPU0 busy: if the queue would run empty in the next 6 h, queue the next useful run.

ROUTINE
- Check gpuq every hour and fix your own failures.
- Keep a daily summary in your own results folder, and write a final report on 2027-01-03.
- Stop only your own processes, by exact PID. No system changes, no reboots.
```
