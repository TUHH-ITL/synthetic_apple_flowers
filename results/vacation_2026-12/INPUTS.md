# User answers (2026-12-22)

1. Sessions: both run in tmux. Permission mode: see chat (auto mode via Shift+Tab).
2. Usage limits: should be fine for the 12 days.
3. Real fruitlet data: use the fruitlet datasets already provided (data/fruitlet_cmu/, CMU
   fruitlet set from the shared drive). Training on them is OK.
4. Wood/post/wire real labels: 20 Basler frames with posts and wires exist (SAM 3 pre-labels).
   User may label more in CVAT (CVAT was down at 90.7% disk; fixed by cleanup on 2026-12-22,
   CVAT may go down again above 90% disk; acceptable while away). Also add synthetic posts and wires.
   Label convention (2026-12-22): only VISIBLE parts of posts/wires are labelled (covered parts = background).
   `ignore` only where unclear. Labelling order: ZED X 2026 first, then Basler. Mask builder must emit wood/post/wire classes.
5. Orchard layout:
   - One post per tree (stabilises the tree). Post height = median tree height.
   - 2 wires connect the posts, about 4 mm thick.
   - Lower wire about 160 cm, upper wire about 190 cm (estimated from pictures; verify from labels).
   - Leaves sometimes pass through branches in renders: add leaf/branch collision avoidance.
6. Disk cleanup: approved (own regenerable intermediates, log in deleted_files.log).
   CVAT may break during the vacation (fine). Hard limit: keep >= 150 GB free so other agents can work.
7. Commits: approved on branch vacation-2026-12, and push approved. No Claude co-author
   trailer. Author: Markus Knitt.
8. AppleQSM licence: OK for internal use.
9. Basler lens/aperture: the fitted values (f/10, psf 0.3) are fine.
10. Instance model on the Orin (2026-12-22): Mask R-CNN does not build in TensorRT 11. Approved: install Ultralytics
    (YOLO-seg) and MMDetection (RTMDet-Ins) in separate environments; YOLO-seg under AGPL-3.0 is OK for internal research.
    Latency budgets (agreed with oskar_mapping): flowers/fruitlets <= 25 mm / scan speed (250 ms at 0.1 m/s),
    obstacles <= 500 ms, both together <= ~70% Orin GPU time.
