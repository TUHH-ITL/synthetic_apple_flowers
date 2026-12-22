# User answers (2026-12-22)

1. Sessions: both run in tmux. Permission mode: see chat (auto mode via Shift+Tab).
2. Usage limits: should be fine for the 12 days.
3. Real fruitlet data: use the fruitlet datasets already provided (data/fruitlet_cmu/, CMU
   fruitlet set from the shared drive). Training on them is OK.
4. Wood/post/wire real labels: 20 Basler frames with posts and wires exist (SAM 3 pre-labels).
   User may label more in CVAT (CVAT was down at 90.7% disk; fixed by cleanup on 2026-12-22,
   keep disk below 90% or CVAT goes unhealthy again). Also add synthetic posts and wires.
5. Orchard layout:
   - One post per tree (stabilises the tree). Post height = median tree height.
   - 2 wires connect the posts, about 4 mm thick.
   - Lower wire about 160 cm, upper wire about 190 cm (estimated from pictures; verify from labels).
   - Leaves sometimes pass through branches in renders: add leaf/branch collision avoidance.
6. Disk cleanup: approved (own regenerable intermediates, log in deleted_files.log).
   Keep usage below 90% (CVAT health check).
7. Commits: approved on branch vacation-2026-12, and push approved. No Claude co-author
   trailer. Author: Markus Knitt.
8. AppleQSM licence: OK for internal use.
9. Basler lens/aperture: the fitted values (f/10, psf 0.3) are fine.
