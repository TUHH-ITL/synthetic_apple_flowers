"""Write the train/test configs for the real k-fold pretraining study.

Three starting points, each fine-tuned on each fold's real training subsets
(see scripts/build_real_kfold.py) with one shared recipe:

  coco        Detectron2's COCO Mask R-CNN weights, the real-only baseline
  procedural  fair v3 procedural synthetic model (results/fair_basler_procedural)
  artist      fair v4 B artist synthetic model (results/fair4_basler_B_artist)

The recipe is the synthetic arms' (lr 0.0025, steps at 2/3 and 8/9), with the
length scaled to the data: about 120 passes over a single frame's tiles, fewer
as frames are added. There is no spare frame to select a checkpoint on, so
there is no validation and every run is scored with model_final. The two
synthetic models are also scored on each fold untouched, the zero-real-frames
point of the curve.
"""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "experiments/configs/real_kfold"
DATA = ROOT / "data/processed/basler_kfold"
RESULTS = ROOT / "results/real_kfold"
FOLDS = 3
INITS = {
    "coco": None,
    "procedural": ROOT / "results/fair_basler_procedural/train/model_final.pth",
    "artist": ROOT / "results/fair4_basler_B_artist/train/model_final.pth",
    # v3 procedural re-rendered with the petal tint refitted on each fold's
    # own training frames (scripts/analysis/refit_tint_on_folds.py).
    "tint": str(ROOT / "results/tintfold/fold{fold}/train/model_final.pth"),
    "tintart": str(ROOT / "results/tintfold_artist/fold{fold}/train/model_final.pth"),
    # v3 procedural with 2x / 4x the camera poses (scripts/make_scale_configs.py).
    "scale2": ROOT / "results/scale/x2/train/model_final.pth",
    "scale4": ROOT / "results/scale/x4/train/model_final.pth",
    # Domain-randomised v3 procedural (scripts/make_dr_configs.py).
    "dr": ROOT / "results/dr/train/model_final.pth",
    # v3 procedural with CUT-translated training tiles, per fold (scripts/cut_translation.py).
    "cut": str(ROOT / "results/cut/fold{fold}/train/model_final.pth"),
    # v3 procedural with petals textured from each fold's real training frames
    # (scripts/make_realtex_configs.py), and procedural + artist pretraining
    # (scripts/make_mix_configs.py).
    "realtex": str(ROOT / "results/realtex/fold{fold}/train/model_final.pth"),
    "mix": ROOT / "results/mix/train/model_final.pth",
    "mix4": ROOT / "results/mix4/train/model_final.pth",
    # v3 procedural with randomised bark and leaf materials (scripts/make_scenedr_configs.py).
    "scenedr": ROOT / "results/scenedr/train/model_final.pth",
    # Gnarlier trees and blown-out skies (scripts/make_treedr_configs.py), and
    # renders composited over each fold's own inpainted real backgrounds
    # (scripts/make_realbg_configs.py).
    "treedr": ROOT / "results/treedr/train/model_final.pth",
    "realbg": str(ROOT / "results/realbg/fold{fold}/train/model_final.pth"),
}
SUBSETS = {"train_1f_a": (1500, 100), "train_1f_b": (1500, 100), "train_3f": (3000, 200), "train_3f_b": (3000, 200),
           "train_6f": (4500, 250), "train_all": (6000, 300)}
# Seed 42 is the first round; further seeds repeat every run for its spread.
# Their names carry an _s<seed> suffix.
SEEDS = [42, 43, 44, 45, 46]
TESTS = ["real_test_interior", "real_test"]
SWEEP = {"lr1e3": {"lr": 0.001}, "lr5e3": {"lr": 0.005}, "it2x": {"iters": 2}, "frz0": {"freeze_at": 0}, "frz5": {"freeze_at": 5}}
JOINT_SUBSETS = ["train_1f_a", "train_1f_b", "train_3f", "train_all"]
MODEL = {"config_file": "COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml", "num_classes": 1}


def test_config(name, fold, weights, out, split):
    return {
        "experiment": {"name": f"{name}_{split}", "batch_name": f"kfold{fold}"},
        "paths": {"batch_root": str(DATA / f"fold{fold}"), "model_weights": str(weights), "output_dir": str(out)},
        "datasets": {"test": split},
        "model": {**MODEL, "roi_batch_size_per_image": 512},
        "system": {"device": "cuda:0"},
    }


def main():
    CONFIGS.mkdir(parents=True, exist_ok=True)
    for fold in range(FOLDS):
        for init, weights in INITS.items():
            if isinstance(weights, str):
                weights = Path(weights.format(fold=fold))
            if weights is not None:
                name = f"fold{fold}_{init}_zeroshot"
                for split in TESTS:
                    yaml.safe_dump(test_config(name, fold, weights, RESULTS / name / f"test_{split}", split),
                                   open(CONFIGS / f"test_{name}_{split}.yaml", "w"), sort_keys=False)
            for (subset, (iters, warmup)), seed in ((s, seed) for s in SUBSETS.items() for seed in SEEDS):
                name = f"fold{fold}_{init}_{subset}" + ("" if seed == 42 else f"_s{seed}")
                train = {
                    "experiment": {"name": name, "batch_name": f"kfold{fold}"},
                    "paths": {"batch_root": str(DATA / f"fold{fold}"), "output_dir": str(RESULTS / name / "train"),
                              "pretrained_weights": str(weights) if weights else None},
                    "datasets": {"train": subset, "val": None},
                    "model": MODEL,
                    "training": {"max_iter": iters, "warmup_iter": warmup, "batch_size": 8, "base_lr": 0.0025,
                                 "roi_batch_size": 512, "weight_decay": 0.0001, "eval_period": 0,
                                 "checkpoint_period": iters, "solver_steps_ratio": [0.6667, 0.8889],
                                 "solver_gamma": 0.1},
                    "system": {"device": "cuda:0", "seed": seed, "use_wandb": False},
                }
                yaml.safe_dump(train, open(CONFIGS / f"train_{name}.yaml", "w"), sort_keys=False)
                for split in TESTS:
                    yaml.safe_dump(test_config(name, fold, RESULTS / name / "train/model_final.pth",
                                               RESULTS / name / f"test_{split}", split),
                                   open(CONFIGS / f"test_{name}_{split}.yaml", "w"), sort_keys=False)
        # Fine-tuning recipe sweep: does the synthetic start's advantage depend
        # on the recipe? COCO and procedural starts, seed 42, one change each.
        for init in ("coco", "procedural"):
            weights = INITS[init]
            for variant, change in SWEEP.items():
                for subset, (iters, warmup) in SUBSETS.items():
                    name = f"fold{fold}_{init}_{subset}_{variant}"
                    tr = {"max_iter": iters, "warmup_iter": warmup, "batch_size": 8, "base_lr": 0.0025,
                          "roi_batch_size": 512, "weight_decay": 0.0001, "eval_period": 0,
                          "checkpoint_period": iters, "solver_steps_ratio": [0.6667, 0.8889], "solver_gamma": 0.1}
                    model = dict(MODEL)
                    if "lr" in change:
                        tr["base_lr"] = change["lr"]
                    if "iters" in change:
                        tr["max_iter"] = tr["checkpoint_period"] = int(iters * change["iters"])
                    if "freeze_at" in change:
                        model["freeze_at"] = change["freeze_at"]
                    train = {
                        "experiment": {"name": name, "batch_name": f"kfold{fold}"},
                        "paths": {"batch_root": str(DATA / f"fold{fold}"), "output_dir": str(RESULTS / name / "train"),
                                  "pretrained_weights": str(weights) if weights else None},
                        "datasets": {"train": subset, "val": None},
                        "model": model, "training": tr,
                        "system": {"device": "cuda:0", "seed": 42, "use_wandb": False},
                    }
                    yaml.safe_dump(train, open(CONFIGS / f"train_{name}.yaml", "w"), sort_keys=False)
                    for split in TESTS:
                        yaml.safe_dump(test_config(name, fold, RESULTS / name / "train/model_final.pth",
                                                   RESULTS / name / f"test_{split}", split),
                                       open(CONFIGS / f"test_{name}_{split}.yaml", "w"), sort_keys=False)
        # Joint training on synthetic + real at once (scripts/build_joint_splits.py),
        # from COCO weights with the synthetic arms' 8000-iteration recipe.
        for variant, subset in ((v, s) for v in ("joint", "jointbal") for s in JOINT_SUBSETS):
            name = f"fold{fold}_{variant}_{subset}"
            train = {
                "experiment": {"name": name, "batch_name": f"kfold{fold}"},
                "paths": {"batch_root": str(DATA / f"fold{fold}"), "output_dir": str(RESULTS / name / "train"),
                          "pretrained_weights": None},
                "datasets": {"train": f"{variant}_{subset}", "val": None},
                "model": MODEL,
                "training": {"max_iter": 8000, "warmup_iter": 300, "batch_size": 8, "base_lr": 0.0025,
                             "roi_batch_size": 512, "weight_decay": 0.0001, "eval_period": 0,
                             "checkpoint_period": 4000, "solver_steps_ratio": [0.6667, 0.8889],
                             "solver_gamma": 0.1},
                "system": {"device": "cuda:0", "seed": 42, "use_wandb": False},
            }
            yaml.safe_dump(train, open(CONFIGS / f"train_{name}.yaml", "w"), sort_keys=False)
            for split in TESTS:
                yaml.safe_dump(test_config(name, fold, RESULTS / name / "train/model_final.pth",
                                           RESULTS / name / f"test_{split}", split),
                               open(CONFIGS / f"test_{name}_{split}.yaml", "w"), sort_keys=False)


if __name__ == "__main__":
    main()
