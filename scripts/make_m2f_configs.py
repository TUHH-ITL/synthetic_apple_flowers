"""Mask2Former on the real k-fold folds: does the synthetic benefit carry over?

Same question as the Mask R-CNN k-fold (scripts/make_real_kfold_configs.py),
asked of Bhangale's Swin-B Mask2Former. Three starts:

  coco        Bhangale's Swin-B COCO-instance weights
  procedural  those weights trained on v3 procedural synthetic (20000 iter)
  artist      those weights trained on fair v4 B artist synthetic (20000 iter)

then fine-tuned per fold on 1, 1, 3 and all training frames with the recipe of
the earlier M2F runs (batch 1, lr 5e-5), its length scaled with the data, and
scored with model_final on the fold's test splits. The synthetic models are
also scored untouched.
"""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "experiments/configs/m2f_kfold"
RESULTS = ROOT / "results/m2f_kfold"
DATA = ROOT / "data/processed/basler_kfold"
SWIN = "/home/workstation/oskar/2025-transformers-for-apple-flower-segmentation-bhangale/weights/mask2former/swin_b/model_final_83d103.pkl"
PRETRAIN = {"procedural": ROOT / "data/processed/fair_basler_procedural",
            "artist": ROOT / "data/processed/fair4_basler_B_artist"}
SUBSETS = {"train_1f_a": 3000, "train_1f_b": 3000, "train_3f": 5000, "train_all": 10000}
TESTS = ["real_test_interior", "real_test"]
MODEL = {"num_classes": 1, "num_queries": 100}


def training(iters, warmup):
    return {"max_iter": iters, "warmup_iter": warmup, "batch_size": 1, "base_lr": 0.00005,
            "weight_decay": 0.00022, "backbone_multiplier": 0.48, "clip_value": 0.30, "eval_period": 0,
            "checkpoint_period": iters, "solver_steps_ratio": [0.6667, 0.8889], "solver_gamma": 0.1, "amp": True}


def test(name, batch, root, weights, out, split):
    return {"experiment": {"name": f"{name}_{split}", "batch_name": batch},
            "paths": {"batch_root": str(root), "model_weights": str(weights), "output_dir": str(out)},
            "datasets": {"test": split}, "model": MODEL, "system": {"device": "cuda:0", "use_wandb": False}}


def dump(c, path):
    yaml.safe_dump(c, open(path, "w"), sort_keys=False)


def main():
    CONFIGS.mkdir(parents=True, exist_ok=True)
    inits = {"coco": SWIN}
    for arm, root in PRETRAIN.items():
        out = RESULTS / f"pretrain_{arm}"
        dump({"experiment": {"name": f"m2f_pretrain_{arm}", "batch_name": f"m2fsyn_{arm}"},
              "paths": {"batch_root": str(root), "output_dir": str(out / "train"), "pretrained_weights": SWIN},
              "datasets": {"train": "synthetic_train", "val": None}, "model": MODEL,
              "training": training(20000, 242), "system": {"device": "cuda:0", "seed": 42, "use_wandb": False}},
             CONFIGS / f"train_pretrain_{arm}.yaml")
        inits[arm] = out / "train/model_final.pth"
        for k in range(3):
            for split in TESTS:
                dump(test(f"m2f_{arm}_zeroshot_fold{k}", f"kfold{k}", DATA / f"fold{k}", inits[arm],
                          out / f"test_fold{k}_{split}", split), CONFIGS / f"test_pretrain_{arm}_fold{k}_{split}.yaml")
    for k in range(3):
        for init, weights in inits.items():
            for subset, iters in SUBSETS.items():
                name = f"fold{k}_{init}_{subset}"
                dump({"experiment": {"name": f"m2f_{name}", "batch_name": f"kfold{k}"},
                      "paths": {"batch_root": str(DATA / f"fold{k}"), "output_dir": str(RESULTS / name / "train"),
                                "pretrained_weights": str(weights)},
                      "datasets": {"train": subset, "val": None}, "model": MODEL,
                      "training": training(iters, 100 if iters < 5000 else 242),
                      "system": {"device": "cuda:0", "seed": 42, "use_wandb": False}},
                     CONFIGS / f"train_{name}.yaml")
                for split in TESTS:
                    dump(test(f"m2f_{name}", f"kfold{k}", DATA / f"fold{k}", RESULTS / name / "train/model_final.pth",
                              RESULTS / name / f"test_{split}", split), CONFIGS / f"test_{name}_{split}.yaml")


if __name__ == "__main__":
    main()
