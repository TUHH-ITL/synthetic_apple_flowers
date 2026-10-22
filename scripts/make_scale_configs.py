"""Train/test configs for the synthetic data volume study.

Does more synthetic data make a better pretraining start? v3 procedural
(70 camera poses, training split cut to 1830 tiles, 8000 iterations) is
re-rendered with 140 and 280 poses from the same orchard, seed and tint, and
every tile is kept. Training length scales with the data (16000 and 32000
iterations), so each model sees its tiles as often as v3 saw its own. Each
model is scored untouched on the three real k-fold test folds; the fine-tuning
runs from it are the 'scale2' / 'scale4' inits in make_real_kfold_configs.py.
"""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "experiments/configs/scale"
RESULTS = ROOT / "results/scale"
SCALES = {2: 16000, 4: 32000}


def main():
    CONFIGS.mkdir(parents=True, exist_ok=True)
    base = yaml.safe_load(open(ROOT / "experiments/configs/scenario_ab/train_basler_fair_procedural.yaml"))
    for s, iters in SCALES.items():
        c = dict(base)
        c["experiment"] = {"name": f"scale{s}_procedural_train", "batch_name": f"scale{s}"}
        c["paths"] = {"batch_root": str(ROOT / f"data/processed/scale{s}_procedural"),
                      "output_dir": str(RESULTS / f"x{s}/train"), "pretrained_weights": None}
        c["training"] = {**base["training"], "max_iter": iters, "checkpoint_period": iters // 2,
                         "eval_period": iters // 8}
        c["system"] = {**base["system"], "device": "cuda:0", "use_wandb": False}
        yaml.safe_dump(c, open(CONFIGS / f"train_x{s}.yaml", "w"), sort_keys=False)
        for k in range(3):
            for split in ("real_test_interior", "real_test"):
                t = {"experiment": {"name": f"scale{s}_fold{k}_{split}", "batch_name": f"kfold{k}"},
                     "paths": {"batch_root": str(ROOT / f"data/processed/basler_kfold/fold{k}"),
                               "model_weights": str(RESULTS / f"x{s}/train/model_final.pth"),
                               "output_dir": str(RESULTS / f"x{s}/test_fold{k}_{split}")},
                     "datasets": {"test": split},
                     "model": {"config_file": base["model"]["config_file"], "num_classes": 1,
                               "roi_batch_size_per_image": 512},
                     "system": {"device": "cuda:0"}}
                yaml.safe_dump(t, open(CONFIGS / f"test_x{s}_fold{k}_{split}.yaml", "w"), sort_keys=False)


if __name__ == "__main__":
    main()
