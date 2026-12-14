"""Repeat the synthetic arms with more training seeds, for error bars.

Every synthetic-vs-synthetic conclusion so far (v3 vs fair_v4 sky pools,
procedural vs artist, the receptacle labels) rests on one training run per arm,
while differences of 0.5-1.5 AP decide them. Each arm is retrained here with
seeds 43 and 44 on its unchanged dataset and scored on the old real test split
and, untouched, on the three real k-fold test folds.
"""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "experiments/configs/scenario_ab"
CONFIGS = ROOT / "experiments/configs/seeds"
RESULTS = ROOT / "results/seeds"
ARMS = ["fair_procedural", "fair_artist", "fair4_A_procedural", "fair4_A_artist", "fair4_B_procedural",
        "fair4_B_artist", "fair_procedural_recnone", "fair_procedural_recoccluding",
        "fair_artist_recnone", "fair_artist_recoccluding"]
SEEDS = [43, 44]
TESTS = {"basler_interior": (ROOT / "data/processed/basler_batch", "real", "real_test_interior")}
TESTS.update({f"kfold{k}_interior": (ROOT / f"data/processed/basler_kfold/fold{k}", f"kfold{k}", "real_test_interior")
              for k in range(3)})


def main():
    CONFIGS.mkdir(parents=True, exist_ok=True)
    for arm in ARMS:
        base = yaml.safe_load(open(SRC / f"train_basler_{arm}.yaml"))
        for seed in SEEDS:
            name = f"{arm}_s{seed}"
            c = dict(base)
            c["experiment"] = {**base["experiment"], "name": f"{name}_train"}
            c["paths"] = {**base["paths"], "output_dir": str(RESULTS / name / "train")}
            c["system"] = {**base["system"], "device": "cuda:0", "seed": seed, "use_wandb": False}
            yaml.safe_dump(c, open(CONFIGS / f"train_{name}.yaml", "w"), sort_keys=False)
            for test, (root, batch, split) in TESTS.items():
                t = {"experiment": {"name": f"{name}_{test}", "batch_name": batch},
                     "paths": {"batch_root": str(root), "model_weights": str(RESULTS / name / "train/model_final.pth"),
                               "output_dir": str(RESULTS / name / f"test_{test}")},
                     "datasets": {"test": split},
                     "model": {"config_file": base["model"]["config_file"], "num_classes": 1,
                               "roi_batch_size_per_image": 512},
                     "system": {"device": "cuda:0"}}
                yaml.safe_dump(t, open(CONFIGS / f"test_{name}_{test}.yaml", "w"), sort_keys=False)


if __name__ == "__main__":
    main()
