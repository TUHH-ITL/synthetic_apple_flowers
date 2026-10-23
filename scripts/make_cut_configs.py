"""Train/test configs for v3 procedural with CUT-translated training tiles.

Per fold k, data/processed/cut{k}_procedural (scripts/cut_translation.py)
holds the v3 training tiles translated towards that fold's real training
frames. The model is trained with v3's recipe, scored untouched on fold k, and
fine-tuned from as the 'cut' init in make_real_kfold_configs.py.
"""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "experiments/configs/cut"
RESULTS = ROOT / "results/cut"


def main():
    CONFIGS.mkdir(parents=True, exist_ok=True)
    base = yaml.safe_load(open(ROOT / "experiments/configs/scenario_ab/train_basler_fair_procedural.yaml"))
    for k in range(3):
        c = dict(base)
        c["experiment"] = {"name": f"cut{k}_procedural_train", "batch_name": f"cut{k}"}
        c["paths"] = {"batch_root": str(ROOT / f"data/processed/cut{k}_procedural"),
                      "output_dir": str(RESULTS / f"fold{k}/train"), "pretrained_weights": None}
        c["system"] = {**base["system"], "device": "cuda:0", "use_wandb": False}
        yaml.safe_dump(c, open(CONFIGS / f"train_fold{k}.yaml", "w"), sort_keys=False)
        for split in ("real_test_interior", "real_test"):
            t = {"experiment": {"name": f"cut{k}_zeroshot_{split}", "batch_name": f"kfold{k}"},
                 "paths": {"batch_root": str(ROOT / f"data/processed/basler_kfold/fold{k}"),
                           "model_weights": str(RESULTS / f"fold{k}/train/model_final.pth"),
                           "output_dir": str(RESULTS / f"fold{k}/test_{split}")},
                 "datasets": {"test": split},
                 "model": {"config_file": base["model"]["config_file"], "num_classes": 1,
                           "roi_batch_size_per_image": 512},
                 "system": {"device": "cuda:0"}}
            yaml.safe_dump(t, open(CONFIGS / f"test_fold{k}_{split}.yaml", "w"), sort_keys=False)


if __name__ == "__main__":
    main()
