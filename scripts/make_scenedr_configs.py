"""Train/test configs for v3 procedural rendered with randomised bark and leaves.

data/processed/scenedr_procedural is v3 procedural re-rendered with
--bark-library assets/bark_library --leaf-dr: every camera pose gives each
tree one of six bark texture sets (beech plus five Poly Haven CC0 barks) with
a hue/saturation/value jitter, and redraws the leaf material's colour and
roughness per tree. Same orchard, poses, seed and size as v3 procedural, so it
asks whether variety in the flowers' surroundings helps detection. Trained
with v3's recipe, scored untouched on each fold and fine-tuned from as the
'scenedr' init in make_real_kfold_configs.py.
"""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "experiments/configs/scenedr"
RESULTS = ROOT / "results/scenedr"


def main():
    CONFIGS.mkdir(parents=True, exist_ok=True)
    base = yaml.safe_load(open(ROOT / "experiments/configs/scenario_ab/train_basler_fair_procedural.yaml"))
    c = dict(base)
    c["experiment"] = {"name": "scenedr_procedural_train", "batch_name": "scenedr"}
    c["paths"] = {"batch_root": str(ROOT / "data/processed/scenedr_procedural"),
                  "output_dir": str(RESULTS / "train"), "pretrained_weights": None}
    c["system"] = {**base["system"], "device": "cuda:0", "use_wandb": False}
    yaml.safe_dump(c, open(CONFIGS / "train.yaml", "w"), sort_keys=False)
    for k in range(3):
        for split in ("real_test_interior", "real_test"):
            t = {"experiment": {"name": f"scenedr_fold{k}_{split}", "batch_name": f"kfold{k}"},
                 "paths": {"batch_root": str(ROOT / f"data/processed/basler_kfold/fold{k}"),
                           "model_weights": str(RESULTS / "train/model_final.pth"),
                           "output_dir": str(RESULTS / f"test_fold{k}_{split}")},
                 "datasets": {"test": split},
                 "model": {"config_file": base["model"]["config_file"], "num_classes": 1,
                           "roi_batch_size_per_image": 512},
                 "system": {"device": "cuda:0"}}
            yaml.safe_dump(t, open(CONFIGS / f"test_fold{k}_{split}.yaml", "w"), sort_keys=False)


if __name__ == "__main__":
    main()
