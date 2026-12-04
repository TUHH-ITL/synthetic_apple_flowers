"""Train/test configs for pretraining on procedural and artist flowers together.

data/processed/mix_proc_art (scripts/merge_batches.py) holds v3 procedural's
1830 and v4B artist's 1606 training tiles. If the artist's flower shapes add
variety the generator lacks, this beats the 2x procedural scale arm of about
the same size (3719 tiles), whose recipe it uses: 16000 iterations. Scored
untouched on the k-fold folds; fine-tuned from as the 'mix' init in
make_real_kfold_configs.py.

The 'mix4' variant (data/processed/mix4_proc_art) scales the same idea up:
4x procedural (7307 tiles) plus both artist batches A and B (3212 tiles),
on the 4x scale arm's 32000-iteration recipe, so it is compared with scale4.
"""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "experiments/configs/mix"
RESULTS = ROOT / "results/mix"
VARIANTS = {  # name: (batch, scale arm recipe, configs dir, results dir)
    "mix": ("mix_proc_art", "train_x2.yaml", CONFIGS, RESULTS),
    "mix4": ("mix4_proc_art", "train_x4.yaml", ROOT / "experiments/configs/mix4", ROOT / "results/mix4"),
}


def main():
    for name, (batch, recipe, configs, results) in VARIANTS.items():
        write(name, batch, recipe, configs, results)


def write(name, batch, recipe, CONFIGS, RESULTS):
    CONFIGS.mkdir(parents=True, exist_ok=True)
    c = yaml.safe_load(open(ROOT / "experiments/configs/scale" / recipe))
    c["experiment"] = {"name": f"{name}_proc_art_train", "batch_name": name}
    c["paths"] = {"batch_root": str(ROOT / "data/processed" / batch), "output_dir": str(RESULTS / "train"),
                  "pretrained_weights": None}
    c["training"]["eval_period"] = 0
    yaml.safe_dump(c, open(CONFIGS / "train.yaml", "w"), sort_keys=False)
    for k in range(3):
        for split in ("real_test_interior", "real_test"):
            t = {"experiment": {"name": f"{name}_fold{k}_{split}", "batch_name": f"kfold{k}"},
                 "paths": {"batch_root": str(ROOT / f"data/processed/basler_kfold/fold{k}"),
                           "model_weights": str(RESULTS / "train/model_final.pth"),
                           "output_dir": str(RESULTS / f"test_fold{k}_{split}")},
                 "datasets": {"test": split},
                 "model": {"config_file": c["model"]["config_file"], "num_classes": 1,
                           "roi_batch_size_per_image": 512},
                 "system": {"device": "cuda:0"}}
            yaml.safe_dump(t, open(CONFIGS / f"test_fold{k}_{split}.yaml", "w"), sort_keys=False)


if __name__ == "__main__":
    main()
