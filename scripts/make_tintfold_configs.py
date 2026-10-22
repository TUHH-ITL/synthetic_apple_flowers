"""Train/test configs for v3 procedural re-rendered with per-fold petal tints.

Each fold k gets its own render (results/tintfold/ds_fold{k}, tint from
results/colour/petal_tint_basler_fold{k}.json), batch
(data/processed/tintfold{k}_procedural, matched to v3's 1830 training tiles)
and synthetic model (results/tintfold/fold{k}/train), trained with v3's recipe.
That model is scored untouched on its own fold here; the fine-tuning runs from
it are the 'tint' init in scripts/make_real_kfold_configs.py.

The artist variant does the same for fair v4 B artist (sky pool B, the artist
library's own tint refitted per fold, batch matched to v4's 1606 tiles), under
results/tintfold_artist and the 'tintart' init.
"""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "experiments/configs/tintfold"


VARIANTS = {"procedural": ("train_basler_fair_procedural.yaml", ""),
            "artist": ("train_basler_fair4_B_artist.yaml", "_artist")}


def main():
    for variant, (src, suffix) in VARIANTS.items():
        write(variant, yaml.safe_load(open(ROOT / "experiments/configs/scenario_ab" / src)), suffix)


def write(variant, base, suffix):
    CONFIGS.mkdir(parents=True, exist_ok=True)
    RES = ROOT / f"results/tintfold{suffix}"
    for k in range(3):
        c = dict(base)
        c["experiment"] = {"name": f"tintfold{k}_{variant}_train", "batch_name": f"tintfold{k}{suffix}"}
        c["paths"] = {"batch_root": str(ROOT / f"data/processed/tintfold{k}_{variant}"),
                      "output_dir": str(RES / f"fold{k}/train"), "pretrained_weights": None}
        c["system"] = {**base["system"], "device": "cuda:0", "use_wandb": False}
        yaml.safe_dump(c, open(CONFIGS / f"train_fold{k}{suffix}.yaml", "w"), sort_keys=False)
        for split in ("real_test_interior", "real_test"):
            t = {"experiment": {"name": f"tintfold{k}{suffix}_zeroshot_{split}", "batch_name": f"kfold{k}"},
                 "paths": {"batch_root": str(ROOT / f"data/processed/basler_kfold/fold{k}"),
                           "model_weights": str(RES / f"fold{k}/train/model_final.pth"),
                           "output_dir": str(RES / f"fold{k}/test_{split}")},
                 "datasets": {"test": split},
                 "model": {"config_file": base["model"]["config_file"], "num_classes": 1,
                           "roi_batch_size_per_image": 512},
                 "system": {"device": "cuda:0"}}
            yaml.safe_dump(t, open(CONFIGS / f"test_fold{k}{suffix}_{split}.yaml", "w"), sort_keys=False)


if __name__ == "__main__":
    main()
