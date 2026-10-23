"""Train/test configs for the domain-randomised synthetic arm.

The other arms chase realism: measured petal colour, a fitted tint, a sky
pool picked to match the camera. This arm goes the other way. v3 procedural is
re-rendered with every flower drawing its own petal shader (--material-dr:
roughness, subsurface, transmission, specular, sheen over wide ranges), a
petal tint far wider than the real one (results/colour/petal_tint_dr.json),
the wider Poly Haven sky pool and a wider exposure range. If it pretrains as
well as v3 or better, variation matters more than realism for this task.
The model is trained with v3's recipe on a batch cut to v3's 1830 tiles and
scored untouched on the k-fold folds; the fine-tunes from it are the 'dr'
init in make_real_kfold_configs.py.
"""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "experiments/configs/dr"
RESULTS = ROOT / "results/dr"


def main():
    CONFIGS.mkdir(parents=True, exist_ok=True)
    base = yaml.safe_load(open(ROOT / "experiments/configs/scenario_ab/train_basler_fair_procedural.yaml"))
    c = dict(base)
    c["experiment"] = {"name": "dr_procedural_train", "batch_name": "dr"}
    c["paths"] = {"batch_root": str(ROOT / "data/processed/dr_procedural"), "output_dir": str(RESULTS / "train"),
                  "pretrained_weights": None}
    c["system"] = {**base["system"], "device": "cuda:0", "use_wandb": False}
    yaml.safe_dump(c, open(CONFIGS / "train.yaml", "w"), sort_keys=False)
    for k in range(3):
        for split in ("real_test_interior", "real_test"):
            t = {"experiment": {"name": f"dr_fold{k}_{split}", "batch_name": f"kfold{k}"},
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
