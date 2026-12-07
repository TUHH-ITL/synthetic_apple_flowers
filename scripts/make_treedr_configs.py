"""Train/test configs for procedural flowers on gnarlier trees under blown-out skies.

data/processed/treedr_procedural is rendered from results/treedr/orchard_procedural.blend,
a 2x4 orchard generated with --tree-dr (per tree: thicker trunk and scaffolds,
thicker twigs, a fourth level of more and shorter spurs, more crooked wood),
with --sky-blowout 0.4 (camera-ray sky 3-12x brighter on 40 % of poses).
Same poses, seed, size and recipe as v3 procedural otherwise. It asks whether
the synthetic-only model's false detections on bark, branch forks and sky
(scripts/analysis/error_analysis.py) come from tree geometry and sky exposure.
Fine-tuned from as the 'treedr' init in make_real_kfold_configs.py.
"""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "experiments/configs/treedr"
RESULTS = ROOT / "results/treedr"


def main():
    CONFIGS.mkdir(parents=True, exist_ok=True)
    base = yaml.safe_load(open(ROOT / "experiments/configs/scenario_ab/train_basler_fair_procedural.yaml"))
    c = dict(base)
    c["experiment"] = {"name": "treedr_procedural_train", "batch_name": "treedr"}
    c["paths"] = {"batch_root": str(ROOT / "data/processed/treedr_procedural"),
                  "output_dir": str(RESULTS / "train"), "pretrained_weights": None}
    c["system"] = {**base["system"], "device": "cuda:0", "use_wandb": False}
    yaml.safe_dump(c, open(CONFIGS / "train.yaml", "w"), sort_keys=False)
    for k in range(3):
        for split in ("real_test_interior", "real_test"):
            t = {"experiment": {"name": f"treedr_fold{k}_{split}", "batch_name": f"kfold{k}"},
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
