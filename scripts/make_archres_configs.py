"""Input resolution and backbone on the real k-fold folds.

Two deployable levers, each checked for whether the synthetic start keeps its
advantage. The deployed pipeline cuts frames into 640 px tiles and the
detector enlarges each to MIN_SIZE_TEST (800 by default); flowers are small
(APs ~10 against APm ~29), so:

  r50_1024, r50_1280   Mask R-CNN R50-FPN, tiles enlarged to 1024 / 1280 px
                       for training (multi-scale band below that) and testing
  r101, x101           R101-FPN and X101-32x8d-FPN at the default 800 px

Per variant two starts: 'coco' (that variant's COCO weights) and 'syn' (those
weights first trained on v3 procedural synthetic with the v3 recipe, under the
same variant, then scored untouched). Both are fine-tuned on 1, 1, 3 and all
frames of each fold with the k-fold recipe. Variants too large for batch 8 on
24 GB run batch 4 at half the learning rate and twice the iterations, so every
run still sees the same number of images.

Second round, the Orin candidates: R50 at 1024 px pretrained on the 4x
procedural batch (32000 iterations, as scale4) instead of v3, with the plain
mask head (r50_1024_s4) and with PointRend's point-refined mask head
(pr_1024_s4, whose 'coco' start is COCO PointRend). r50_1024_s4's 'coco'
start would repeat r50_1024_coco, so it has none.
"""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "experiments/configs/archres"
RESULTS = ROOT / "results/archres"
DATA = ROOT / "data/processed/basler_kfold"
SYN = ROOT / "data/processed/fair_basler_procedural"
SYN4 = ROOT / "data/processed/scale4_procedural"
R50 = "COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml"
VARIANTS = {
    "r50_1024": {"config": R50, "size": 1024, "half_batch": False},
    "r50_1280": {"config": R50, "size": 1280, "half_batch": True},
    "r101": {"config": "COCO-InstanceSegmentation/mask_rcnn_R_101_FPN_3x.yaml", "size": None, "half_batch": False},
    "x101": {"config": "COCO-InstanceSegmentation/mask_rcnn_X_101_32x8d_FPN_3x.yaml", "size": None,
             "half_batch": True},
    "r50_1024_s4": {"config": R50, "size": 1024, "half_batch": False, "syn": SYN4, "syn_iters": 32000,
                    "inits": ("syn",)},
    "pr_1024_s4": {"config": R50, "size": 1024, "half_batch": False, "syn": SYN4, "syn_iters": 32000,
                   "pointrend": True},
}
SUBSETS = {"train_1f_a": (1500, 100), "train_1f_b": (1500, 100), "train_3f": (3000, 200), "train_all": (6000, 300)}
TESTS = ["real_test_interior", "real_test"]


def input_block(size):
    if size is None:
        return {}
    band = list(range(size - 6 * 32, size + 1, 32))
    return {"min_size_train": band, "max_size_train": 2 * size, "min_size_test": size, "max_size_test": 2 * size}


def training(iters, warmup, half):
    k = 2 if half else 1
    return {"max_iter": iters * k, "warmup_iter": warmup * k, "batch_size": 8 // k, "base_lr": 0.0025 / k,
            "roi_batch_size": 512, "weight_decay": 0.0001, "eval_period": 0, "checkpoint_period": iters * k,
            "solver_steps_ratio": [0.6667, 0.8889], "solver_gamma": 0.1}


def model(v):
    m = {"config_file": v["config"], "num_classes": 1}
    if v.get("pointrend"):
        m["pointrend"] = True
    return m


def test(name, fold, weights, out, split, v):
    return {"experiment": {"name": f"{name}_{split}", "batch_name": f"kfold{fold}"},
            "paths": {"batch_root": str(DATA / f"fold{fold}"), "model_weights": str(weights), "output_dir": str(out)},
            "datasets": {"test": split},
            "model": {**model(v), "roi_batch_size_per_image": 512},
            "input": input_block(v["size"]), "system": {"device": "cuda:0"}}


def dump(c, path):
    yaml.safe_dump(c, open(path, "w"), sort_keys=False)


def main():
    CONFIGS.mkdir(parents=True, exist_ok=True)
    for vname, v in VARIANTS.items():
        pre = RESULTS / f"{vname}_syn_pretrain"
        dump({"experiment": {"name": f"{vname}_syn_pretrain", "batch_name": "archres_syn"},
              "paths": {"batch_root": str(v.get("syn", SYN)), "output_dir": str(pre / "train"), "pretrained_weights": None},
              "datasets": {"train": "synthetic_train", "val": None},
              "model": model(v),
              "input": input_block(v["size"]),
              "training": {**training(v.get("syn_iters", 8000), 300, v["half_batch"]),
                           "checkpoint_period": v.get("syn_iters", 8000) // 2},
              "system": {"device": "cuda:0", "seed": 42, "use_wandb": False}},
             CONFIGS / f"train_{vname}_syn_pretrain.yaml")
        for k in range(3):
            for split in TESTS:
                dump(test(f"{vname}_syn_zeroshot_fold{k}", k, pre / "train/model_final.pth",
                          pre / f"test_fold{k}_{split}", split, v),
                     CONFIGS / f"test_{vname}_syn_pretrain_fold{k}_{split}.yaml")
            for init in v.get("inits", ("coco", "syn")):
                weights = None if init == "coco" else str(pre / "train/model_final.pth")
                for subset, (iters, warmup) in SUBSETS.items():
                    name = f"fold{k}_{vname}_{init}_{subset}"
                    dump({"experiment": {"name": name, "batch_name": f"kfold{k}"},
                          "paths": {"batch_root": str(DATA / f"fold{k}"), "output_dir": str(RESULTS / name / "train"),
                                    "pretrained_weights": weights},
                          "datasets": {"train": subset, "val": None},
                          "model": model(v),
                          "input": input_block(v["size"]),
                          "training": training(iters, warmup, v["half_batch"]),
                          "system": {"device": "cuda:0", "seed": 42, "use_wandb": False}},
                         CONFIGS / f"train_{name}.yaml")
                    for split in TESTS:
                        dump(test(name, k, RESULTS / name / "train/model_final.pth", RESULTS / name / f"test_{split}",
                                  split, v), CONFIGS / f"test_{name}_{split}.yaml")


if __name__ == "__main__":
    main()
