"""Joint synthetic + real training splits for the real k-fold folds.

The alternative to pretraining on synthetic and fine-tuning on real is to
train once on both. For each fold and real subset this writes a split
joint_<subset> into the fold's batch: the subset's real tiles (with their
augmented copies) plus every v3 procedural synthetic training tile, images
symlinked, ids renumbered. Trained from COCO weights with the synthetic recipe,
it is scored on the same fold test splits as the two-stage runs.

A single real frame is 64-268 tiles against 1830 synthetic ones, so plain
concatenation mostly trains on synthetic. jointbal_<subset> repeats the real
tiles (whole copies, rounded) until they are about as many as the synthetic.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KFOLD = ROOT / "data/processed/basler_kfold"
SYN = ROOT / "data/processed/fair_basler_procedural"
SUBSETS = ["train_1f_a", "train_1f_b", "train_3f", "train_all"]


def load(path, image_dir):
    coco = json.load(open(path))
    return coco, Path(image_dir)


def main():
    syn, syn_dir = load(SYN / "annotations/synthetic_train.json", SYN / "synthetic_train")
    for k in range(3):
        fold = KFOLD / f"fold{k}"
        for subset, balanced in ((s, b) for s in SUBSETS for b in (False, True)):
            real, real_dir = load(fold / f"annotations/{subset}.json", fold / subset)
            repeat = max(1, round(len(syn["images"]) / len(real["images"]))) if balanced else 1
            split = f"{'jointbal' if balanced else 'joint'}_{subset}"
            out_dir = fold / split
            out_dir.mkdir(exist_ok=True)
            images, anns = [], []
            for prefix, coco, src in [("real_", real, real_dir)] * repeat + [("syn_", syn, syn_dir)]:
                by_image = {}
                for a in coco["annotations"]:
                    by_image.setdefault(a["image_id"], []).append(a)
                for im in coco["images"]:
                    name = prefix + Path(im["file_name"]).name
                    link = out_dir / name
                    if not link.exists():
                        link.symlink_to((src / im["file_name"]).resolve())
                    new_id = len(images)
                    images.append({"id": new_id, "file_name": name, "width": im["width"], "height": im["height"]})
                    for a in by_image.get(im["id"], []):
                        anns.append({**a, "id": len(anns), "image_id": new_id, "category_id": 1})
            json.dump({"images": images, "annotations": anns, "categories": real["categories"]},
                      open(fold / f"annotations/{split}.json", "w"))
            print(f"fold{k} {split}: {len(real['images'])} real x{repeat} + {len(syn['images'])} synthetic tiles, "
                  f"{len(anns)} instances")


if __name__ == "__main__":
    main()
