"""Merge the training splits of synthetic batches into one batch.

Used for the procedural + artist pretraining arm: v3 procedural and v4B
artist, each 1830 training tiles, become one 3660-tile batch, comparable with
the 2x procedural scale arm of the same size. Images are symlinked under a
per-source prefix so file names cannot collide; validation and test splits
come from the first source.

    python scripts/merge_batches.py OUT SRC [SRC ...]
"""
import json
import sys
from pathlib import Path


def main(out, sources):
    out = Path(out)
    (out / "annotations").mkdir(parents=True, exist_ok=True)
    (out / "synthetic_train").mkdir(exist_ok=True)
    merged = {"images": [], "annotations": [], "categories": None}
    for n, src in enumerate(map(Path, sources)):
        coco = json.load(open(src / "annotations/synthetic_train.json"))
        merged["categories"] = merged["categories"] or coco["categories"]
        id_map = {}
        for im in coco["images"]:
            new = dict(im, id=len(merged["images"]), file_name=f"s{n}_{im['file_name']}")
            id_map[im["id"]] = new["id"]
            merged["images"].append(new)
            link = out / "synthetic_train" / new["file_name"]
            if not link.exists():
                link.symlink_to((src / "synthetic_train" / im["file_name"]).resolve())
        for a in coco["annotations"]:
            merged["annotations"].append(dict(a, id=len(merged["annotations"]) + 1, image_id=id_map[a["image_id"]]))
    json.dump(merged, open(out / "annotations/synthetic_train.json", "w"))
    first = Path(sources[0])
    for split in ("synthetic_val", "synthetic_test"):
        (out / f"annotations/{split}.json").write_text((first / f"annotations/{split}.json").read_text())
        if not (out / split).exists():
            (out / split).symlink_to((first / split).resolve())
    print(f"{len(merged['images'])} tiles, {len(merged['annotations'])} instances -> {out}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
