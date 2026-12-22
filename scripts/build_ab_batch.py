"""Turn a BlenderProc dataset into a Detectron2 batch root, for one A/B arm.

`register_datasets.register_batch` expects `<batch_root>/annotations/<split>.json`
beside `<batch_root>/<split>/` image directories, so this splits one generated
dataset into train/val/test and lays it out that way.

The split is by *camera pose*, not by tile. Tiles from one pose overlap each
other by 128 px and see the same flowers from the same angle, so splitting them
at random would put near-duplicates of a training tile into validation and make
the model look better than it is. Tile filenames carry no pose id, so poses are
recovered from the tile metadata the generator writes alongside them.

Both arms of a comparison must be built with the same seed, so that any
difference in the result comes from the meshes rather than from which frames
happened to land in which split.
"""

import argparse
import json
import random
import shutil
from collections import defaultdict
from pathlib import Path


def pose_of(image_record, tile_meta):
    """Recover which camera pose a tile came from."""
    name = Path(image_record["file_name"]).name
    if name in tile_meta:
        return tile_meta[name]
    # Fall back to the frame index the writer encodes in the filename.
    stem = Path(name).stem
    digits = "".join(c for c in stem if c.isdigit())
    return digits[:4] if digits else stem


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, help="BlenderProc output dir")
    parser.add_argument("--out", required=True, help="batch root to create")
    parser.add_argument("--prefix", default="synthetic")
    parser.add_argument("--val-frac", type=float, default=0.12)
    parser.add_argument("--test-frac", type=float, default=0.08)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    dataset = Path(args.dataset)
    coco = json.loads((dataset / "coco_annotations.json").read_text())

    # tile_metadata.json lists one record per tile carrying its pose_idx, in the
    # same order the COCO images were written, but without filenames -- so the
    # two are matched positionally. The count check is what makes that safe: if
    # the writer ever changes and the lists fall out of step, this stops rather
    # than silently splitting on a wrong grouping.
    tile_meta = {}
    meta_path = dataset / "tile_metadata.json"
    if meta_path.exists():
        raw = json.loads(meta_path.read_text())
        tiles = raw if isinstance(raw, list) else raw.get("tiles", [])
        if len(tiles) == len(coco["images"]):
            for image, tile in zip(coco["images"], tiles):
                pose = tile.get("pose_idx")
                if pose is not None:
                    tile_meta[Path(image["file_name"]).name] = f"pose{pose}"
        else:
            raise SystemExit(
                f"tile_metadata has {len(tiles)} records but the COCO file has "
                f"{len(coco['images'])} images; cannot map tiles to poses",
            )

    by_pose = defaultdict(list)
    for image in coco["images"]:
        by_pose[pose_of(image, tile_meta)].append(image)

    poses = sorted(by_pose)
    random.Random(args.seed).shuffle(poses)
    n_val = max(1, round(len(poses) * args.val_frac))
    n_test = max(1, round(len(poses) * args.test_frac))
    groups = {
        f"{args.prefix}_val": poses[:n_val],
        f"{args.prefix}_test": poses[n_val : n_val + n_test],
        f"{args.prefix}_train": poses[n_val + n_test :],
    }

    out = Path(args.out)
    (out / "annotations").mkdir(parents=True, exist_ok=True)
    by_image = defaultdict(list)
    for annotation in coco["annotations"]:
        by_image[annotation["image_id"]].append(annotation)

    print(f"{len(poses)} poses -> " + ", ".join(f"{k}:{len(v)}" for k, v in groups.items()))
    for split, split_poses in groups.items():
        images, annotations = [], []
        (out / split).mkdir(parents=True, exist_ok=True)
        for pose in split_poses:
            for image in by_pose[pose]:
                source = dataset / "images" / Path(image["file_name"]).name
                if not source.exists():
                    matches = list((dataset / "images").rglob(Path(image["file_name"]).name))
                    if not matches:
                        continue
                    source = matches[0]
                shutil.copy2(source, out / split / source.name)
                record = dict(image, file_name=source.name)
                images.append(record)
                annotations.extend(by_image[image["id"]])
        payload = {
            "images": images,
            "annotations": annotations,
            "categories": [{"id": 1, "name": "appleflower", "supercategory": "flower"}],
        }
        (out / "annotations" / f"{split}.json").write_text(json.dumps(payload))
        print(f"  {split:<22} {len(images):5d} tiles  {len(annotations):6d} instances")


if __name__ == "__main__":
    main()
