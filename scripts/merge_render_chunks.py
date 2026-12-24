"""Join generate_dataset.py outputs rendered as --pose-range slices into one.

The artist scene leaks host memory with every pose and cannot finish 70 poses
in one process, so it is rendered in slices, each a fresh process over the same
orchard, seed and --num-images. The slices draw every pose and render only
their own, so concatenating them in pose order reproduces a single full run:
images and distance maps are renumbered consecutively, COCO image and
annotation ids offset, and tile_metadata and petal_groups appended in the same
order, which is what build_ab_batch.py relies on to match tiles to poses.

    python scripts/merge_render_chunks.py --out results/x/ds \\
        results/x/ds_chunk00 results/x/ds_chunk10 ...
"""

import argparse
import json
import shutil
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("chunks", nargs="+", help="slice output dirs, in pose order")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    out = Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=False)
    merged = None
    tiles = []
    groups = []
    meta_head = None
    frame = 0
    annotation_id = 1  # BlenderProc numbers annotations from 1
    for chunk in map(Path, args.chunks):
        coco = json.loads((chunk / "coco_annotations.json").read_text())
        meta = json.loads((chunk / "tile_metadata.json").read_text())
        if len(meta["tiles"]) != len(coco["images"]):
            raise SystemExit(f"{chunk}: {len(meta['tiles'])} tiles against {len(coco['images'])} images")
        if merged is None:
            merged = {k: coco[k] for k in ("info", "licenses", "categories")}
            merged["images"], merged["annotations"] = [], []
            meta_head = {k: v for k, v in meta.items() if k != "tiles"}
        remap = {}
        for image in sorted(coco["images"], key=lambda i: i["id"]):
            name = f"{frame:06d}.png"
            shutil.copy2(chunk / image["file_name"], out / "images" / name)
            for suffix in (".npy", "_vis.png"):
                src = chunk / "distance" / f"{Path(image['file_name']).stem}{suffix}"
                if src.exists():
                    (out / "distance").mkdir(exist_ok=True)
                    shutil.copy2(src, out / "distance" / f"{frame:06d}{suffix}")
            for masks in ("wood_masks", "obstacle_masks"):  # --wood-masks / --obstacle-masks, named by tile
                src = chunk / masks / f"{Path(image['file_name']).stem}.png"
                if src.exists():
                    (out / masks).mkdir(exist_ok=True)
                    shutil.copy2(src, out / masks / name)
            remap[image["id"]] = frame
            merged["images"].append({**image, "id": frame, "file_name": f"images/{name}"})
            frame += 1
        for annotation in coco["annotations"]:
            merged["annotations"].append({**annotation, "id": annotation_id, "image_id": remap[annotation["image_id"]]})
            annotation_id += 1
        tiles += meta["tiles"]
        groups_path = chunk / "petal_groups.json"
        if groups_path.exists():
            for g in json.loads(groups_path.read_text()):
                groups.append({**g, "frame": remap[g["frame"]]})
        print(f"  {chunk}: {len(coco['images'])} tiles, {len(coco['annotations'])} instances")

    (out / "coco_annotations.json").write_text(json.dumps(merged))
    (out / "tile_metadata.json").write_text(json.dumps({**meta_head, "tiles": tiles}, indent=2))
    if groups:
        (out / "petal_groups.json").write_text(json.dumps(groups))
    print(f"merged {frame} tiles, {annotation_id - 1} instances -> {out}")


if __name__ == "__main__":
    main()
