"""Cut one A/B arm's training split down to the other arm's tile count.

The two arms do not survive harmonisation at the same rate. Artist masks
fragment less often than procedural ones, so fewer artist tiles trip the
`max_mask_fragments` cap: the v2 build kept 609 artist training tiles against
459 procedural ones, and 5916 instances against 2788. Training on that as it
stands hands the artist arm 2.1x the supervision, and a win would then be
unattributable -- better meshes and more data would be the same number.

So the larger arm is subsampled to the smaller arm's tile count. Tiles are
drawn across all poses rather than by dropping whole poses, because the poses
are what give the split its viewpoint variety and there are only 28 of them.

What this cannot equalise is instances per tile: the artist arm carries 10.0
against the procedural arm's 6.2, because its blossoms survive as single
pieces more often. That is the geometry under test, not a sampling artefact,
and removing it would mean discarding the effect being measured.

The withheld tiles are listed in the output so a later run can audit what was
dropped, and the annotation file is rewritten in place -- the image files stay
on disk, unreferenced.
"""

import argparse
import json
import random
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-root", required=True, help="batch root to shrink")
    parser.add_argument("--split", default="synthetic_train")
    parser.add_argument("--target-tiles", type=int, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    ann_path = Path(args.batch_root) / "annotations" / f"{args.split}.json"
    coco = json.loads(ann_path.read_text())

    images = coco["images"]
    if len(images) <= args.target_tiles:
        print(f"{ann_path.name}: {len(images)} tiles already <= {args.target_tiles}, untouched")
        return

    keep = sorted(
        random.Random(args.seed).sample(range(len(images)), args.target_tiles),
    )
    keep_images = [images[i] for i in keep]
    keep_ids = {image["id"] for image in keep_images}
    keep_annotations = [a for a in coco["annotations"] if a["image_id"] in keep_ids]

    withheld = [images[i]["file_name"] for i in range(len(images)) if i not in set(keep)]

    coco["images"] = keep_images
    coco["annotations"] = keep_annotations
    ann_path.write_text(json.dumps(coco))

    record = ann_path.with_name(f"{args.split}_withheld.json")
    record.write_text(
        json.dumps(
            {
                "target_tiles": args.target_tiles,
                "seed": args.seed,
                "withheld_tiles": withheld,
            },
            indent=2,
        ),
    )

    print(
        f"{ann_path.name}: {len(keep_images)} tiles, {len(keep_annotations)} instances "
        f"({len(withheld)} tiles withheld, listed in {record.name})",
    )


if __name__ == "__main__":
    main()
