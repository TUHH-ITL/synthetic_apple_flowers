"""Apply a scenario's mask convention to a --raw-masks render, offline.

A raw render keeps the renderer's pixel-exact masks: nothing closed, no specks
dropped, no tiles condemned. That makes it the one artefact from which every
convention can be scored without rendering again, which matters because the
orchards take 40 minutes (procedural) to 100 minutes (artist) just to load.

This reconstructs a segmap per tile from the raw COCO masks and hands it to
`harmonize_annotations` itself, so what comes out is what a real build with
that scenario would write -- including the tile dropping, which is the part
that decides how much of the render survives. Reimplementing the reshaping
here would have let the two drift apart silently.

Reported per scenario: how many tiles and instances survive, the fragment
spread, and the instance density in instances per megapixel, which is the
number that has to match the hand-labelled reference (ZED 7.2, Basler 11.9).
"""

import argparse
import importlib.util
import json
import sys
import types
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from pycocotools import mask as maskutil
from scipy import ndimage


def load_generator():
    """Import generate_dataset for its mask functions, without BlenderProc.

    The module imports blenderproc, bpy and mathutils at import time and calls
    its own argument parser, neither of which exists or applies here. Stubbing
    the three and clearing argv is what lets this script share the exact
    reshaping code the renderer uses instead of a copy of it.
    """
    for name in ("blenderproc", "bpy", "mathutils"):
        sys.modules.setdefault(name, types.ModuleType(name))
    saved = sys.argv
    sys.argv = ["generate_dataset"]
    try:
        path = Path(__file__).resolve().parents[1] / "generate_dataset.py"
        spec = importlib.util.spec_from_file_location("generate_dataset", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.argv = saved
    return module


def decode(annotation, height, width):
    seg = annotation["segmentation"]
    if isinstance(seg, list):
        rle = maskutil.merge(maskutil.frPyObjects(seg, height, width))
    elif isinstance(seg["counts"], list):
        rle = maskutil.frPyObjects(seg, height, width)
    else:
        rle = seg
    return maskutil.decode(rle).astype(bool)


def build_frames(coco):
    """Rebuild one integer segmap per tile from the raw COCO masks."""
    dims = {i["id"]: (i["height"], i["width"]) for i in coco["images"]}
    by_image = defaultdict(list)
    for annotation in coco["annotations"]:
        by_image[annotation["image_id"]].append(annotation)

    segmaps, attr_maps, sizes = [], [], []
    for image in coco["images"]:
        height, width = dims[image["id"]]
        segmap = np.zeros((height, width), dtype=np.int32)
        attrs = []
        for idx, annotation in enumerate(by_image[image["id"]], start=1):
            segmap[decode(annotation, height, width)] = idx
            attrs.append({"idx": idx, "category_id": 1, "name": "raw"})
        segmaps.append(segmap)
        attr_maps.append(attrs)
        sizes.append((height, width))
    return segmaps, attr_maps, sizes


def score(module, coco, scenario, name):
    segmaps, attr_maps, sizes = build_frames(coco)
    config = dict(module.CONFIG)
    config.update(scenario)

    data = {
        "instance_segmaps": segmaps,
        "instance_attribute_maps": attr_maps,
        # harmonize_annotations drops whole tiles by filtering every list in
        # `data` of the same length, so these stand in for the parallel lists a
        # real build carries.
        "colors": [None] * len(segmaps),
        "tile_metadata": [{"pose_idx": 0} for _ in segmaps],
    }
    module.harmonize_annotations(data, config)

    frag = Counter()
    kept_instances = 0
    for segmap, attrs in zip(data["instance_segmaps"], data["instance_attribute_maps"]):
        for attr in attrs:
            if attr.get("category_id") != 1:
                continue
            mask = segmap == attr["idx"]
            if not mask.any():
                continue
            kept_instances += 1
            labels, count = ndimage.label(mask)
            pieces = ndimage.sum(mask, labels, range(1, count + 1)) if count else []
            frag[len([p for p in pieces if p >= 4])] += 1

    tiles = len(data["instance_segmaps"])
    megapixels = sum(h * w for h, w in sizes[:tiles]) / 1e6
    total = sum(frag.values()) or 1
    spread = "  ".join(f"{k}:{v / total * 100:.0f}%" for k, v in sorted(frag.items()))
    print(
        f"  {name:9s} {tiles:4d}/{len(segmaps):4d} tiles  {kept_instances:5d} instances"
        f"  {kept_instances / megapixels:5.1f} /MP  frag {spread}",
    )
    return kept_instances / megapixels if megapixels else 0.0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, help="a --raw-masks output dir")
    parser.add_argument(
        "--target", type=float, default=None,
        help="reference density in instances/MP; prints the cluster scaling "
             "needed to reach it from the clusters the probe was built with",
    )
    parser.add_argument("--clusters", type=int, default=70)
    args = parser.parse_args()

    module = load_generator()
    coco = json.loads((Path(args.dataset) / "coco_annotations.json").read_text())
    print(f"\n{args.dataset}: {len(coco['images'])} raw tiles, {len(coco['annotations'])} raw instances")

    for name, scenario in sorted(module.SCENARIOS.items()):
        density = score(module, coco, scenario, name)
        if args.target and density:
            print(
                f"            to reach {args.target:.1f} /MP: "
                f"{args.clusters * args.target / density:.0f} clusters per tree",
            )


if __name__ == "__main__":
    main()
