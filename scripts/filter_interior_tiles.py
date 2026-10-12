"""Drop the real evaluation tiles that are partly black padding.

`experiments/preprocessing/real/s2_tile.py` pads each frame up to a whole
number of strides with `cv2.BORDER_CONSTANT, value=(0,0,0)` before cutting it
into 640px tiles. Tiles that straddle the right or bottom edge therefore carry
a solid black band, and in the ZED set that is 32 of 111 tiles -- 60% black on
average. Measured over the evaluation sets:

              n     clip_low   lum_p1   lum_p50
  ZED interior     79    0.0001     49.3     122.8
  ZED pad-overlap  32    0.6032      0.0      34.3
  BAS interior    120    0.0000     47.8     131.1
  BAS pad-overlap  14    0.2000      0.0     120.6

Two consequences. The first is measurement: the apparent radiometric gap
between real and synthetic -- real tiles holding 2.7% to 16% pure black against
our renders' 0.0% -- was entirely this padding, and the ZED brightness gap with
it. The second is the evaluation itself: a tile that is three fifths black is a
domain no model trained on synthetic renders has ever seen, and scoring one
measures the padding as much as the detector.

The padded tiles are not deleted -- a model trained on real Basler tiles sees
the same padding and is entitled to be scored on it. What this writes is a
second split holding only the tiles that lie wholly inside the original frame,
so a synthetic-trained model can be scored on photograph pixels alone and the
difference read off against the full split.

Tile position comes from the `_col{n}_row{m}` suffix s2_tile writes, times the
stride; the frame dimensions come from the pre-tiling annotation file rather
than being restated here.
"""

import argparse
import json
from pathlib import Path

TILE_SIZE = 640
STRIDE = 512


def frame_dimensions(sources):
    """Map an original frame's stem to its (width, height)."""
    dims = {}
    for path in sources:
        coco = json.loads(Path(path).read_text())
        for image in coco["images"]:
            dims[Path(image["file_name"]).stem] = (image["width"], image["height"])
    return dims


def tile_origin(file_name):
    stem = Path(file_name).stem
    try:
        column = int(stem.split("_col")[1].split("_")[0])
        row = int(stem.split("_row")[1].split("_")[0])
    except (IndexError, ValueError):
        return None, None, None
    source = stem.split("_col")[0]
    return source, column * STRIDE, row * STRIDE


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-root", required=True)
    parser.add_argument("--split", default="real_test")
    parser.add_argument("--out-split", default=None, help="default: <split>_interior")
    parser.add_argument(
        "--source-annotations", nargs="+", required=True,
        help="the pre-tiling COCO file(s), for the original frame dimensions",
    )
    args = parser.parse_args()

    out_split = args.out_split or f"{args.split}_interior"
    annotation_dir = Path(args.batch_root) / "annotations"
    coco = json.loads((annotation_dir / f"{args.split}.json").read_text())
    dims = frame_dimensions(args.source_annotations)

    keep, dropped, unknown = [], [], []
    for image in coco["images"]:
        source, x, y = tile_origin(image["file_name"])
        if x is None or source not in dims:
            unknown.append(image["file_name"])
            keep.append(image)
            continue
        width, height = dims[source]
        if x + TILE_SIZE <= width and y + TILE_SIZE <= height:
            keep.append(image)
        else:
            dropped.append(image["file_name"])

    keep_ids = {image["id"] for image in keep}
    coco["images"] = keep
    coco["annotations"] = [a for a in coco["annotations"] if a["image_id"] in keep_ids]
    (annotation_dir / f"{out_split}.json").write_text(json.dumps(coco))

    print(
        f"{args.batch_root.rstrip('/').split('/')[-1]}/{out_split}: "
        f"{len(keep)} interior tiles, {len(coco['annotations'])} instances "
        f"({len(dropped)} pad-overlap tiles dropped)",
    )
    if unknown:
        print(f"  {len(unknown)} tiles with unrecognised names, kept: {unknown[:3]}")


if __name__ == "__main__":
    main()
