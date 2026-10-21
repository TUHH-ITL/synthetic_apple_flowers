"""Flag rendered tiles whose foreground lost its red channel.

One render run concurrently with another came back with whole tiles where every
object -- leaves, bark, petals -- had red near zero while the sky was intact.
Nothing downstream catches it, and a cyan blossom is a wrong label colour, so
every render is scanned: a tile is flagged when its non-sky pixels (sum of the
three channels under 450) number over 1000 and average under 0.3 of their own
green in red.

    python scripts/analysis/find_redless_tiles.py results/x/ds
"""

import glob
import json
import sys

import numpy as np
from PIL import Image


def main(path):
    tiles = json.load(open(f"{path}/tile_metadata.json"))["tiles"]
    bad = []
    for k, f in enumerate(sorted(glob.glob(f"{path}/images/*.png"))):
        pixels = np.asarray(Image.open(f).convert("RGB")).reshape(-1, 3).astype(float)
        dark = pixels[pixels.sum(1) < 450]
        if len(dark) > 1000 and dark[:, 0].mean() < 0.3 * dark[:, 1].mean():
            bad.append((k, tiles[k]["pose_idx"]))
    print(f"{path}: {len(tiles)} tiles, {len(bad)} red-less", bad[:20])
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
