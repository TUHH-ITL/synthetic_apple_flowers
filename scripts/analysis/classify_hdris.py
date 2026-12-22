"""Sort an HDRI pool into diffuse and direct-sun sets by measuring the files.

Poly Haven's own metadata does not predict whether a probe actually contains a
visible sun disc: `charolettenbrunn_park` has an `evs_cap` of 24 and lights a
scene with a hard sun, while several assets tagged "clear / high contrast /
sun" with `evs_cap` 27 turn out to be diffuse because the sun sat outside the
captured frame or behind foliage. The only reliable signal is the peak
luminance of the upper hemisphere relative to its mean: a sun disc is orders of
magnitude brighter than the sky around it, an overcast sky is not.

This matters because the two camera domains were shot under different skies --
the Basler mapping images on an overcast, drizzly day, the ZED pruning images
in direct sun -- so a single randomly-drawn pool trains for neither.

    blender -b --python scripts/analysis/classify_hdris.py -- --dir assets/HDRIs
"""

import argparse
import sys
from pathlib import Path

import bpy
import numpy as np

# A sun disc runs hundreds of times the mean sky value; thin cloud softens it to
# tens. Below this the probe carries no usable hard light.
SUN_RATIO = 200.0
HAZY_RATIO = 40.0


def sky_stats(path):
    """Mean and peak luminance of a probe's upper hemisphere."""
    image = bpy.data.images.load(str(path))
    try:
        width, height = image.size
        pixels = np.array(image.pixels[:], dtype=np.float32)
        pixels = pixels.reshape(height, width, 4)[..., :3]
        sky = pixels[: height // 2]
        luminance = 0.2126 * sky[..., 0] + 0.7152 * sky[..., 1] + 0.0722 * sky[..., 2]
        return float(luminance.mean()), float(luminance.max())
    finally:
        bpy.data.images.remove(image)


def classify(ratio):
    if ratio >= SUN_RATIO:
        return "sun"
    if ratio >= HAZY_RATIO:
        return "hazy"
    return "diffuse"


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", required=True, help="directory of .exr probes")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    rows = []
    for path in sorted(Path(args.dir).glob("*.exr")):
        mean, peak = sky_stats(path)
        ratio = peak / max(mean, 1e-6)
        rows.append((ratio, path.name, mean, peak, classify(ratio)))

    rows.sort(reverse=True)
    if not args.quiet:
        print(f"{'probe':<44}{'mean':>9}{'peak':>12}{'peak/mean':>11}  class")
        for ratio, name, mean, peak, kind in rows:
            print(f"{name:<44}{mean:>9.3f}{peak:>12.2f}{ratio:>11.1f}  {kind}")

    for kind in ("sun", "hazy", "diffuse"):
        names = [r[1] for r in rows if r[4] == kind]
        print(f"\n{kind.upper()} ({len(names)}):")
        for name in names:
            print(f'    "{name}",')


if __name__ == "__main__":
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    main(argv)
