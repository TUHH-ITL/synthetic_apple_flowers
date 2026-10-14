"""Rank HDRIs by the one ratio that decides which clips first, sky or blossom.

The real Basler frames clip 10.0% of their background and 0.6% of their petal
pixels: the sky is the brightest thing in the frame by a wide margin, which is
what overcast light behind a white blossom looks like. Measured under correct
framing, three of the four skies in the Basler pool do the opposite -- petals
clip at 2.7-14% while the background clips at 0.0-0.4% -- because their light
arrives as a sun on the flowers rather than as a bright ceiling behind them.
Only `killesberg_park` reproduces the real ordering.

Which way a sky falls is one number, and it needs no render:

    sky band   mean radiance of the band just above the horizon, which is what
               fills the top tile rows once the camera is aimed at the canopy
    ambient    cosine-weighted irradiance over the upper hemisphere, which is
               what lights a petal

Their ratio is what sets the ordering, and it is independent of the world
strength the renderer applies -- strength scales both -- so it is a property of
the probe alone. The absolute values are not comparable between probes for that
same reason; only the ratio is.

A visible sun inflates ambient without filling the background, so a sun pool
lands low. An overcast ceiling lands high. The peak-to-mean ratio that
classify_hdris.py uses answers a different question -- whether a sun disc is
present -- and a probe can carry no sun and still have no sky in frame, which
is how `flower_hillside` came to put sky in 1.3% of its background pixels.
"""

import argparse
import math
import os
from pathlib import Path

import numpy as np

# OpenCV ships with its EXR codec off by default, and these probes are EXR.
os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")

LUMA = np.array([0.2126, 0.7152, 0.0722])


def stats(path, band_deg):
    import cv2
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        return None
    rgb = image[:, :, :3][:, :, ::-1].astype(np.float64)  # BGR -> RGB
    lum = rgb @ LUMA
    height = lum.shape[0]

    # Equirectangular: row 0 is the zenith, row height/2 the horizon.
    elevation = (0.5 - (np.arange(height) + 0.5) / height) * math.pi
    upper = elevation > 0
    el = elevation[upper]
    rows = lum[upper]

    # dw = cos(el) dEl dAz; irradiance on an up-facing surface adds sin(el).
    solid = np.cos(el)
    ambient = float((rows.mean(axis=1) * solid * np.sin(el)).sum() / (solid * np.sin(el)).sum())

    band = el <= math.radians(band_deg)
    weights = solid[band]
    sky_band = float((rows[band].mean(axis=1) * weights).sum() / weights.sum())

    # A bright band is not necessarily sky: a probe shot among trees has a
    # bright canopy at the horizon and no sky at all, which is how one with a
    # middling ratio put sky in 1.3% of its background. Blue-dominant is the
    # same test the render measurements use, so the two are comparable.
    patch = rgb[upper][band]
    blue = patch[:, :, 2] >= patch[:, :, 0]
    band_blue = float((blue.mean(axis=1) * weights).sum() / weights.sum())

    whole = float((rows.mean(axis=1) * solid).sum() / solid.sum())
    return {"sky_band": sky_band, "ambient": ambient, "sky_mean": whole,
            "band_blue": band_blue,
            "ratio": sky_band / ambient if ambient else 0.0,
            "peak_ratio": float(rows.max() / whole) if whole else 0.0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", default="assets/HDRIs")
    parser.add_argument("--band", type=float, default=25.0,
                        help="degrees above the horizon counted as the sky band "
                             "the top tile rows see")
    parser.add_argument("--pool", nargs="*", default=[
        "killesberg_park_4k.exr", "river_alcove_4k.exr",
        "dreifaltigkeitsberg_4k.exr", "flower_hillside_4k.exr"],
        help="skies to mark, by default the current Basler pool")
    args = parser.parse_args()

    rows = []
    for path in sorted(Path(args.dir).glob("*.exr")):
        values = stats(path, args.band)
        if values:
            rows.append((path.name, values))

    print(f"\n{len(rows)} probes, sky band 0-{args.band:.0f} deg above horizon")
    print(f"  {'probe':34s}{'ratio':>8s}{'blue':>7s}{'sky band':>10s}"
          f"{'ambient':>10s}{'peak/mean':>11s}  pool")
    for name, v in sorted(rows, key=lambda r: -r[1]["ratio"]):
        mark = "<-- in pool" if name in args.pool else ""
        print(f"  {name:34s}{v['ratio']:8.2f}{v['band_blue']:7.2f}"
              f"{v['sky_band']:10.3f}{v['ambient']:10.3f}"
              f"{v['peak_ratio']:11.0f}  {mark}")

    inpool = [v["ratio"] for n, v in rows if n in args.pool]
    if inpool:
        print(f"\n  current pool spans ratio {min(inpool):.2f} to {max(inpool):.2f}")


if __name__ == "__main__":
    main()
