"""Cut a contact sheet of flower-part variants into PBR texture cells.

The input is a sheet of N variants of one part (petal, sepal, pedicel, ...)
photographed, or generated, flat on a uniform grey background. Each variant is
cut out, de-lit, and written as its own cell of an atlas, together with an
opacity, normal and roughness map in the same layout:

    <out>/base_color.png   sRGB albedo, background filled with the cell's edge colour
    <out>/opacity.png      1 inside the part, 0 outside (1 px eroded, 1 px feathered)
    <out>/normal.png       tangent-space normal from the de-lit luminance detail
    <out>/roughness.png    constant + a little detail
    <out>/cells.json       per cell: [u0, v0, u1, v1] in UV space (v up), the
                           part's own bounding box inside the cell; and per cell
                           an outline: OUTLINE_ROWS rows from base to tip, each
                           the [u_left, u_right] the part covers at that height

Cells are square, one per variant, in reading order of the sheet. The part is
rotated so its base (the attachment end) points to v = 0 when --base bottom
(the default: petals, sepals and stalks were laid out base down).

    python scripts/build_part_atlas.py assets/ai_parts/raw/petal_a.webp \
        --out assets/ai_parts/petal_a --cell 512
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage


def segment(rgb, bg, thresh):
    """Mask of pixels that differ from the background grey."""
    diff = np.abs(rgb - bg).max(axis=2)
    mask = diff > thresh
    mask = ndimage.binary_opening(mask, iterations=1)
    mask = ndimage.binary_fill_holes(mask)
    lab, n = ndimage.label(mask)
    sizes = ndimage.sum(mask, lab, range(1, n + 1))
    return lab, sizes


def delight(rgb, mask, sigma):
    """Divide out the large-scale shading, keep the mean brightness."""
    lum = rgb.mean(axis=2)
    w = mask.astype(float)
    num = ndimage.gaussian_filter(lum * w, sigma)
    den = ndimage.gaussian_filter(w, sigma) + 1e-6
    low = num / den
    target = lum[mask].mean()
    gain = np.clip(target / np.maximum(low, 1.0), 0.75, 1.35)
    return np.clip(rgb * gain[..., None], 0, 255)


def normal_from(lum, strength):
    h = ndimage.gaussian_filter(lum / 255.0, 0.8)
    h = h - ndimage.gaussian_filter(h, 12)  # detail only: veins, cells, wrinkles
    gx = ndimage.sobel(h, axis=1) * strength
    gy = -ndimage.sobel(h, axis=0) * strength  # image rows go down, v goes up
    n = np.dstack([-gx, -gy, np.ones_like(h)])
    n /= np.linalg.norm(n, axis=2, keepdims=True)
    return ((n * 0.5 + 0.5) * 255).astype(np.uint8)


OUTLINE_ROWS = 64


def outline(alpha, box, W, H, rows=OUTLINE_ROWS):
    """[u_left, u_right] of the part, in atlas UV, for each of `rows` bands from
    the box's base (v0) to its tip (v1).

    A mesh blade rarely has the same outline as the photographed one. Mapping
    the blade's own left-right extent at each height onto these spans puts the
    mesh rim on the texture rim at every height instead of only at the widest
    point, so the rim neither samples the background nor crops the part. Empty
    bands (the very tip) copy the nearest band that has the part.
    """
    u0, v0, u1, v1 = box
    x0, x1 = round(u0 * W), round(u1 * W)
    ytop, ybot = round((1 - v1) * H), round((1 - v0) * H)
    m = alpha[ytop:ybot, x0:x1] > 127
    h = m.shape[0]
    spans = []
    for i in range(rows):
        r = min(h - 1, int((1 - (i + 0.5) / rows) * h))
        cols = np.where(m[max(0, r - 1):r + 2].any(axis=0))[0]
        spans.append(None if len(cols) == 0 else [(x0 + cols[0]) / W, (x0 + cols[-1] + 1) / W])
    have = [i for i in range(rows) if spans[i] is not None]
    return [spans[i] if spans[i] is not None else spans[min(have, key=lambda j: abs(j - i))]
            for i in range(rows)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sheet", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cell", type=int, default=512)
    ap.add_argument("--cols", type=int, default=5)
    ap.add_argument("--thresh", type=float, default=14.0, help="max-channel distance from the background grey")
    ap.add_argument("--min-area", type=float, default=0.004, help="smallest blob, fraction of the sheet")
    ap.add_argument("--normal-strength", type=float, default=6.0)
    ap.add_argument("--roughness", type=float, default=0.5)
    ap.add_argument("--keep", type=str, default="", help="comma list of variant indices to keep (reading order)")
    a = ap.parse_args()

    rgb = np.asarray(Image.open(a.sheet).convert("RGB")).astype(float)
    bg = np.median(np.concatenate([rgb[:8].reshape(-1, 3), rgb[-8:].reshape(-1, 3)]), axis=0)
    lab, sizes = segment(rgb, bg, a.thresh)
    min_px = a.min_area * rgb.shape[0] * rgb.shape[1]
    blobs = [i + 1 for i, s in enumerate(sizes) if s >= min_px]
    objs = ndimage.find_objects(lab)
    # reading order: row by the blob's vertical centre band, then x
    rows_h = rgb.shape[0] / 2
    blobs.sort(key=lambda i: (int(((objs[i - 1][0].start + objs[i - 1][0].stop) / 2) // rows_h),
                              objs[i - 1][1].start))
    if a.keep:
        keep = [int(k) for k in a.keep.split(",")]
        blobs = [blobs[k] for k in keep]
    n = len(blobs)
    rows = -(-n // a.cols)
    C = a.cell
    W, H = a.cols * C, rows * C
    base = np.zeros((H, W, 3), np.uint8)
    alpha = np.zeros((H, W), np.uint8)
    normal = np.full((H, W, 3), (128, 128, 255), np.uint8)
    cells = []
    for k, b in enumerate(blobs):
        sl = objs[b - 1]
        pad = 6
        y0, y1 = max(sl[0].start - pad, 0), min(sl[0].stop + pad, rgb.shape[0])
        x0, x1 = max(sl[1].start - pad, 0), min(sl[1].stop + pad, rgb.shape[1])
        crop = rgb[y0:y1, x0:x1]
        m = lab[y0:y1, x0:x1] == b
        crop = delight(crop, m, sigma=max(crop.shape) / 6)
        # fill the background with the nearest part colour, so filtering at the rim never pulls in grey
        idx = ndimage.distance_transform_edt(~m, return_distances=False, return_indices=True)
        fill = crop[idx[0], idx[1]]
        s = (C - 8) / max(crop.shape[:2])
        size = (max(1, round(crop.shape[1] * s)), max(1, round(crop.shape[0] * s)))
        im = np.asarray(Image.fromarray(fill.astype(np.uint8)).resize(size, Image.LANCZOS))
        mm = np.asarray(Image.fromarray((m * 255).astype(np.uint8)).resize(size, Image.LANCZOS)) > 127
        mm = ndimage.binary_erosion(mm, iterations=1)
        soft = ndimage.gaussian_filter(mm.astype(float), 0.7)
        nm = normal_from(im.astype(float).mean(axis=2), a.normal_strength)
        # flat outside the part and fading in over the rim, so neither the edge
        # fill nor the silhouette itself shows up as relief
        inner = ndimage.gaussian_filter(ndimage.binary_erosion(mm, iterations=4).astype(float), 1.5)[..., None]
        nm = (nm * inner + np.array([128, 128, 255]) * (1 - inner)).astype(np.uint8)
        r, c = divmod(k, a.cols)
        oy = r * C + (C - size[1]) // 2
        ox = c * C + (C - size[0]) // 2
        cy, cx = r * C, c * C
        # fill the whole cell with edge colour first, then paste the part
        base[cy:cy + C, cx:cx + C] = np.asarray(Image.fromarray(im).resize((C, C)))  # coarse fill
        base[oy:oy + size[1], ox:ox + size[0]] = im
        alpha[oy:oy + size[1], ox:ox + size[0]] = (soft * 255).astype(np.uint8)
        normal[oy:oy + size[1], ox:ox + size[0]] = nm
        # UV box of the part (v up)
        cells.append([ox / W, 1 - (oy + size[1]) / H, (ox + size[0]) / W, 1 - oy / H])
    a.out.mkdir(parents=True, exist_ok=True)
    Image.fromarray(base).save(a.out / "base_color.png")
    Image.fromarray(alpha).save(a.out / "opacity.png")
    Image.fromarray(normal).save(a.out / "normal.png")
    rough = np.clip(a.roughness * 255 + ndimage.gaussian_filter(
        np.random.default_rng(0).normal(0, 6, (H, W)), 2), 0, 255).astype(np.uint8)
    Image.fromarray(rough).save(a.out / "roughness.png")
    outlines = [outline(alpha, box, W, H) for box in cells]
    json.dump({"source": str(a.sheet), "cells": cells, "outlines": outlines, "cols": a.cols,
               "rows": rows, "cell_px": C, "background": bg.tolist()},
              open(a.out / "cells.json", "w"), indent=1)
    print(f"{a.sheet.name}: {n} variants -> {a.out} ({W}x{H})")


if __name__ == "__main__":
    main()
