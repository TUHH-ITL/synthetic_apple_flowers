"""Compare mask-simplification candidates at the pixel size flowers really are.

A mask that looks fine on a 340 px render of one blossom says nothing about the
dataset: in a ZED frame the median flower is 37 px across, and at that size the
notches between petals are one or two pixels wide. This renders the candidates
at real scale so the choice is made on what the network will actually see.

    python scripts/analysis/mask_candidates.py --dir <render dir> --out sheet.png
"""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

BG = np.array([60, 70, 60], float)
CELL = 150


def disk(radius):
    if radius < 1:
        return np.ones((1, 1), bool)
    span = np.arange(-radius, radius + 1)
    yy, xx = np.meshgrid(span, span, indexing="ij")
    return (yy ** 2 + xx ** 2) <= radius ** 2 + 1e-9


def reshape(mask, close_frac, limits, keep_frac):
    """The dataset's own reshaping, restated here so this stays importable
    without pulling in bpy through scripts/generate_dataset.py."""
    area = int(mask.sum())
    if area == 0:
        return mask
    low, high = limits
    radius = int(np.clip(round(close_frac * np.sqrt(area)), low, high))
    out = ndimage.binary_closing(mask, disk(radius))
    labels, count = ndimage.label(out)
    if count > 1 and keep_frac > 0.0:
        sizes = ndimage.sum(out, labels, range(1, count + 1))
        cutoff = keep_frac * sizes.max()
        for piece, size in enumerate(sizes, start=1):
            if size < cutoff:
                out[labels == piece] = False
    return out


def convex_hull(mask):
    return ndimage.binary_fill_holes(_hull(mask))


def _hull(mask):
    from scipy.spatial import ConvexHull, Delaunay
    pts = np.column_stack(np.nonzero(mask))
    if len(pts) < 4:
        return mask
    hull = ConvexHull(pts)
    tri = Delaunay(pts[hull.vertices])
    yy, xx = np.mgrid[: mask.shape[0], : mask.shape[1]]
    grid = np.column_stack([yy.ravel(), xx.ravel()])
    return (tri.find_simplex(grid) >= 0).reshape(mask.shape)


def polygon(mask, eps_frac):
    """What an annotator actually produces: a polygon of a dozen-odd clicks.

    Closing can only bridge gaps up to the disk radius, so it tops out well
    short of how convex a hand-drawn label is. Simplifying the outline instead
    cuts the corner across every petal notch in one step, which is the move a
    person makes when they trace a blossom without following each petal.
    """
    import cv2
    work = mask.astype(np.uint8)
    contours, _ = cv2.findContours(work, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return mask
    biggest = max(contours, key=cv2.contourArea)
    eps = eps_frac * cv2.arcLength(biggest, True)
    approx = cv2.approxPolyDP(biggest, eps, True)
    out = np.zeros_like(work)
    cv2.fillPoly(out, [approx], 1)
    return out.astype(bool)


def hull_shrunk(mask, frac):
    """Hull pulled back in, for a label that is convex but not perfectly so."""
    hull = convex_hull(mask)
    radius = int(round(frac * np.sqrt(max(int(mask.sum()), 1))))
    if radius < 1:
        return hull
    return ndimage.binary_erosion(hull, disk(radius)) | mask


def filled(mask, close_frac, limits):
    """The chosen shape: a tight closing, then interior holes filled.

    The two halves do different jobs. Closing decides how much of the outline
    is smoothed over, and wants to be small -- a human tracing a blossom keeps
    the notches between petals. Filling holes is what removes the twig- and
    leaf-shaped bites punched through the middle of a flower, which no
    annotator would have drawn, and it does that without touching the outline
    at all. On an unoccluded flower the fill is a no-op, so these rows differ
    only by the closing radius; the fill earns its place in the canopy.
    """
    return ndimage.binary_fill_holes(reshape(mask, close_frac, limits, 0.15))


# Tighter variants of the chosen "filled" shape. The floor of the radius range
# is 0 here, not 1: at a 37 px flower sqrt(area) is about 25, so anything below
# close_frac 0.04 still rounds up to a 1 px disk once the floor clamps it, and
# the row would be indistinguishable from the one above it.
TIGHTEN = [
    ("fill-only", "no closing, fill holes only",
     lambda m: ndimage.binary_fill_holes(m)),
    ("t02-cap1", "close 0.02*sqrt(A), cap 1 px, fill",
     lambda m: filled(m, 0.02, (0, 1))),
    ("t04-cap1", "close 0.04*sqrt(A), cap 1 px, fill",
     lambda m: filled(m, 0.04, (0, 1))),
    ("t04-cap2", "close 0.04*sqrt(A), cap 2 px, fill",
     lambda m: filled(m, 0.04, (0, 2))),
    ("t06-cap2", "close 0.06*sqrt(A), cap 2 px, fill",
     lambda m: filled(m, 0.06, (0, 2))),
    ("tight-now", "close 0.08*sqrt(A), cap 3 px, fill  (current)",
     lambda m: filled(m, 0.08, (1, 3))),
]

CANDIDATES = [
    ("raw", "pixel-exact render alpha", lambda m: m),
    ("tight", "close 0.08*sqrt(A), cap 3 px",
     lambda m: reshape(m, 0.08, (1, 3), 0.15)),
    ("medium", "close 0.15*sqrt(A), cap 6 px",
     lambda m: reshape(m, 0.15, (1, 6), 0.15)),
    ("shipped", "close 0.30*sqrt(A), cap 10 px",
     lambda m: reshape(m, 0.30, (2, 10), 0.15)),
    ("filled", "tight, then fill interior holes",
     lambda m: ndimage.binary_fill_holes(reshape(m, 0.08, (1, 3), 0.15))),
    ("poly12", "outline simplified, eps 2% perimeter",
     lambda m: polygon(m, 0.02)),
    ("poly8", "outline simplified, eps 4% perimeter",
     lambda m: polygon(m, 0.04)),
    ("hull-in", "convex hull eroded 0.06*sqrt(A)",
     lambda m: hull_shrunk(m, 0.06)),
    ("hull", "convex hull", convex_hull),
]


def metrics(mask):
    area = int(mask.sum())
    if area == 0:
        return 0, 0.0, 0.0, 0
    labels, count = ndimage.label(mask)
    sizes = ndimage.sum(mask, labels, range(1, count + 1))
    pieces = int((sizes >= 4).sum())
    ys, xs = np.nonzero(mask)
    bbox = (ys.max() - ys.min() + 1) * (xs.max() - xs.min() + 1)
    hull_area = int(_hull(mask).sum()) or area
    return area, area / bbox, area / hull_area, pieces


def panel(rgba, mask):
    """One cell: the flower composited on a backdrop with its mask outlined.

    Every cell is blown up to the same display height with nearest-neighbour,
    so a 42 px render and a 214 px one can be compared side by side and the
    individual pixels stay visible -- at these sizes the decision is about a
    handful of pixels between petals, which a smooth resize would hide.
    """
    rgb = rgba[..., :3].astype(float)
    alpha = rgba[..., 3:].astype(float) / 255.0
    comp = rgb * alpha + BG * (1 - alpha)
    edge = mask ^ ndimage.binary_erosion(mask)
    comp[edge] = [255, 40, 40]
    image = Image.fromarray(comp.astype(np.uint8))
    scale = CELL / max(comp.shape[0], 1)
    size = (max(1, round(comp.shape[1] * scale)), CELL)
    return np.asarray(image.resize(size, Image.NEAREST))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--stage", default="open")
    parser.add_argument("--sizes", default="22,37,60,87")
    parser.add_argument("--set", default="all", choices=["all", "tighten"],
                        help="'tighten' shows only the tighter variants of the "
                             "chosen fill-holes shape.")
    args = parser.parse_args()

    root = Path(args.dir)
    sizes = [int(s) for s in args.sizes.split(",")]
    rows = []
    print(f"{'candidate':<10}{'px':>5}{'area':>7}{'fill':>7}{'solid':>7}{'pieces':>7}")
    chosen = TIGHTEN if args.set == "tighten" else CANDIDATES
    for name, note, fn in chosen:
        row = []
        for size in sizes:
            rgba = np.asarray(Image.open(root / f"{args.stage}_{size}.png").convert("RGBA"))
            mask = np.asarray(Image.open(root / f"{args.stage}_{size}.mask.png").convert("RGBA"))[..., 3] > 127
            out = fn(mask)
            area, fill, solid, pieces = metrics(out)
            print(f"{name:<10}{size:>5}{area:>7}{fill:>7.2f}{solid:>7.2f}{pieces:>7}")
            row.append(panel(rgba, out))
        height = max(p.shape[0] for p in row)
        row = [np.vstack([p, np.tile(BG, (height - p.shape[0], p.shape[1], 1)).astype(np.uint8)]) for p in row]
        gap = np.tile(BG, (height, 8, 1)).astype(np.uint8)
        strip = gap.copy()
        for p in row:
            strip = np.hstack([strip, p, gap])
        rows.append((name, note, strip))

    width = max(s.shape[1] for _, _, s in rows)
    canvas = []
    for name, note, strip in rows:
        pad = np.tile(BG, (strip.shape[0], width - strip.shape[1], 1)).astype(np.uint8)
        canvas.append(np.hstack([strip, pad]))
        canvas.append(np.tile(BG, (10, width, 1)).astype(np.uint8))
    sheet = np.vstack(canvas)

    header = np.tile(BG, (22, width, 1)).astype(np.uint8)
    sheet = np.vstack([header, sheet])

    image = Image.fromarray(sheet)
    from PIL import ImageDraw
    draw = ImageDraw.Draw(image)
    step = width / max(len(sizes), 1)
    for column, size in enumerate(sizes):
        draw.text((column * step + 10, 6),
                  f"{size} px across", fill=(210, 230, 210))
    y = header.shape[0]
    for name, note, strip in rows:
        draw.text((6, y + 4), f"{name}  -  {note}", fill=(255, 255, 255))
        y += strip.shape[0] + 10
    image.save(args.out)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
