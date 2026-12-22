"""Build one flat leaf mesh per cell of a leaf atlas, cut along its own outline.

A leaf atlas (scripts/build_part_atlas.py) holds ten photographed leaves, each
with a sharp serrated margin in opacity.png. Mapping such a texture onto a
generic leaf mesh loses the serration: the mesh outline never matches the
photographed one, and an alpha cutout cannot fix that, because BlenderProc's
segmentation pass colours every object flat and ignores alpha -- the cut-away
margin would still occlude the flowers behind it in the masks while being
invisible in the RGB. So the outline goes into the geometry instead: the mesh
is the photographed leaf, teeth and stalk included, and its UVs are the pixel
positions in the atlas. RGB and masks then agree by construction.

Per cell the output holds, in millimetres with the stalk end at the origin and
the tip along +Y (the leaf lies flat in the XY plane, upper side facing +Z):

    verts  (N, 2)   x, y
    faces  (M, 3)   triangles
    uv     (N, 2)   atlas UV of each vertex
    blade  float    y where the blade starts (the stalk ends)

written to <atlas>/leaf_meshes.npz as cell<k>_verts etc., plus a JSON summary.
The real size is not known from a photograph; the mesh is scaled so the whole
leaf, stalk included, is --length mm, and the pipeline rescales per leaf.

    python scripts/build_leaf_meshes.py assets/ai_parts/leaf_young_1
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.spatial import Delaunay


def leaf_mesh(mask, edge_eps, grid, length):
    """Triangulate one leaf mask (rows down). Returns verts (px), faces, scale."""
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    contour = max(contours, key=cv2.contourArea)
    # simplify, but keep the teeth: eps well below a tooth (~8-15 px at 512 px cells)
    boundary = cv2.approxPolyDP(contour, edge_eps, True)[:, 0, :].astype(float)
    # interior points on a grid, kept clear of the rim so no sliver triangles form
    dist = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    ys, xs = np.mgrid[grid / 2:mask.shape[0]:grid, grid / 2:mask.shape[1]:grid]
    ys, xs = ys.ravel(), xs.ravel()
    keep = dist[ys.astype(int), xs.astype(int)] > grid * 0.6
    pts = np.vstack([boundary, np.column_stack([xs[keep], ys[keep]])])
    tri = Delaunay(pts)
    # keep triangles inside the leaf: centroid and edge midpoints inside the mask
    # (the outline is concave between teeth, where Delaunay bridges the notch)
    faces = []
    h, w = mask.shape
    for t in tri.simplices:
        p = pts[t]
        probes = [p.mean(0), (p[0] + p[1]) / 2, (p[1] + p[2]) / 2, (p[0] + p[2]) / 2]
        if all(mask[min(h - 1, int(round(q[1]))), min(w - 1, int(round(q[0])))] for q in probes):
            faces.append(t)
    return pts, np.array(faces), boundary


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("atlas", type=Path)
    ap.add_argument("--length", type=float, default=60.0, help="mm, stalk end to tip")
    ap.add_argument("--edge-eps", type=float, default=0.8, help="px, outline simplification")
    ap.add_argument("--grid", type=float, default=14.0, help="px, interior vertex spacing")
    a = ap.parse_args()

    info = json.load(open(a.atlas / "cells.json"))
    op = np.asarray(Image.open(a.atlas / "opacity.png").convert("L"))
    H, W = op.shape
    out, summary = {}, []
    for k, (u0, v0, u1, v1) in enumerate(info["cells"]):
        x0, x1 = round(u0 * W), round(u1 * W)
        y0, y1 = round((1 - v1) * H), round((1 - v0) * H)
        mask = op[y0:y1, x0:x1] > 127
        pts, faces, boundary = leaf_mesh(mask, a.edge_eps, a.grid, a.length)
        # stalk end = lowest mask point, tip = highest; scale to --length
        rows = np.where(mask.any(1))[0]
        top, bottom = rows[0], rows[-1]
        mm = a.length / (bottom - top)
        base_x = np.where(mask[bottom])[0].mean()
        verts = np.column_stack([(pts[:, 0] - base_x) * mm, (bottom - pts[:, 1]) * mm])
        uv = np.column_stack([(x0 + pts[:, 0]) / W, 1 - (y0 + pts[:, 1]) / H])
        # where the stalk widens into the blade: first row (from the bottom) at a quarter of the max width
        widths = mask.sum(1)[top:bottom + 1][::-1]
        blade = float(np.argmax(widths > 0.25 * widths.max()) * mm)
        out[f"cell{k}_verts"] = verts.astype(np.float32)
        # the triangulation ran in image coordinates (rows down); flipping y to
        # mm reverses the winding, so reverse it back to keep the upper side +Z
        out[f"cell{k}_faces"] = faces[:, ::-1].astype(np.int32)
        out[f"cell{k}_uv"] = uv.astype(np.float32)
        out[f"cell{k}_blade"] = np.float32(blade)
        summary.append({"cell": k, "verts": len(verts), "faces": len(faces),
                        "boundary": len(boundary), "blade_mm": round(blade, 1),
                        "width_mm": round(float(np.ptp(verts[:, 0])), 1)})
    np.savez_compressed(a.atlas / "leaf_meshes.npz", **out)
    json.dump({"length_mm": a.length, "cells": summary}, open(a.atlas / "leaf_meshes.json", "w"), indent=1)
    print(f"{a.atlas.name}: {len(summary)} leaves, "
          f"{np.mean([s['faces'] for s in summary]):.0f} triangles each on average")


if __name__ == "__main__":
    main()
