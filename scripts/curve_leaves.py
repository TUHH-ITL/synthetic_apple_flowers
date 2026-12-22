"""Give an orchard's billboard leaves real curvature.

The canopy leaves arrive as isolated flat quads -- 4273 of them per tree in
orchard_30_clusters.blend, each 32.8 x 20.7 mm and planar to within floating
point. The leaf *silhouette* is fine, because the material alpha-cuts a leaf
shape out of a texture atlas, but the *surface* is a plane.

That matters for instance segmentation, not just for looks. A flat quad
32.8 mm across laid over a 20 mm blossom occludes it along a straight band and
cuts the flower's mask cleanly in two. Real leaves are cupped along the midrib
and curled toward the tip, so whatever angle they are seen from they occlude a
compact, rounded region -- they rarely bisect anything. The rendered masks show
the difference: even after gaps are bridged, synthetic instances keep a 90th
percentile elongation of 2.12 against 1.66 and 1.72 in the two hand-annotated
real sets.

This script rebuilds each leaf quad as a curved patch: subdivided into a grid,
cupped across its width, curled along its length, and twisted slightly, with
every leaf drawing its own amplitudes. UVs are interpolated bilinearly from the
quad's corners, so each leaf keeps exactly the atlas cell it had and the alpha
cutout is unaffected.

    blender -b --python scripts/curve_leaves.py -- \
        --in orchard_30_clusters.blend --out orchard_30_clusters_curved.blend
"""

import argparse
import math
import random
import sys

import bpy
import numpy as np
from mathutils import Vector


def leaf_frame(corners):
    """Return (origin, length axis, width axis, normal) for one leaf quad.

    The length axis is whichever of the quad's two edge directions is longer,
    which is what a leaf's midrib runs along.
    """
    p0, p1, p2, p3 = corners
    edge_a = p1 - p0
    edge_b = p3 - p0
    if edge_a.length >= edge_b.length:
        return p0, edge_a, edge_b
    return p0, edge_b, edge_a


def curved_patch(corners, uvs, subdiv, cup, curl, twist):
    """Build the displaced vertex grid and matching UVs for one leaf.

    `u` runs base-to-tip along the midrib, `v` across the blade. Displacement is
    along the quad normal:

    * cup -- a parabola across `v` that lifts both edges relative to the midrib,
      the fold every leaf has along its centre vein.
    * curl -- a parabola along `u` that bends the tip out of the base plane, in
      the opposite sense to the cup. A real leaf cups along its midrib and
      arcs its tip the other way, which keeps the blade broad; bending both the
      same way collapses it into a narrow sliver.
    * twist -- a rotation of each cross-section about the midrib, growing from
      base to tip, which is what stops a canopy of leaves from all catching the
      light identically.

    Both parabolas are mean-centred so a leaf pivots about its own middle
    instead of drifting off the twig it is attached to.
    """
    p0, p1, p2, p3 = corners
    origin, length_axis, width_axis = leaf_frame(corners)
    normal = length_axis.cross(width_axis)
    if normal.length == 0.0:
        return None
    normal = normal.normalized()
    span = length_axis.length
    breadth = width_axis.length

    steps = subdiv + 1
    verts, grid_uvs = [], []
    for i in range(steps):
        u = i / subdiv
        for j in range(steps):
            v = j / subdiv
            # Bilinear point on the original flat quad.
            top = p0.lerp(p1, u)
            bottom = p3.lerp(p2, u)
            point = top.lerp(bottom, v)

            # The cup is a fold *across* the blade, so it scales with the
            # blade's width; the curl runs base-to-tip, so it scales with the
            # length. Driving both off the length over-folds a narrow leaf by
            # the ratio of its two axes and rolls it into a tube.
            centred_v = 2.0 * v - 1.0
            offset = cup * (centred_v * centred_v - 1.0 / 3.0) * breadth
            offset += curl * (u * u - 1.0 / 3.0) * span
            point = point + normal * offset

            if twist:
                angle = twist * (2.0 * u - 1.0)
                axis_point = top.lerp(bottom, 0.5)
                arm = point - axis_point
                cos_a, sin_a = math.cos(angle), math.sin(angle)
                unit = length_axis.normalized()
                arm = (
                    arm * cos_a
                    + unit.cross(arm) * sin_a
                    + unit * unit.dot(arm) * (1.0 - cos_a)
                )
                point = axis_point + arm

            verts.append(point)
            uv_top = uvs[0].lerp(uvs[1], u)
            uv_bottom = uvs[3].lerp(uvs[2], u)
            grid_uvs.append(uv_top.lerp(uv_bottom, v))

    faces = []
    for i in range(subdiv):
        for j in range(subdiv):
            a = i * steps + j
            faces.append((a, a + steps, a + steps + 1, a + 1))
    return verts, grid_uvs, faces


def biased(rng, low, high, bias):
    """Draw from [low, high] with most samples near `low` when bias > 1."""
    return low + (high - low) * (rng.random() ** bias)


def resize_quad(corners, scale):
    """Scale a leaf quad about the midpoint of its base edge.

    Leaves hang off a twig at the petiole end, so growing one about its centre
    would pull it away from the branch it is attached to. The base edge is the
    short edge at the stalk, which `leaf_frame` identifies as the origin end of
    the length axis.
    """
    if scale == 1.0:
        return corners
    p0, p1, p2, p3 = corners
    origin, length_axis, width_axis = leaf_frame(corners)
    # The two corners on the base edge are the ones nearest the frame origin.
    base = min(
        ((p0 + p1) * 0.5, (p1 + p2) * 0.5, (p2 + p3) * 0.5, (p3 + p0) * 0.5),
        key=lambda m: (m - origin).length,
    )
    return [base + (c - base) * scale for c in corners]


def curve_object(
    obj, subdiv, cup_range, curl_range, twist_deg, rng, smooth, bias,
    leaf_scale=1.0, keep_fraction=1.0,
):
    """Replace obj's flat quads with curved patches. Returns leaves rebuilt."""
    mesh = obj.data
    uv_layer = mesh.uv_layers.active
    if uv_layer is None:
        raise SystemExit(f"{obj.name} has no UV layer; refusing to rebuild it")

    quads = [p for p in mesh.polygons if len(p.vertices) == 4]
    if len(quads) != len(mesh.polygons):
        skipped = len(mesh.polygons) - len(quads)
        print(f"  {obj.name}: {skipped} non-quad faces left untouched")

    out_verts, out_faces, out_uvs = [], [], []
    rebuilt = 0
    for poly in quads:
        # Thinning happens before anything else: a canopy of realistically
        # sized leaves needs proportionally fewer of them, or the tree carries
        # several times the leaf area it should.
        if keep_fraction < 1.0 and rng.random() >= keep_fraction:
            continue
        corners = [mesh.vertices[i].co.copy() for i in poly.vertices]
        corners = resize_quad(corners, leaf_scale)
        uvs = [uv_layer.data[i].uv.copy() for i in poly.loop_indices]

        # One sign per leaf decides which face it presents, and the tip always
        # bends *against* the fold. Drawing the two signs independently -- as
        # this did at first -- gives a quarter of the canopy the natural arch,
        # a quarter a blade folded and bent the same way (which flattens into a
        # sliver rather than a leaf), and the rest somewhere between.
        face = rng.choice((1.0, -1.0))
        patch = curved_patch(
            corners,
            uvs,
            subdiv,
            biased(rng, *cup_range, bias) * face,
            -biased(rng, *curl_range, bias) * face,
            math.radians(rng.uniform(-twist_deg, twist_deg)),
        )
        if patch is None:
            continue
        verts, grid_uvs, faces = patch

        base = len(out_verts)
        out_verts.extend(verts)
        for face in faces:
            out_faces.append(tuple(base + k for k in face))
            out_uvs.extend(grid_uvs[k] for k in face)
        rebuilt += 1

    new_mesh = bpy.data.meshes.new(mesh.name + "_curved")
    new_mesh.from_pydata([tuple(v) for v in out_verts], [], out_faces)
    new_mesh.update()

    new_uv = new_mesh.uv_layers.new(name=uv_layer.name)
    for i, uv in enumerate(out_uvs):
        new_uv.data[i].uv = uv

    for material in mesh.materials:
        new_mesh.materials.append(material)
    if smooth:
        for poly in new_mesh.polygons:
            poly.use_smooth = True

    obj.data = new_mesh
    return rebuilt, len(out_faces)


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--in", dest="source", required=True)
    parser.add_argument("--out", dest="target", required=True)
    parser.add_argument(
        "--pattern",
        default="leaves",
        help="substring identifying the leaf mesh objects (case-insensitive)",
    )
    parser.add_argument(
        "--subdiv",
        type=int,
        default=3,
        help="grid cells per leaf edge; 3 gives 16 verts and 9 faces per leaf",
    )
    parser.add_argument(
        "--cup",
        type=float,
        nargs=2,
        default=(0.40, 0.60),
        help="fold across the blade, as a fraction of leaf WIDTH",
    )
    parser.add_argument(
        "--curl",
        type=float,
        nargs=2,
        default=(0.40, 0.70),
        help="bend from base to tip, as a fraction of leaf LENGTH",
    )
    parser.add_argument(
        "--bias",
        type=float,
        default=1.0,
        help="shape of the amplitude draw: a uniform sample is raised to this "
             "power before being mapped into the range, so above 1.0 most "
             "leaves sit near the gentle end and a minority are heavily "
             "curled. The default ranges are already narrow and start well "
             "above flat, so they are drawn evenly; raise this only if you "
             "widen them back down toward zero.",
    )
    parser.add_argument("--twist", type=float, default=10.0, help="max twist, degrees")
    parser.add_argument(
        "--leaf-scale",
        type=float,
        default=1.0,
        help="grow each leaf about its stalk by this factor. The delivered "
             "canopy has 32.8 x 20.7 mm leaves; a real apple leaf is 50-100 mm "
             "long, so roughly 2.0 brings them to size.",
    )
    parser.add_argument(
        "--leaf-keep",
        type=float,
        default=1.0,
        help="fraction of leaves to keep. Growing leaves without thinning them "
             "multiplies the canopy's leaf area by the square of --leaf-scale, "
             "so keeping 1/scale^2 of them holds total leaf area constant.",
    )
    parser.add_argument("--flat", action="store_true", help="keep flat shading")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    bpy.ops.wm.open_mainfile(filepath=args.source)
    rng = random.Random(args.seed)

    targets = [
        obj
        for obj in bpy.data.objects
        if obj.type == "MESH" and args.pattern.lower() in obj.name.lower()
    ]
    if not targets:
        raise SystemExit(f"no mesh object matching {args.pattern!r}")

    total_leaves = total_faces = 0
    for obj in targets:
        before = len(obj.data.polygons)
        leaves, faces = curve_object(
            obj,
            args.subdiv,
            tuple(args.cup),
            tuple(args.curl),
            args.twist,
            rng,
            smooth=not args.flat,
            bias=args.bias,
            leaf_scale=args.leaf_scale,
            keep_fraction=args.leaf_keep,
        )
        print(f"  {obj.name}: {leaves} leaves, {before} -> {faces} faces")
        total_leaves += leaves
        total_faces += faces

    bpy.ops.wm.save_as_mainfile(filepath=bpy.path.abspath(args.target))
    print(f"curved {total_leaves} leaves ({total_faces} faces) -> {args.target}")


if __name__ == "__main__":
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    main(argv)
