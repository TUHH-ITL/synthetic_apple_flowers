"""Grow a fruiting spur with a bourse under every flower cluster of an orchard .blend.

Apple flowers come out of a mixed bud at the tip of a spur: a woody stub about
5 mm thick and 6-15 mm long standing out of the branch, its tip swollen into
the scaly bourse from which all pedicels and the rosette leaves start. The
cluster generator puts the cluster's shared stalk point straight on the bark.
This script, per cluster (Flower_C<idx>_<K|S> empties parented to an AppleTree_*):
- finds the shared stalk point (lowest end of each pedicel, averaged) and the
  nearest point on the tree mesh;
- grows a spur from just inside the bark, pointing between the bark normal and
  the cluster axis, tilted up, with a slight bend and a bourse at the tip;
- moves the cluster's flowers so their stalks start on top of the bourse.
Spur geometry is added to the tree mesh itself (bark material, cylindrical
UVs), so masks, the wood labels and the USD export treat it as twig wood.

Run it before add_leaf_rosettes.py, which then puts the rosette at the bourse.

    blender -b orchard_raw.blend --python scripts/add_spurs.py -- --out orchard_spurs.blend --seed 1
"""
import argparse
import math
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

import bmesh
import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree

CLUSTER_RE = re.compile(r"^Flower_C(\d+)_([KS])(\.\d+)?$")
SIDES = 10


def clusters():
    groups = defaultdict(list)
    for o in bpy.data.objects:
        if o.type == "EMPTY" and CLUSTER_RE.match(o.name) and o.parent is not None \
                and o.parent.name.startswith("AppleTree_") and o.parent.type == "MESH":
            groups[(o.parent.name, int(CLUSTER_RE.match(o.name).group(1)))].append(o)
    return groups


def stalk_point(flowers):
    """Shared stalk start (pedicel ends averaged) and the cluster axis towards the heads."""
    ends, heads = [], []
    for f in flowers:
        inv = f.matrix_world.inverted()
        low = None
        for c in f.children_recursive:
            if c.type != "MESH" or "pedicel" not in c.name.lower():
                continue
            m = inv @ c.matrix_world
            for v in c.data.vertices:
                p = m @ v.co
                if low is None or p.z < low.z:
                    low = p
        z = 0.0 if low is None else low.z
        ends.append(f.matrix_world @ Vector((0.0, 0.0, z)))
        heads.append(f.matrix_world.translation.copy())
    a = sum(ends, Vector()) / len(ends)
    axis = sum(heads, Vector()) / len(heads) - a
    return a, axis.normalized() if axis.length > 1e-6 else Vector((0, 0, 1))


def frame(d):
    x = d.orthogonal().normalized()
    return x, d.cross(x).normalized()


def spur_rings(base, d, length, radius, rng):
    """Ring centres, radii and directions along a slightly bent spur with a bourse at the tip."""
    bend = frame(d)[0] * rng.uniform(-1, 1) + frame(d)[1] * rng.uniform(-1, 1)
    bend = bend.normalized() * rng.uniform(0.0, 0.12) * length if bend.length > 1e-6 else Vector()
    bourse = rng.uniform(1.3, 1.6)
    ts = [0.0, 0.15, 0.35, 0.55, 0.7, 0.8, 0.88, 0.94, 0.98, 1.0]
    rings = []
    for t in ts:
        c = base + d * (length * t) + bend * math.sin(math.pi * t)
        r = radius * (1.0 - 0.15 * t)
        if t >= 0.7:  # bourse: swell, then round off to the flat top the stalks start from
            s = (t - 0.7) / 0.3
            r = radius * (0.9 + (bourse - 0.9) * math.sin(math.pi * min(s * 1.25, 1.0) / 2))
            if t >= 0.98:
                r *= 0.75 if t < 1.0 else 0.45
        rings.append((c, r * (1.0 + 0.04 * rng.uniform(-1, 1))))
    return rings


def add_spur(bm, uv, mat_index, rings, d, rng):
    x, y = frame(d)
    phase = rng.uniform(0, 2 * math.pi)
    vlen = 0.0
    prev_c = None
    loops = []
    for c, r in rings:
        if prev_c is not None:
            vlen += (c - prev_c).length
        prev_c = c
        ring = []
        for k in range(SIDES):
            a = phase + 2 * math.pi * k / SIDES
            ring.append(bm.verts.new(c + (x * math.cos(a) + y * math.sin(a)) * r))
        loops.append((ring, vlen))
    for (r0, v0), (r1, v1) in zip(loops, loops[1:]):
        for k in range(SIDES):
            k1 = (k + 1) % SIDES
            f = bm.faces.new((r0[k], r0[k1], r1[k1], r1[k]))
            f.material_index = mat_index
            f.smooth = True
            for loop, (u, v) in zip(f.loops, ((k, v0), (k + 1, v0), (k + 1, v1), (k, v1))):
                loop[uv].uv = (u / SIDES * 0.25, v / 40.0)  # ~bark texel scale: 40 mm per tile
    top = bm.verts.new(rings[-1][0] + d * rings[-1][1] * 0.3)
    ring = loops[-1][0]
    for k in range(SIDES):
        f = bm.faces.new((ring[k], ring[(k + 1) % SIDES], top))
        f.material_index = mat_index
        f.smooth = True
        for loop in f.loops:
            loop[uv].uv = (0.5, 0.5)
    return top.co.copy()


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--length", type=float, nargs=2, default=(6.0, 13.0), help="spur length above the bark (mm)")
    ap.add_argument("--radius", type=float, nargs=2, default=(2.2, 3.0), help="spur radius at the base (mm)")
    ap.add_argument("--embed", type=float, default=1.5, help="how far the spur base starts inside the bark (mm)")
    ap.add_argument("--up", type=float, default=0.5, help="weight of world up in the spur direction")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    rng = random.Random(a.seed)

    groups = clusters()
    by_tree = defaultdict(list)
    for (tree, idx), flowers in sorted(groups.items()):
        by_tree[tree].append((idx, flowers))
    n = 0
    lengths = []
    for tree_name, items in sorted(by_tree.items()):
        tree = bpy.data.objects[tree_name]
        mw, inv = tree.matrix_world, tree.matrix_world.inverted()
        mats = [m.name if m else "" for m in tree.data.materials]
        mat_index = next((i for i, m in enumerate(mats) if "bark" in m.lower()), 0)
        dg = bpy.context.evaluated_depsgraph_get()
        bvh = BVHTree.FromObject(tree, dg)  # tree-local
        bm = bmesh.new()
        bm.from_mesh(tree.data)
        uv = bm.loops.layers.uv.active or bm.loops.layers.uv.new("UVMap")
        for idx, flowers in items:
            a_w, axis = stalk_point(flowers)
            a_l = inv @ a_w
            hit = bvh.find_nearest(a_l)
            if hit[0] is None:
                continue
            p_l, normal_l = hit[0], hit[1]
            out = a_l - p_l
            n_l = out.normalized() if out.length > 0.5 else normal_l.normalized()
            axis_l = (inv.to_3x3() @ axis).normalized()
            if n_l.dot(axis_l) < 0:
                n_l = -n_l
            up_l = (inv.to_3x3() @ Vector((0, 0, 1))).normalized()
            d = (n_l + 0.8 * axis_l + a.up * up_l).normalized()
            length = rng.uniform(*a.length)
            radius = rng.uniform(*a.radius)
            base = p_l - d * a.embed
            rings = spur_rings(base, d, length + a.embed, radius, rng)
            tip_l = add_spur(bm, uv, mat_index, rings, d, rng)
            delta = mw @ tip_l - a_w
            for f in flowers:
                m = f.matrix_world.copy()
                m.translation += delta
                f.matrix_world = m
            lengths.append(length)
            n += 1
        bm.to_mesh(tree.data)
        bm.free()
        tree.data.update()
    print(f"spurs: {n} clusters on {len(by_tree)} trees, length {min(lengths):.1f}-{max(lengths):.1f} mm"
          if lengths else "spurs: no clusters found")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(a.out.resolve()), compress=False)


if __name__ == "__main__":
    main(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
