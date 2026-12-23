"""Grow the foliage of an orchard from bloom to the fruitlet stage.

Run after scripts/add_fruitlets.py. Between bloom and the fruitlet stage the spur
leaves expand and the bourse (the swollen spur tip under the cluster) sends out a
leafy shoot beside the fruitlets, so fruitlets are far more hidden by leaves than
flowers were. Per cluster:
- the spur's rosette leaves (Leaf_C<idx>_<i> from scripts/add_leaf_rosettes.py)
  grow by --grow (a,b: drawn per leaf), less where the grown leaf would cut
  through a fruitlet or the wood;
- with probability --shoot-p a bourse shoot: a green stem of --shoot-mm from the
  spur, leaning --lean degrees away from the cluster axis, with 3-6 leaves in a
  2/5 spiral, the youngest near the tip small and folded. Each shoot leaf is
  tried against the fruitlets, the wood and the leaves already there and redrawn
  (smaller and flatter) or left out on a hit, as in add_leaf_rosettes.py.

New objects: Shoot_C<idx> (stem) and Leaf_B<idx>_<i> (shoot leaves), parented to
the tree. They carry no label: the dataset generator treats them as background,
like every other leaf.

    blender -b orchard_fr.blend --python scripts/add_fruitlet_foliage.py -- --out orchard_fr_leafy.blend --seed 61
"""
import argparse
import math
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

import bpy
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from add_leaf_rosettes import MATURE, YOUNG, hits_wood, leaf_tree, make_leaf, world_tree  # noqa: E402

FRUIT_RE = re.compile(r"^Fruitlet_C(\d+)_([KS])(\.\d+)?$")
LEAF_RE = re.compile(r"^Leaf_C(\d+)_\d+(\.\d+)?$")


def fruitlet_clusters():
    groups = defaultdict(list)
    for o in bpy.data.objects:
        m = FRUIT_RE.match(o.name)
        if m and o.parent is not None and o.parent.name.startswith("AppleTree_"):
            groups[(o.parent.name, int(m.group(1)))].append(o)
    return groups


def rosette_leaves():
    groups = defaultdict(list)
    for o in bpy.data.objects:
        m = LEAF_RE.match(o.name)
        if m and o.type == "MESH" and o.parent is not None:
            groups[(o.parent.name, int(m.group(1)))].append(o)
    return groups


def spur_and_axis(fruitlets):
    """Shared stalk point (lowest end of every pedicel, averaged) and the cluster axis."""
    ends, heads = [], []
    for root in fruitlets:
        down = -(root.matrix_world.to_3x3() @ Vector((0, 0, 1))).normalized()
        best = None
        for p in root.children_recursive:
            if p.type != "MESH" or "_pedicel" not in p.name:
                continue
            mw = p.matrix_world
            for v in p.data.vertices:
                w = mw @ v.co
                d = (w - root.matrix_world.translation).dot(down)
                if best is None or d > best[0]:
                    best = (d, w)
        if best is not None:
            ends.append(best[1])
        heads.append(root.matrix_world.translation.copy())
    if not ends:
        return None, None
    spur = sum(ends, Vector()) / len(ends)
    axis = sum(heads, Vector()) / len(heads) - spur
    return spur, axis.normalized() if axis.length > 1e-6 else Vector((0, 0, 1))


def stem_material():
    name = "BourseShoot_Material"
    if name in bpy.data.materials:
        return bpy.data.materials[name]
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = next(n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    bsdf.inputs["Base Color"].default_value = (0.16, 0.22, 0.06, 1)  # young green shoot, a little bronzed
    bsdf.inputs["Roughness"].default_value = 0.55
    return mat


def bezier(p0, p1, p2, t):
    return p0 * (1 - t) ** 2 + p1 * 2 * t * (1 - t) + p2 * t * t


def make_stem(name, pts, r0, r1, collection, sides=8):
    """Tube along the points, radius r0 at the base to r1 at the tip, capped."""
    verts, faces = [], []
    n = len(pts)
    up = Vector((0, 0, 1))
    for i, p in enumerate(pts):
        t = (pts[min(i + 1, n - 1)] - pts[max(i - 1, 0)]).normalized()
        x = t.cross(up)
        x = x.normalized() if x.length > 1e-3 else t.orthogonal().normalized()
        y = t.cross(x)
        r = r0 + (r1 - r0) * i / (n - 1)
        for k in range(sides):
            a = 2 * math.pi * k / sides
            verts.append(p + (x * math.cos(a) + y * math.sin(a)) * r)
    for i in range(n - 1):
        for k in range(sides):
            a, b = i * sides + k, i * sides + (k + 1) % sides
            faces.append((a, b, b + sides, a + sides))
    verts.append(pts[-1])
    tip = len(verts) - 1
    faces += [((n - 1) * sides + k, (n - 1) * sides + (k + 1) % sides, tip) for k in range(sides)]
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(v) for v in verts], [], faces)
    me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    me.materials.append(stem_material())
    ob = bpy.data.objects.new(name, me)
    collection.objects.link(ob)
    return ob


def remove(obj):
    mesh = obj.data
    bpy.data.objects.remove(obj)
    bpy.data.meshes.remove(mesh)


def reparent(obj, parent):
    mw = obj.matrix_world.copy()
    obj.parent = parent
    obj.matrix_world = mw


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--grow", type=float, nargs=2, default=(1.25, 1.6), help="rosette leaf growth factor")
    ap.add_argument("--shoot-p", type=float, default=0.85, help="share of clusters with a bourse shoot")
    ap.add_argument("--shoot-mm", type=float, nargs=2, default=(20.0, 90.0), help="bourse shoot length")
    ap.add_argument("--lean", type=float, nargs=2, default=(30.0, 70.0), help="deg from the cluster axis")
    ap.add_argument("--leaf-mm", type=float, nargs=2, default=(45.0, 75.0), help="grown shoot leaf length")
    a = ap.parse_args(argv)

    rng = random.Random(a.seed)
    collection = bpy.data.collections.new("FruitletFoliage")
    bpy.context.scene.collection.children.link(collection)
    depsgraph = bpy.context.evaluated_depsgraph_get()
    wood_objs = [o for o in bpy.data.objects if o.type == "MESH" and o.name.startswith("AppleTree")]
    wood = world_tree(wood_objs, depsgraph)
    clusters = fruitlet_clusters()
    rosettes = rosette_leaves()
    grown = shrunk = shoots = placed = dropped = no_room = in_wood = 0
    for n_done, ((tree_name, idx), fruits) in enumerate(sorted(clusters.items())):
        if n_done % 10 == 0:
            print(f"cluster {n_done}/{len(clusters)}: {shoots} shoots, {placed} shoot leaves", flush=True)
        tree = bpy.data.objects[tree_name]
        spur, axis = spur_and_axis(fruits)
        if spur is None:
            continue
        fruit_meshes = [m for f in fruits for m in f.children_recursive if m.type == "MESH"]
        fruit_bvh = world_tree(fruit_meshes, depsgraph)

        # 1. spur leaves expand; back off where they would cut a fruitlet or the wood
        others = []
        for leaf in rosettes.get((tree_name, idx), []):
            base = leaf.matrix_world.copy()
            length = leaf.dimensions.length
            g = rng.uniform(*a.grow)
            for f in (g, 1 + (g - 1) * 0.6, 1 + (g - 1) * 0.3, 1.0):
                leaf.matrix_world = base @ Matrix.Scale(f, 4)
                mine = leaf_tree(leaf)
                if f == 1.0 or not ((fruit_bvh and mine.overlap(fruit_bvh)) or hits_wood(leaf, wood, length * f, 0.2)):
                    break
            grown += f > 1.0
            shrunk += f < g
            others.append(leaf_tree(leaf))

        # 2. the bourse shoot beside the cluster
        if rng.random() > a.shoot_p:
            continue
        side = axis.cross(Vector((0, 0, 1)))
        side = side.normalized() if side.length > 1e-3 else Vector((1, 0, 0))
        other = axis.cross(side).normalized()
        length = rng.uniform(*a.shoot_mm)
        stem, why = None, None
        for attempt in range(8):  # a new side of the cluster, a little shorter, on each retry
            az = rng.uniform(0, 2 * math.pi)
            out = side * math.cos(az) + other * math.sin(az)
            lean = math.radians(rng.uniform(*a.lean))
            d0 = (axis * math.cos(lean) + out * math.sin(lean)).normalized()
            # shoots bend upwards towards the light
            d1 = (d0 + Vector((0, 0, 0.6))).normalized()
            p0 = spur + d0 * 2.0
            p1 = p0 + d0 * length * 0.5
            p2 = p1 + d1 * length * 0.5
            pts = [bezier(p0, p1, p2, i / 10) for i in range(11)]
            stem = make_stem(f"Shoot_C{idx:02d}", pts, rng.uniform(1.3, 1.8), rng.uniform(0.6, 0.9), collection)
            # the base sits in the bourse; test the stem from 15% of its length on
            mw = stem.matrix_world
            far = [p.vertices[:] for p in stem.data.polygons if p.index >= 2 * 8]
            stem_bvh = BVHTree.FromPolygons([mw @ v.co for v in stem.data.vertices], far)
            why = ("fruit" if fruit_bvh and stem_bvh.overlap(fruit_bvh)
                   else "wood" if wood and stem_bvh.overlap(wood) else None)
            if why is None:
                break
            remove(stem)
            stem = None
            length *= 0.9
        if stem is None:
            no_room += why == "fruit"
            in_wood += why == "wood"
            continue
        reparent(stem, tree)
        shoots += 1
        n_leaf = max(2, min(6, int(length / 15) + rng.randint(0, 2)))
        phase = rng.uniform(0, 2 * math.pi)
        for i in range(n_leaf):
            t = 0.25 + 0.75 * (i + 1) / n_leaf
            pos = bezier(p0, p1, p2, t)
            tang = (bezier(p0, p1, p2, min(t + 0.02, 1)) - bezier(p0, p1, p2, max(t - 0.02, 0))).normalized()
            young = (i + 1) / n_leaf  # 1 at the tip: smaller, more folded
            ok, obj = False, None
            for attempt in range(15):
                relax = attempt / 15
                shape = {"fold": rng.uniform(15, 45) + 35 * young ** 2, "roll": rng.choice([0, 0, rng.uniform(0.5, 0.9)]),
                         "crinkle": rng.uniform(0.2, 0.5), "droop": rng.uniform(0.2, 0.9) + 0.6 * relax,
                         "seed": rng.uniform(0, 100)}
                size = rng.uniform(*a.leaf_mm) * (1 - 0.55 * young ** 3) * (1 - 0.3 * relax)
                sheet = rng.choice(MATURE if rng.random() < 0.5 else YOUNG)
                if obj is not None:
                    remove(obj)
                obj = make_leaf(f"Leaf_B{idx:02d}_{i}", sheet, rng.randrange(10), size, shape, collection)
                # 2/5 phyllotaxis round the shoot, the blade out 40-75 deg from it
                ang = phase + i * 2 * math.pi * 0.4 + rng.uniform(-0.3, 0.3)
                ref = tang.orthogonal().normalized()
                ref2 = tang.cross(ref)
                radial = ref * math.cos(ang) + ref2 * math.sin(ang)
                spread = math.radians(rng.uniform(40, 75) + 15 * relax)
                d = (tang * math.cos(spread) + radial * math.sin(spread)).normalized()
                x = d.cross(Vector((0, 0, 1)))
                x = x.normalized() if x.length > 1e-6 else ref
                z = x.cross(d).normalized()
                if z.z < 0:
                    x, z = -x, -z
                obj.matrix_world = Matrix.Translation(pos) @ Matrix((x, d, z)).transposed().to_4x4()
                mine = leaf_tree(obj)
                if hits_wood(obj, wood, size, 0.15):
                    continue
                if (fruit_bvh and mine.overlap(fruit_bvh)) or any(mine.overlap(p) for p in others):
                    continue
                ok = True
                break
            if ok:
                others.append(mine)
                reparent(obj, tree)
                placed += 1
            else:
                remove(obj)
                dropped += 1
    print(f"foliage: {len(clusters)} clusters; rosette leaves grown {grown} (backed off {shrunk}); "
          f"{shoots} bourse shoots (lost {no_room} to fruitlets, {in_wood} to wood), {placed} shoot leaves placed, {dropped} dropped")
    bpy.ops.wm.save_as_mainfile(filepath=str(Path(a.out).resolve()), compress=False)


if __name__ == "__main__":
    main(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
