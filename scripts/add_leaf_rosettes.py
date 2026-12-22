"""Add a rosette of young leaves at the base of every flower cluster in an orchard.

Apple flowers and their first leaves come out of the same mixed bud on the
spur: at bloom each corymb sits in a rosette of five to eight young leaves,
while the shoot leaves along the branches have barely started. The Sapling
canopy does the opposite -- leaf cards spread along every branch, none at the
clusters -- so this script hides that canopy (--keep-canopy to keep it) and
puts the foliage where it is at bloom.

Each leaf is one photographed leaf from an AI leaf atlas, meshed along its own
outline by scripts/build_leaf_meshes.py, so the serrated margin is geometry and
the segmentation masks agree with the RGB without any alpha. Its shape -- fold
about the midrib, rolled margins, droop, crinkle -- is drawn per leaf, and its
pose is tried against the cluster's flowers and the leaves already placed:
a pose whose mesh intersects them is redrawn, smaller and flatter with every
retry, and a leaf that finds no free pose is left out. Leaves are also kept
out of the wood (trunk, branches, twigs): past its stalk end (--stalk-clear of
the leaf's length, where it is meant to touch the spur) a leaf may not cut
through any tree mesh. --no-wood-collision turns that off.

    blender -b results/ai_textures/tree/tree_ai.blend \\
        --python scripts/add_leaf_rosettes.py -- --out results/ai_textures/tree/tree_ai_leaves.blend
"""
import argparse
import math
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector, noise
from mathutils.bvhtree import BVHTree

ROOT = Path(__file__).resolve().parent.parent
ATLASES = ROOT / "assets" / "ai_parts"
YOUNG = ("leaf_young_1", "leaf_young_2", "leaf_young_5")
MATURE = ("leaf_young_3", "leaf_young_4")
MESH_LENGTH = 60.0  # mm, the length build_leaf_meshes.py scaled every leaf to


def leaf_material(sheet):
    """Principled + Translucent on one leaf atlas; paler back faces stand in
    for the underside until there is an underside sheet."""
    name = f"Leaf_ai_{sheet}"
    if name in bpy.data.materials:
        return bpy.data.materials[name]
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    nodes.clear()
    out = nodes.new("ShaderNodeOutputMaterial")
    bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Roughness"].default_value = 0.6
    uv = nodes.new("ShaderNodeTexCoord")

    def image(fname, colour):
        node = nodes.new("ShaderNodeTexImage")
        node.image = bpy.data.images.load(str(ATLASES / sheet / fname), check_existing=True)
        node.image.colorspace_settings.name = "sRGB" if colour else "Non-Color"
        node.extension = "EXTEND"
        links.new(uv.outputs["UV"], node.inputs["Vector"])
        return node

    base = image("base_color.png", True)
    pale = nodes.new("ShaderNodeHueSaturation")
    # a real underside is lighter and less saturated, but still green; 0.6 / 1.35
    # read as grey-blue next to the tops in the first tree renders
    pale.inputs["Hue"].default_value = 0.51
    pale.inputs["Saturation"].default_value = 0.8
    pale.inputs["Value"].default_value = 1.2
    links.new(base.outputs["Color"], pale.inputs["Color"])
    geometry = nodes.new("ShaderNodeNewGeometry")
    side = nodes.new("ShaderNodeMix")
    side.data_type = "RGBA"
    links.new(geometry.outputs["Backfacing"], side.inputs["Factor"])
    links.new(base.outputs["Color"], side.inputs["A"])
    links.new(pale.outputs["Color"], side.inputs["B"])
    links.new(side.outputs["Result"], bsdf.inputs["Base Color"])
    normal = image("normal.png", False)
    normal_map = nodes.new("ShaderNodeNormalMap")
    normal_map.inputs["Strength"].default_value = 0.5
    links.new(normal.outputs["Color"], normal_map.inputs["Color"])
    links.new(normal_map.outputs["Normal"], bsdf.inputs["Normal"])
    # a leaf passes far less light than a petal, but backlit it still glows
    through = nodes.new("ShaderNodeMix")
    through.data_type = "RGBA"
    through.blend_type = "MULTIPLY"
    through.inputs["Factor"].default_value = 1.0
    through.inputs["B"].default_value = (0.35, 0.35, 0.35, 1.0)
    links.new(side.outputs["Result"], through.inputs["A"])
    translucent = nodes.new("ShaderNodeBsdfTranslucent")
    links.new(through.outputs["Result"], translucent.inputs["Color"])
    add = nodes.new("ShaderNodeAddShader")
    links.new(bsdf.outputs["BSDF"], add.inputs[0])
    links.new(translucent.outputs["BSDF"], add.inputs[1])
    links.new(add.outputs["Shader"], out.inputs["Surface"])
    return mat


_meshes = {}


def leaf_source(sheet):
    if sheet not in _meshes:
        _meshes[sheet] = np.load(ATLASES / sheet / "leaf_meshes.npz")
    return _meshes[sheet]


def deform(x, y, length, width, blade, shape):
    """Shape a flat leaf point (mm, stalk end at the origin, tip along +Y)."""
    s = max(0.0, (y - blade) / max(length - blade, 1e-6))
    a = math.radians(shape["fold"]) * min(1.0, s * 6 + 0.2)
    x2, z = math.copysign(abs(x) * math.cos(a), x), abs(x) * math.sin(a)
    if shape["roll"]:
        r = width * shape["roll"]
        t = x / r
        x2, z = r * math.sin(t), r * (1 - math.cos(t)) + z * 0.3
    edge = min(1.0, abs(x) / width)
    z += width * 0.06 * shape["crinkle"] * min(1.0, edge * 3) * noise.noise(
        Vector((x / (width * 0.3), y / (width * 0.3), shape["seed"])))
    k = shape["droop"] / max(length, 1e-6)
    if k > 1e-6 and y > blade:
        ang = (y - blade) * k
        r = 1 / k
        return Vector((x2, blade + r * math.sin(ang) - z * math.sin(ang),
                       -r * (1 - math.cos(ang)) + z * math.cos(ang)))
    return Vector((x2, y, z))


def make_leaf(name, sheet, cell, length, shape, collection):
    data = leaf_source(sheet)
    f = length / MESH_LENGTH
    verts = data[f"cell{cell}_verts"] * f
    faces = data[f"cell{cell}_faces"]
    uvs = data[f"cell{cell}_uv"]
    blade = float(data[f"cell{cell}_blade"]) * f
    full = verts[:, 1].max()
    width = np.abs(verts[:, 0]).max()
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata([deform(x, y, full, width, blade, shape) for x, y in verts], [], faces.tolist())
    layer = mesh.uv_layers.new(name="UVMap")
    loop_vertex = np.empty(len(mesh.loops), dtype=np.int64)
    mesh.loops.foreach_get("vertex_index", loop_vertex)
    layer.data.foreach_set("uv", uvs[loop_vertex].ravel())
    mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
    mesh.materials.append(leaf_material(sheet))
    obj = bpy.data.objects.new(name, mesh)
    collection.objects.link(obj)
    return obj


def world_tree(objects, depsgraph):
    verts, polys = [], []
    for obj in objects:
        ev = obj.evaluated_get(depsgraph)
        me = ev.to_mesh()
        off = len(verts)
        mw = ev.matrix_world
        verts.extend(mw @ v.co for v in me.vertices)
        polys.extend([off + i for i in p.vertices] for p in me.polygons)
        ev.to_mesh_clear()
    return BVHTree.FromPolygons(verts, polys) if polys else None


def leaf_tree(obj, min_y=None):
    """BVH of a freshly made leaf. It has no modifiers or shape keys, so its
    world vertices are its mesh vertices times the matrix: no depsgraph update,
    which on a full orchard costs seconds per call. With min_y, only the faces
    whose vertices all lie beyond min_y along the leaf (local +Y, mm from the
    stalk end): the blade without the stalk that touches the wood."""
    mw = obj.matrix_world
    co = obj.data.vertices
    verts = [mw @ v.co for v in co]
    polys = [p.vertices[:] for p in obj.data.polygons]
    if min_y is not None:
        polys = [p for p in polys if min(co[i].co.y for i in p) >= min_y]
        if not polys:
            return None
    return BVHTree.FromPolygons(verts, polys)


def hits_wood(obj, wood, length, clear):
    if wood is None:
        return False
    blade = leaf_tree(obj, clear * length)
    return blade is not None and bool(blade.overlap(wood))


def card_anchors(cards):
    """(base, direction, parent) of every Sapling leaf card.

    A card is a quad whose long axis runs from the twig out to the leaf tip; of
    its two short edges the base is the one nearer the tree's wood.
    """
    anchors = []
    for obj in cards:
        tree = obj.parent
        wood = None
        if tree is not None and tree.type == "MESH":
            mw = tree.matrix_world
            wood = BVHTree.FromPolygons([mw @ v.co for v in tree.data.vertices],
                                        [p.vertices[:] for p in tree.data.polygons])
        mw = obj.matrix_world
        verts = [mw @ v.co for v in obj.data.vertices]
        for poly in obj.data.polygons:
            if len(poly.vertices) != 4:
                continue
            q = [verts[i] for i in poly.vertices]
            edges = [((q[i] + q[(i + 1) % 4]) / 2, (q[i] - q[(i + 1) % 4]).length) for i in range(4)]
            # the two short edges are opposite each other
            short = min(range(2), key=lambda i: edges[i][1] + edges[i + 2][1])
            ends = [edges[short][0], edges[short + 2][0]]
            if wood is not None:
                ends.sort(key=lambda e: (wood.find_nearest(e)[3] or 0.0))
            base, tip = ends
            d = tip - base
            if d.length > 1e-6:
                # Sapling hangs its cards a little off the twig; start the tuft
                # on the wood itself so it does not float
                if wood is not None:
                    hit = wood.find_nearest(base)
                    if hit[0] is not None and hit[3] < 30.0:
                        base = hit[0]
                anchors.append((base, d.normalized(), tree))
    return anchors


def cluster_flowers():
    """Flower_C<idx>_<K|S> roots, grouped by cluster, with their mesh parts."""
    groups = defaultdict(list)
    for obj in bpy.data.objects:
        m = re.match(r"Flower_C(\d+)_([KS])", obj.name)
        if m and obj.parent is not None and obj.parent.name.startswith("AppleTree"):
            groups[(obj.parent.name, int(m.group(1)))].append(obj)
        elif m and obj.parent is None:
            groups[("", int(m.group(1)))].append(obj)
    return groups


def meshes_of(root):
    out = [root] if root.type == "MESH" else []
    for child in root.children_recursive:
        if child.type == "MESH":
            out.append(child)
    return out


def spur_and_axis(flowers):
    """Where the cluster's stalks meet (the lowest end of each pedicel, averaged)
    and the cluster axis (from there to the mean flower head)."""
    ends, heads = [], []
    for root in flowers:
        parts = meshes_of(root)
        stalks = [p for p in parts if "Pedicel" in p.name] or parts
        down = -(root.matrix_world.to_3x3() @ Vector((0, 0, 1))).normalized()
        best = None
        for p in stalks:
            mw = p.matrix_world
            for v in p.data.vertices:
                w = mw @ v.co
                d = (w - root.matrix_world.translation).dot(down)
                if best is None or d > best[0]:
                    best = (d, w)
        ends.append(best[1])
        heads.append(root.matrix_world.translation.copy())
    spur = sum(ends, Vector()) / len(ends)
    axis = (sum(heads, Vector()) / len(heads) - spur)
    return spur, axis.normalized() if axis.length > 1e-6 else Vector((0, 0, 1))


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--leaves", type=int, nargs=2, default=(5, 8), help="leaves per rosette, min max")
    ap.add_argument("--length", type=float, nargs=2, default=(35.0, 55.0), help="leaf length mm, min max")
    ap.add_argument("--mature-share", type=float, default=0.25,
                    help="share of leaves from the darker sheets")
    ap.add_argument("--keep-canopy", action="store_true", help="keep the Sapling leaf cards")
    ap.add_argument("--tuft-share", type=float, default=0.12,
                    help="share of the Sapling leaf-card positions that get a tuft of young leaves")
    ap.add_argument("--tuft-leaves", type=int, nargs=2, default=(2, 4))
    ap.add_argument("--anchor-share", type=float, default=1.0,
                    help="share of the scanned trees' stored leaf anchors that get a tuft "
                         "(0.5 matches the Sapling orchard's tuft count in the tree A/B)")
    ap.add_argument("--anchors", type=Path, default=None,
                    help=".npy of (x, y, z, dx, dy, dz) tuft anchors in world mm, used as they are "
                         "(e.g. from scripts/appleqsm/populate_tree.py) on top of any Sapling cards")
    ap.add_argument("--tuft-length", type=float, nargs=2, default=(22.0, 40.0), help="mm")
    ap.add_argument("--no-wood-collision", action="store_true",
                    help="let leaves cut through branches (the behaviour before 2026-12-22)")
    ap.add_argument("--stalk-clear", type=float, default=0.2,
                    help="share of the leaf length from the stalk end left out of the wood test")
    a = ap.parse_args(argv)

    rng = random.Random(a.seed)
    scene = bpy.context.scene
    collection = bpy.data.collections.new("LeafRosettes")
    scene.collection.children.link(collection)

    cards = [o for o in bpy.data.objects if o.type == "MESH" and "leaves" in o.name.lower()]
    anchors = card_anchors(cards)
    if not a.keep_canopy:
        for obj in cards:
            obj.hide_render = True
            obj.hide_set(True)
        print(f"hid {len(cards)} Sapling leaf object(s), {len(anchors)} cards")

    groups = cluster_flowers()
    depsgraph = bpy.context.evaluated_depsgraph_get()
    wood = None
    if not a.no_wood_collision:
        wood_objs = [o for o in bpy.data.objects if o.type == "MESH" and o.name.startswith("AppleTree")]
        wood = world_tree(wood_objs, depsgraph)
        print(f"wood collision against {len(wood_objs)} tree mesh(es)")
    wood_hits = 0
    placed_total, dropped_total = 0, 0
    for n_done, ((tree, idx), flowers) in enumerate(sorted(groups.items())):
        if n_done % 10 == 0:
            print(f"cluster {n_done}/{len(groups)}: {placed_total} leaves so far", flush=True)
        spur, axis = spur_and_axis(flowers)
        obstacles = world_tree([m for f in flowers for m in meshes_of(f)], depsgraph)
        # a frame around the cluster axis
        side = axis.cross(Vector((0, 0, 1)))
        side = side.normalized() if side.length > 1e-3 else Vector((1, 0, 0))
        other = axis.cross(side).normalized()
        placed = []
        n = rng.randint(*a.leaves)
        for i in range(n):
            sheet = rng.choice(MATURE if rng.random() < a.mature_share else YOUNG)
            cell = rng.randrange(10)
            obj, ok = None, False
            for attempt in range(25):
                relax = attempt / 25
                shape = {
                    "fold": rng.uniform(20, 60), "roll": rng.choice([0, 0, 0, rng.uniform(0.5, 0.9)]),
                    "crinkle": rng.uniform(0.2, 0.6), "droop": rng.uniform(0.0, 0.8) + 0.8 * relax,
                    "seed": rng.uniform(0, 100),
                }
                length = rng.uniform(*a.length) * (1 - 0.3 * relax)
                if obj is not None:
                    mesh = obj.data
                    bpy.data.objects.remove(obj)
                    bpy.data.meshes.remove(mesh)
                obj = make_leaf(f"Leaf_C{idx:02d}_{i}", sheet, cell, length, shape, collection)
                az = i * 2 * math.pi / n + rng.uniform(-0.5, 0.5)
                # angle away from the cluster axis: leaves splay out round the flowers
                spread = math.radians(rng.uniform(45, 85) + 20 * relax)
                d = (axis * math.cos(spread)
                     + (side * math.cos(az) + other * math.sin(az)) * math.sin(spread)).normalized()
                x = d.cross(axis)
                x = x.normalized() if x.length > 1e-6 else side
                z = x.cross(d).normalized()
                if z.dot(Vector((0, 0, 1))) < 0:  # upper side faces the sky
                    x, z = -x, -z
                obj.matrix_world = Matrix.Translation(spur + d * 3.0) @ Matrix((x, d, z)).transposed().to_4x4()
                mine = leaf_tree(obj)
                if hits_wood(obj, wood, length, a.stalk_clear):
                    wood_hits += 1
                    continue
                if not ((obstacles and mine.overlap(obstacles)) or any(mine.overlap(p) for p in placed)):
                    placed.append(mine)
                    ok = True
                    break
            if not ok:
                mesh = obj.data
                bpy.data.objects.remove(obj)
                bpy.data.meshes.remove(mesh)
                dropped_total += 1
            else:
                placed_total += 1
                if flowers[0].parent is not None:
                    mw = obj.matrix_world.copy()
                    obj.parent = flowers[0].parent
                    obj.matrix_world = mw
    print(f"rosettes on {len(groups)} clusters: {placed_total} leaves placed, {dropped_total} dropped")

    # Leaf buds on the branches open at bloom too: a few small young leaves
    # where Sapling put its leaf cards, which are where its buds would be.
    flowers_all = world_tree([m for fl in groups.values() for f in fl for m in meshes_of(f)], depsgraph)
    tufts = [anchor for anchor in anchors if rng.random() < a.tuft_share]
    if a.anchors is not None:
        tree_obj = next((o for o in bpy.data.objects if o.name.startswith("AppleTree") and o.type == "MESH"), None)
        for row in np.load(a.anchors):
            tufts.append((Vector(row[:3]), Vector(row[3:]).normalized(), tree_obj))
    # scanned trees (src/scan_trees.py) carry their anchors, in tree-local mm
    for tree_obj in bpy.data.objects:
        flat = tree_obj.get("leaf_anchors") if tree_obj.name.startswith("AppleTree") else None
        if not flat:
            continue
        m = tree_obj.matrix_world
        for row in np.asarray(list(flat), dtype=float).reshape(-1, 6):
            if rng.random() >= a.anchor_share:
                continue
            tufts.append((m @ Vector(row[:3]), (m.to_3x3() @ Vector(row[3:])).normalized(), tree_obj))
    tuft_leaves, tuft_dropped = 0, 0
    placed = []
    for t_i, (base, direction, parent) in enumerate(tufts):
        up = (direction + Vector((0, 0, 0.6))).normalized()
        side = up.cross(Vector((0, 0, 1)))
        side = side.normalized() if side.length > 1e-3 else Vector((1, 0, 0))
        other = up.cross(side).normalized()
        n = rng.randint(*a.tuft_leaves)
        for i in range(n):
            sheet = rng.choice(YOUNG)
            cell = rng.randrange(10)
            obj, ok = None, False
            for attempt in range(12):
                relax = attempt / 12
                shape = {"fold": rng.uniform(30, 70), "roll": rng.choice([0, 0, rng.uniform(0.5, 0.9)]),
                         "crinkle": rng.uniform(0.2, 0.6), "droop": rng.uniform(0.0, 0.5) + 0.6 * relax,
                         "seed": rng.uniform(0, 100)}
                length = rng.uniform(*a.tuft_length) * (1 - 0.3 * relax)
                if obj is not None:
                    mesh = obj.data
                    bpy.data.objects.remove(obj)
                    bpy.data.meshes.remove(mesh)
                obj = make_leaf(f"Leaf_T{t_i:03d}_{i}", sheet, cell, length, shape, collection)
                az = i * 2 * math.pi / n + rng.uniform(-0.6, 0.6)
                spread = math.radians(rng.uniform(25, 65))
                d = (up * math.cos(spread) + (side * math.cos(az) + other * math.sin(az)) * math.sin(spread)).normalized()
                x = d.cross(up)
                x = x.normalized() if x.length > 1e-6 else side
                z = x.cross(d).normalized()
                if z.dot(Vector((0, 0, 1))) < 0:
                    x, z = -x, -z
                obj.matrix_world = Matrix.Translation(base + d * 2.0) @ Matrix((x, d, z)).transposed().to_4x4()
                mine = leaf_tree(obj)
                if hits_wood(obj, wood, length, a.stalk_clear):
                    wood_hits += 1
                    continue
                if not ((flowers_all and mine.overlap(flowers_all)) or any(mine.overlap(p) for p in placed[-8:])):
                    placed.append(mine)
                    ok = True
                    break
            if ok:
                tuft_leaves += 1
                if parent is not None:
                    mw = obj.matrix_world.copy()
                    obj.parent = parent
                    obj.matrix_world = mw
            else:
                mesh = obj.data
                bpy.data.objects.remove(obj)
                bpy.data.meshes.remove(mesh)
                tuft_dropped += 1
    print(f"branch tufts: {len(tufts)} tufts, {tuft_leaves} leaves placed, {tuft_dropped} dropped")
    print(f"leaf poses redrawn for cutting the wood: {wood_hits}")
    bpy.ops.wm.save_as_mainfile(filepath=str(Path(a.out).resolve()))


if __name__ == "__main__":
    main(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
