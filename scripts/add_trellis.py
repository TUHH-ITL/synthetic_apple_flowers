"""Add the trellis (one wooden post per tree, two wires per row) to an orchard .blend.

Real orchard (user, 2026-12-22): every tree has a rectangular wooden post beside it,
as tall as the median tree; two wires of about 4 mm run from post to post at about
1.60 m and 1.90 m. Posts use the Poly Haven rough_wood texture (CC0), tinted per post
between weathered grey and brown. Wires are dark coated/weathered steel by default
(the real wires look dark and dull in the ZED X frames), lighter galvanised steel with
probability --galvanised.

Trees are the root objects named AppleTree*; rows are found by clustering the tree
positions across the row direction (nearest neighbours lie along the row).
Scene units are detected from the tree size (Sapling orchards are in mm).

Every new object gets the custom property "semantic" ("post" or "wire"), and the
posts "post_id", wires "wire_id", for the dataset generator and the USD export.

    blender -b ORCHARD.blend --python scripts/add_trellis.py -- --out OUT.blend [--seed 0]
"""
import argparse
import math
import random
import statistics
import sys
from pathlib import Path

import bpy
from mathutils import Vector

ROOT = Path(__file__).resolve().parents[1]
WOOD = ROOT / "assets/polyhaven/rough_wood"


def parse(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--wire-heights", type=float, nargs="+", default=[1.60, 1.90], help="m")
    ap.add_argument("--wire-jitter", type=float, default=0.08,
                    help="m, uniform +- per row and wire: the heights are estimated from photos only "
                         "(the post bases are rarely visible in the labelled frames, so they could not "
                         "be measured)")
    ap.add_argument("--wire-diameter", type=float, default=0.004, help="m")
    ap.add_argument("--sag", type=float, default=0.012, help="m of sag per 1 m span")
    ap.add_argument("--post-size", type=float, nargs=2, default=[0.07, 0.05], help="m, across x along")
    ap.add_argument("--post-offset", type=float, default=0.12, help="m from trunk, along the row")
    ap.add_argument("--galvanised", type=float, default=0.25)
    ap.add_argument("--extend", type=float, default=0.6, help="m of wire beyond the end posts")
    return ap.parse_args(argv)


def tree_roots():
    return sorted((o for o in bpy.data.objects if o.name.startswith("AppleTree") and o.parent is None),
                  key=lambda o: o.name)


def world_height(obj):
    """Top of the tree (object and all its descendants) in world units."""
    deps = bpy.context.evaluated_depsgraph_get()
    top = -math.inf
    for o in [obj, *obj.children_recursive]:
        if o.type != "MESH":
            continue
        ev = o.evaluated_get(deps)
        for c in ev.bound_box:
            top = max(top, (ev.matrix_world @ Vector(c)).z)
    return top - obj.matrix_world.translation.z


def rows_of(trees, unit):
    """Group trees into rows. Returns (along_axis, [[tree, ...], ...]) with trees sorted along the row."""
    # Along-row axis = direction to each tree's nearest neighbour (trees in a row are
    # closer than rows), by majority vote.
    votes = 0
    for t in trees:
        p = t.matrix_world.translation
        others = [o.matrix_world.translation for o in trees if o is not t]
        if not others:
            continue
        q = min(others, key=lambda o: (o - p).xy.length)
        votes += 1 if abs(q.x - p.x) >= abs(q.y - p.y) else -1
    along = 0 if votes >= 0 else 1
    across = 1 - along
    by = sorted(trees, key=lambda t: t.matrix_world.translation[across])
    rows, cur = [], [by[0]]
    for t in by[1:]:
        if abs(t.matrix_world.translation[across] - cur[-1].matrix_world.translation[across]) > 1.0 / unit:
            rows.append(cur)
            cur = []
        cur.append(t)
    rows.append(cur)
    return along, [sorted(r, key=lambda t: t.matrix_world.translation[along]) for r in rows]


def wood_material(name, rng, unit):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    coord = nt.nodes.new("ShaderNodeTexCoord")
    mapping = nt.nodes.new("ShaderNodeMapping")
    nt.links.new(coord.outputs["Object"], mapping.inputs["Vector"])
    # Uniform scale (no stretch): one texture tile covers 0.30-0.40 m of post;
    # object coordinates are in scene units.
    k = unit / rng.uniform(0.30, 0.40)
    mapping.inputs["Scale"].default_value = (k, k, k)
    mapping.inputs["Location"].default_value = (rng.random(), rng.random(), rng.random())

    def tex(fname, colour):
        n = nt.nodes.new("ShaderNodeTexImage")
        n.image = bpy.data.images.load(str(WOOD / fname), check_existing=True)
        n.image.colorspace_settings.name = "sRGB" if colour else "Non-Color"
        n.projection = "BOX"
        n.projection_blend = 0.2
        nt.links.new(mapping.outputs["Vector"], n.inputs["Vector"])
        return n

    diff = tex("rough_wood_diff_2k.jpg", True)
    # Per-post weathering: towards silver grey (sun-bleached) or warmer brown.
    hsv = nt.nodes.new("ShaderNodeHueSaturation")
    hsv.inputs["Saturation"].default_value = rng.uniform(0.35, 1.1)
    hsv.inputs["Value"].default_value = rng.uniform(0.9, 1.6)
    hsv.inputs["Hue"].default_value = rng.uniform(0.49, 0.51)
    nt.links.new(diff.outputs["Color"], hsv.inputs["Color"])
    nt.links.new(hsv.outputs["Color"], bsdf.inputs["Base Color"])
    rough = tex("rough_wood_rough_2k.jpg", False)
    nt.links.new(rough.outputs["Color"], bsdf.inputs["Roughness"])
    nor = tex("rough_wood_nor_gl_2k.jpg", False)
    nmap = nt.nodes.new("ShaderNodeNormalMap")
    nt.links.new(nor.outputs["Color"], nmap.inputs["Color"])
    nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def wire_material(name, rng, galvanised):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = next(n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    if galvanised:
        v = rng.uniform(0.25, 0.45)
        bsdf.inputs["Base Color"].default_value = (v, v * 1.01, v * 1.03, 1)
        bsdf.inputs["Metallic"].default_value = 1.0
        bsdf.inputs["Roughness"].default_value = rng.uniform(0.3, 0.5)
    else:
        v = rng.uniform(0.035, 0.08)
        bsdf.inputs["Base Color"].default_value = (v, v * 1.08, v * 1.2, 1)
        bsdf.inputs["Metallic"].default_value = rng.uniform(0.3, 0.6)
        bsdf.inputs["Roughness"].default_value = rng.uniform(0.4, 0.6)
    return mat


def add_post(name, base, height, size, along, unit, mat, rng):
    bpy.ops.mesh.primitive_cube_add(size=1, location=base + Vector((0, 0, height / 2)))
    p = bpy.context.object
    p.name = name
    w_across, w_along = size
    sx, sy = (w_along, w_across) if along == 0 else (w_across, w_along)
    p.scale = (sx / unit, sy / unit, height)
    p.rotation_euler = (math.radians(rng.gauss(0, 1.0)), math.radians(rng.gauss(0, 1.0)),
                        math.radians(rng.gauss(0, 3)))
    bevel = p.modifiers.new("bevel", "BEVEL")
    bevel.width = 0.004 / unit
    bevel.segments = 2
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    p.data.materials.append(mat)
    p["semantic"] = "post"
    return p


def add_wire(name, points, radius, sag_per_m, unit, mat):
    """Polyline through the post contact points, sagging as a parabola between posts."""
    pts = []
    for a, b in zip(points[:-1], points[1:]):
        span = (b - a).length * unit
        n = max(4, int(span / 0.1))
        for i in range(n):
            t = i / n
            p = a.lerp(b, t)
            p.z -= 4 * sag_per_m * span * t * (1 - t) / unit
            pts.append(p)
    pts.append(points[-1])
    cu = bpy.data.curves.new(name, "CURVE")
    cu.dimensions = "3D"
    cu.bevel_depth = radius
    cu.bevel_resolution = 2
    sp = cu.splines.new("POLY")
    sp.points.add(len(pts) - 1)
    for sp_pt, p in zip(sp.points, pts):
        sp_pt.co = (*p, 1)
    ob = bpy.data.objects.new(name, cu)
    bpy.context.scene.collection.objects.link(ob)
    ob.data.materials.append(mat)
    bpy.context.view_layer.objects.active = ob
    for o in bpy.context.selected_objects:
        o.select_set(False)
    ob.select_set(True)
    bpy.ops.object.convert(target="MESH")
    ob = bpy.context.object
    ob["semantic"] = "wire"
    # world centreline (scene units) and radius, for the USD export's capsule colliders
    ob["centerline"] = [c for p in pts for c in p]
    ob["radius"] = radius
    return ob


def main(argv):
    a = parse(argv)
    rng = random.Random(a.seed)
    trees = tree_roots()
    if not trees:
        sys.exit("no AppleTree* root objects")
    heights_raw = [world_height(t) for t in trees]
    unit = 0.001 if statistics.median(heights_raw) > 100 else 1.0  # metres per scene unit
    heights = [h * unit for h in heights_raw]
    post_h = statistics.median(heights)
    along, rows = rows_of(trees, unit)
    print(f"trees {len(trees)} in {len(rows)} rows, unit {unit} m, heights {min(heights):.2f}-{max(heights):.2f} m, "
          f"post height (median) {post_h:.2f} m, rows along {'xy'[along]}")
    coll = bpy.data.collections.new("Trellis")
    bpy.context.scene.collection.children.link(coll)
    d_along = Vector((1, 0, 0)) if along == 0 else Vector((0, 1, 0))
    d_across = Vector((0, 1, 0)) if along == 0 else Vector((1, 0, 0))
    post_id = 0
    for r, row in enumerate(rows):
        side = rng.choice((-1, 1))  # posts on the same side of every tree in a row
        tops = []
        for t in row:
            base = t.matrix_world.translation.copy()
            base.z = 0
            base += d_along * (side * a.post_offset / unit)
            post = add_post(f"Post_{post_id:02d}", base, post_h / unit, a.post_size, along, unit,
                            wood_material(f"post_wood_{post_id:02d}", rng, unit), rng)
            post["post_id"] = post_id
            post["tree"] = t.name
            for c in post.users_collection:
                c.objects.unlink(post)
            coll.objects.link(post)
            tops.append(base)
            post_id += 1
        # Wires run on the far side of the posts (the side away from the row centre line).
        face = d_across * ((a.post_size[0] / 2 + a.wire_diameter / 2) / unit)
        for k, (label, h) in enumerate(zip(("lower", "upper"), a.wire_heights)):
            h += rng.uniform(-a.wire_jitter, a.wire_jitter)
            if h > post_h:
                print(f"  wire {label} at {h} m is above the posts ({post_h:.2f} m): clamped")
                h = post_h - 0.05
            pts = [b + face + Vector((0, 0, h / unit)) for b in tops]
            pts = [pts[0] - d_along * (a.extend / unit)] + pts + [pts[-1] + d_along * (a.extend / unit)]
            galv = rng.random() < a.galvanised
            w = add_wire(f"Wire_{label}_{r:02d}", pts, a.wire_diameter / 2 / unit, a.sag, unit,
                         wire_material(f"wire_{label}_{r:02d}", rng, galv))
            w["wire_id"] = 2 * r + k
            w["height_m"] = h
            for c in w.users_collection:
                c.objects.unlink(w)
            coll.objects.link(w)
            print(f"  row {r}: Wire_{label}_{r:02d} at {h:.2f} m, {'galvanised' if galv else 'dark'}")
    bpy.ops.wm.save_as_mainfile(filepath=str(Path(a.out).resolve()), compress=False)
    print("saved", a.out)


if __name__ == "__main__":
    main(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
