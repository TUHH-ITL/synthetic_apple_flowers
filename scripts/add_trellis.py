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

Every post and wire gets the custom property "semantic" ("post" or "wire"), and the
posts "post_id", wires "wire_id", for the dataset generator and the USD export.

Details from the labelled real frames (2026-12-23):
- the post stands against the trunk (--post-offset -1: trunk radius + half the post);
- each wire is tied around every post with 1-2 turns (merged into the wire mesh, so
  the turns are "wire" and the export's capsule centreline stays the straight run);
- trunk and post are held together by 2-4 flat yellow ties (~9 mm tape around both);
- many rows have a black irrigation pipe (16-20 mm) at 0.35-0.6 m along the posts.
Ties and pipe get no "semantic": the real labels leave them background / ignore, so
they are distractors in the masks, not obstacles.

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
    ap.add_argument("--post-offset", type=float, default=-1.0,
                    help="m from trunk centre, along the row; <0: against the trunk (estimated radius + half post)")
    ap.add_argument("--bands", type=int, nargs=2, default=[2, 4], help="yellow ties per tree (min max)")
    ap.add_argument("--pipe", type=float, default=0.75, help="probability of an irrigation pipe per row")
    ap.add_argument("--wraps", type=float, nargs=2, default=[1.0, 2.0], help="turns of each wire around a post")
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


def trunk_centre_radius(tree, unit):
    """Trunk centre (world, z=0) and radius from the tree mesh vertices 0.25-0.6 m above its base."""
    base = tree.matrix_world.translation.copy()
    pts = []
    for o in [tree, *tree.children_recursive]:
        if o.type != "MESH" or o.get("semantic"):
            continue
        mw = o.matrix_world
        for v in o.data.vertices:
            w = mw @ v.co
            dz = (w.z - base.z) * unit
            if 0.25 < dz < 0.6 and ((w - base).xy.length * unit) < 0.12:
                pts.append(w)
    if len(pts) < 8:
        return Vector((base.x, base.y, 0)), 0.03 / unit
    c = sum(pts, Vector()) / len(pts)
    r = statistics.median((p - c).xy.length for p in pts)
    return Vector((c.x, c.y, 0)), max(r, 0.01 / unit)


def curve_object(name, pts, cyclic=False, bevel=0.0, extrude=0.0, mat=None):
    cu = bpy.data.curves.new(name, "CURVE")
    cu.dimensions = "3D"
    cu.bevel_depth = bevel
    cu.bevel_resolution = 2
    cu.extrude = extrude
    sp = cu.splines.new("POLY")
    sp.points.add(len(pts) - 1)
    for sp_pt, p in zip(sp.points, pts):
        sp_pt.co = (*p, 1)
    sp.use_cyclic_u = cyclic
    ob = bpy.data.objects.new(name, cu)
    bpy.context.scene.collection.objects.link(ob)
    if mat:
        ob.data.materials.append(mat)
    for o in bpy.context.selected_objects:
        o.select_set(False)
    bpy.context.view_layer.objects.active = ob
    ob.select_set(True)
    bpy.ops.object.convert(target="MESH")
    return bpy.context.object


def rect_loop(centre, half_x, half_y, z, n_side=6):
    """Points around a rectangle (rounded a little at the corners), counter-clockwise."""
    pts = []
    corners = [(half_x, half_y), (-half_x, half_y), (-half_x, -half_y), (half_x, -half_y)]
    for (x0, y0), (x1, y1) in zip(corners, corners[1:] + corners[:1]):
        for i in range(n_side):
            t = i / n_side
            pts.append(Vector((centre.x + x0 + (x1 - x0) * t, centre.y + y0 + (y1 - y0) * t, z)))
    return pts


def post_section(post, z, margin, n_side=6):
    """Loop of points around the (rotated, slightly leaning) post's cross-section at world
    height z, pushed out by margin; corners from the post mesh's bounding box."""
    mw = post.matrix_world
    bb = [Vector(c) for c in post.bound_box]
    zl = (min(c.z for c in bb), max(c.z for c in bb))
    xs = (min(c.x for c in bb), max(c.x for c in bb))
    ys = (min(c.y for c in bb), max(c.y for c in bb))
    corners = []
    for x, y in ((xs[1], ys[1]), (xs[0], ys[1]), (xs[0], ys[0]), (xs[1], ys[0])):
        pb, pt = mw @ Vector((x, y, zl[0])), mw @ Vector((x, y, zl[1]))
        t = (z - pb.z) / (pt.z - pb.z)
        corners.append(pb.lerp(pt, t))
    c = sum(corners, Vector()) / 4
    corners = [c + (q - c) + (q - c).normalized() * margin * 1.42 for q in corners]
    pts = []
    for q0, q1 in zip(corners, corners[1:] + corners[:1]):
        for i in range(n_side):
            q = q0.lerp(q1, i / n_side)
            pts.append(Vector((q.x, q.y, z)))
    return pts


def hull2d(pts):
    p = sorted(set((round(q.x, 6), round(q.y, 6)) for q in pts))
    if len(p) < 3:
        return p
    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lo, hi = [], []
    for q in p:
        while len(lo) >= 2 and cross(lo[-2], lo[-1], q) <= 0:
            lo.pop()
        lo.append(q)
    for q in reversed(p):
        while len(hi) >= 2 and cross(hi[-2], hi[-1], q) <= 0:
            hi.pop()
        hi.append(q)
    return lo[:-1] + hi[:-1]


def plain_material(name, rgb, rough, rng, spec=0.5):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = next(n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    j = rng.uniform(0.85, 1.1)
    bsdf.inputs["Base Color"].default_value = (rgb[0] * j, rgb[1] * j, rgb[2] * j, 1)
    bsdf.inputs["Roughness"].default_value = rough
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = spec
    return mat


def add_band(name, trunk_c, trunk_r, post, z, unit, mat, rng):
    """Flat tape (~9 mm) looped around trunk and post together, slightly tilted."""
    m = 0.0008 / unit
    pts = [Vector((trunk_c.x + (trunk_r + m) * math.cos(a), trunk_c.y + (trunk_r + m) * math.sin(a), 0))
           for a in (2 * math.pi * k / 32 for k in range(32))]
    pts += post_section(post, z, m + 0.0008 / unit, 3)
    hull = hull2d(pts)
    # 2D curve in the object's XY plane: extrude then runs along local z, giving an upright
    # tape; the object's small rotation tilts it like a hand-tied band.
    cu = bpy.data.curves.new(name, "CURVE")
    cu.dimensions = "2D"
    cu.fill_mode = "NONE"
    cu.extrude = rng.uniform(0.004, 0.0055) / unit
    sp = cu.splines.new("POLY")
    sp.points.add(len(hull) - 1)
    for sp_pt, (x, y) in zip(sp.points, hull):
        sp_pt.co = (x - trunk_c.x, y - trunk_c.y, 0, 1)
    sp.use_cyclic_u = True
    ob = bpy.data.objects.new(name, cu)
    bpy.context.scene.collection.objects.link(ob)
    ob.data.materials.append(mat)
    ob.location = (trunk_c.x, trunk_c.y, z)
    ob.rotation_euler = (math.radians(rng.uniform(-6, 6)), math.radians(rng.uniform(-6, 6)), 0)
    for o in bpy.context.selected_objects:
        o.select_set(False)
    bpy.context.view_layer.objects.active = ob
    ob.select_set(True)
    bpy.ops.object.convert(target="MESH")
    ob = bpy.context.object
    sol = ob.modifiers.new("thick", "SOLIDIFY")
    sol.thickness = 0.0007 / unit
    return ob


def add_wraps(post, z, radius, turns, unit):
    """Helix of `turns` turns of wire around the post at height z (points)."""
    m = radius * 1.2
    base = post_section(post, z, m, 6)
    n = int(len(base) * turns)
    pitch = radius * 2.4
    return [Vector((base[i % len(base)].x, base[i % len(base)].y, z + pitch * i / len(base))) for i in range(n + 1)]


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
        posts = []
        trunks = []
        w_across, w_along = a.post_size
        for t in row:
            tc, tr = trunk_centre_radius(t, unit)
            trunks.append((t, tc, tr))
            off = a.post_offset / unit if a.post_offset >= 0 else tr + (w_along / 2 + rng.uniform(0.0, 0.006)) / unit
            base = tc + d_along * (side * off)
            post = add_post(f"Post_{post_id:02d}", base, post_h / unit, a.post_size, along, unit,
                            wood_material(f"post_wood_{post_id:02d}", rng, unit), rng)
            post["post_id"] = post_id
            post["tree"] = t.name
            for c in post.users_collection:
                c.objects.unlink(post)
            coll.objects.link(post)
            tops.append(base)
            posts.append(post)
            post_id += 1
        # Wires run on the far side of the posts (the side away from the row centre line).
        face = d_across * ((a.post_size[0] / 2 + a.wire_diameter / 2) / unit)
        for k, (label, h) in enumerate(zip(("lower", "upper"), a.wire_heights)):
            h += rng.uniform(-a.wire_jitter, a.wire_jitter)
            if h > post_h:
                print(f"  wire {label} at {h} m is above the posts ({post_h:.2f} m): clamped")
                h = post_h - 0.05
            # contact on the far face of each (leaning) post at the wire height
            pts = []
            for post in posts:
                sec = post_section(post, h / unit, 0.0, 1)
                c = sum(sec, Vector()) / len(sec)
                pts.append(Vector((c.x, c.y, h / unit)) + face)
            pts = [pts[0] - d_along * (a.extend / unit)] + pts + [pts[-1] + d_along * (a.extend / unit)]
            galv = rng.random() < a.galvanised
            wmat = wire_material(f"wire_{label}_{r:02d}", rng, galv)
            w = add_wire(f"Wire_{label}_{r:02d}", pts, a.wire_diameter / 2 / unit, a.sag, unit, wmat)
            # tie the wire around every post: 1-2 turns, merged into the wire mesh
            hx, hy = ((w_along / 2, w_across / 2) if along == 0 else (w_across / 2, w_along / 2))
            wraps = []
            for post in posts:
                turns = rng.uniform(*a.wraps)
                hp = add_wraps(post, h / unit - a.wire_diameter / unit, a.wire_diameter / 2 / unit, turns, unit)
                wraps.append(curve_object(f"{w.name}_tie", hp, bevel=a.wire_diameter / 2 / unit, mat=wmat))
            for o in bpy.context.selected_objects:
                o.select_set(False)
            for o in wraps:
                o.select_set(True)
            w.select_set(True)
            bpy.context.view_layer.objects.active = w
            bpy.ops.object.join()
            w = bpy.context.object
            w["wire_id"] = 2 * r + k
            w["height_m"] = h
            for c in w.users_collection:
                c.objects.unlink(w)
            coll.objects.link(w)
            print(f"  row {r}: Wire_{label}_{r:02d} at {h:.2f} m, {'galvanised' if galv else 'dark'}, tied around {len(tops)} posts")
        # yellow ties holding trunk and post together (background in the real labels)
        hx, hy = ((w_along / 2, w_across / 2) if along == 0 else (w_across / 2, w_along / 2))
        n_band = 0
        for (t, tc, tr), post in zip(trunks, posts):
            k = rng.randint(*a.bands)
            zs = sorted(rng.uniform(0.3, max(0.5, post_h - 0.25)) for _ in range(k))
            for i, z in enumerate(zs):
                bm = plain_material(f"tie_{t.name}_{i}", (0.80, 0.66, 0.10), rng.uniform(0.45, 0.7), rng)
                band = add_band(f"Tie_{t.name.replace('AppleTree_', 'T')}_{i}", tc, tr, post, z / unit, unit, bm, rng)
                for c in band.users_collection:
                    c.objects.unlink(band)
                coll.objects.link(band)
                n_band += 1
        # irrigation pipe along the posts, on the side away from the wires
        if rng.random() < a.pipe:
            zp = rng.uniform(0.35, 0.6)
            rp = rng.uniform(0.008, 0.010)
            off = d_across * (-(a.post_size[0] / 2 + rp) / unit)
            ppts = [b + off + Vector((0, 0, zp / unit)) for b in tops]
            ppts = [ppts[0] - d_along * (a.extend / unit)] + ppts + [ppts[-1] + d_along * (a.extend / unit)]
            pm = plain_material(f"pipe_{r:02d}", (0.018, 0.018, 0.02), rng.uniform(0.3, 0.5), rng, spec=0.6)
            pipe = add_wire(f"IrrigationPipe_{r:02d}", ppts, rp / unit, 0.02, unit, pm)
            # no "semantic": background in the 2D masks (as in the real labels); the Isaac
            # export still builds it, with colliders, from trellis_part / pipe_centerline
            pipe["trellis_part"] = "pipe"
            pipe["pipe_centerline"] = pipe["centerline"]
            pipe["pipe_radius"] = pipe["radius"]
            pipe["height_m"] = zp
            for key in ("semantic", "centerline", "radius"):
                if key in pipe:
                    del pipe[key]
            for c in pipe.users_collection:
                c.objects.unlink(pipe)
            coll.objects.link(pipe)
            print(f"  row {r}: irrigation pipe at {zp:.2f} m, {2 * rp * 1000:.0f} mm")
        print(f"  row {r}: {n_band} yellow ties")
    bpy.ops.wm.save_as_mainfile(filepath=str(Path(a.out).resolve()), compress=False)
    print("saved", a.out)


if __name__ == "__main__":
    main(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
