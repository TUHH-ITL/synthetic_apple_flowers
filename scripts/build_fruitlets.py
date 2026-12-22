"""Fruitlet meshes from four AI sheets: side views, top views, skin swatches, sepals.

assets/ai_parts/fruitlet_side   10 side views (calyx up, stalk down), flat light.
                                Top row egg-shaped young fruitlets, bottom row
                                rounder older ones.
assets/ai_parts/fruitlet_top    10 views of the calyx end from straight above.
assets/ai_parts/fruitlet_skin   10 flat swatches of fruitlet skin (pubescence,
                                lenticels; blush on some of the bottom row).
assets/ai_parts/fruitlet_sepal  12 single sepals laid flat, base down.

Geometry. The body is a surface of revolution of one side view's own
silhouette, from the neck under the calyx down to where it narrows into the
stalk, closed at the top by a shallow calyx cup. The stalk follows that photo's
stalk: its centre line (with the photographed bend) and its taper. Five sepals
stand on the neck rim and curl outward, each shaped by one photographed sepal's
outline. Small stages take an
egg-shaped side view (top row), stages above 12 mm a round one (bottom row).

Texture. A side view has only one side, so the body is not textured from it.
- Skin: a swatch wrapped round the body. u runs across the swatch and back
  (ping-pong, two crossings per turn: seamless), v along the body's arc length
  at the same mm-per-pixel, so the hairs and lenticels keep their size.
- Calyx eye: the top view, projected straight down (UV map "TopUV") and blended
  in over the top of the fruit by the vertex attribute "calyx_w", so the dried
  stamens and sepal bases sit where they grow.
- Sepals: their own photo, mapped outline to outline.
- Stalk: the stalk rows of the side view.

Origin at the stalk joint (bottom of the body), body along +Z, stalk along -Z,
as the flowers (receptacle at the origin, pedicel along -Z).

    blender -b --python scripts/build_fruitlets.py -- --out assets/fruitlet/fruitlets.blend \\
        --preview results/fruitlet/mesh_vs_texture.png
"""
import argparse
import json
import math
import random
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
AI = ROOT / "assets" / "ai_parts"

STAGES_MM = (5, 8, 12, 18, 25)
SEGMENTS = 64  # enough to carry up to ~10 swatch crossings round a 25 mm fruit
SEPALS = 5
HAIR_DENSITY = 22.0  # hairs per mm2 of skin on the youngest fruitlets (x4 with children)
SIDE_BAND = 0.75  # share of a side-view row's half-width used for sepals and stalk
SWATCH_MM = 10.0  # skin a swatch stands for: a macro field of a few lenticels across
CALYX_BLEND = (0.20, 0.34)
# Skin swatches without blush (cells 6, 8 and 9 have one). Blush is one patch
# on the sunny side of a fruit; tiled with the swatch it repeated as spots, so
# it is added per fruit in the shader instead (custom props blush, blush_dir).
PLAIN_SKIN_SMALL = (0, 1, 2, 3, 4)
PLAIN_SKIN_LARGE = (0, 1, 2, 3, 4, 5, 7)
BLUSH_COLOUR = (1.55, 0.55, 0.42, 1.0)  # multiplied onto the green: orange-red  # top view fully in below the first radius share, gone at the second


def wrap(a, turns=2):
    """Angle -> position across a band in [-1, 1], a triangle wave."""
    phase = (a / (2 * math.pi) * turns) % 2.0
    return 1.0 - 2.0 * abs(phase - 1.0)


def pingpong(x):
    """[0, inf) -> [0, 1] back and forth, so a swatch never shows its edge."""
    x = x % 2.0
    return x if x <= 1.0 else 2.0 - x


def load_mask(sheet):
    img = bpy.data.images.load(str(AI / sheet / "opacity.png"))
    px = np.empty(img.size[0] * img.size[1] * img.channels, dtype=np.float32)
    img.pixels.foreach_get(px)
    op = px.reshape(img.size[1], img.size[0], img.channels)[::-1, :, 0] > 0.5  # rows top-down
    bpy.data.images.remove(img)
    return op


def cells_of(sheet):
    with open(AI / sheet / "cells.json") as fh:
        return json.load(fh)["cells"]


def sepal_sheet():
    """Cells and outlines of the sepal atlas, and its size in px."""
    with open(AI / "fruitlet_sepal" / "cells.json") as fh:
        d = json.load(fh)
    img = bpy.data.images.load(str(AI / "fruitlet_sepal" / "opacity.png"))
    W, H = img.size
    bpy.data.images.remove(img)
    return dict(cells=d["cells"], outlines=d["outlines"], W=W, H=H)


def side_shape(op, cell):
    """Silhouette of one side view, per row, and its crown / body / stalk rows."""
    H, W = op.shape
    u0, v0, u1, v1 = cell
    x0, y0 = int(u0 * W), int((1 - v1) * H)
    m = op[y0:int((1 - v0) * H), x0:int(u1 * W)]
    rows = np.where(m.any(1))[0]
    top, bot = rows[0], rows[-1]
    w = m.sum(1)
    runs = [np.count_nonzero(np.diff(np.r_[0, m[r].astype(int), 0]) == 1) for r in range(len(m))]
    centre = np.zeros(len(m))
    half = np.zeros(len(m))
    for r in range(top, bot + 1):
        xs = np.where(m[r])[0]
        if len(xs):
            centre[r] = 0.5 * (xs[0] + xs[-1])
            half[r] = 0.5 * (xs[-1] - xs[0] + 1)
    wmax = w.max()
    neck = next(r for r in range(top, bot) if runs[r] == 1 and w[r] > 0.45 * wmax)
    stalk_half = float(np.median(half[bot - 40:bot - 5]))
    # the body ends where it has narrowed to about the stalk's width
    joint = next(r for r in range(bot - 5, neck, -1) if half[r] > 1.8 * stalk_half)
    k = 5
    body = slice(neck, joint + 1)
    pad = np.pad(half[body], k, mode="edge")
    half[body] = np.convolve(pad, np.ones(2 * k + 1) / (2 * k + 1), mode="valid")
    return dict(x0=x0, y0=y0, W=W, H=H, top=top, neck=neck, joint=joint, bot=bot, wmax=wmax,
                half=half, centre=centre, stalk_half=stalk_half,
                crown_centre=float(np.mean(centre[top:neck + 1])))


def top_shape(op, cell):
    """Centre and radius (px, atlas frame) of the fruit seen from above."""
    H, W = op.shape
    u0, v0, u1, v1 = cell
    x0, y0 = int(u0 * W), int((1 - v1) * H)
    m = op[y0:int((1 - v0) * H), x0:int(u1 * W)]
    ys, xs = np.nonzero(m)
    cx, cy, R = x0 + xs.mean(), y0 + ys.mean(), math.sqrt(m.sum() / math.pi)
    return dict(cx=cx, cy=cy, r=R, W=W, H=H)


def atlas_uv(s, px, py):
    return ((s["x0"] + px) / s["W"], 1.0 - (s["y0"] + py) / s["H"])


def mesh_from(name, verts, faces, uv_layers, attrs=None):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata([tuple(v) for v in verts], [], faces)
    lv = np.empty(len(mesh.loops), dtype=np.int64)
    mesh.loops.foreach_get("vertex_index", lv)
    for layer_name, uvs in uv_layers.items():
        layer = mesh.uv_layers.new(name=layer_name)
        layer.data.foreach_set("uv", np.asarray(uvs, dtype=np.float32)[lv].ravel())
    for attr_name, values in (attrs or {}).items():
        att = mesh.attributes.new(attr_name, "FLOAT", "POINT")
        att.data.foreach_set("value", np.asarray(values, dtype=np.float32))
    mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
    return bpy.data.objects.new(name, mesh)


def build_body(name, s, skin_cell, top, diameter, rng):
    """Revolved body + calyx cup + bottom cap. UVMap = skin, TopUV = top view."""
    scale = diameter / s["wmax"]  # mm per px of the side view
    rows = np.arange(s["neck"], s["joint"] + 1, 2)
    z = (s["joint"] - rows) * scale
    r = s["half"][rows] * scale
    r_max = r.max()
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(z), np.diff(r)))])
    arc = arc[-1] - arc  # from the bottom up
    # skin swatch: about SWATCH_MM of skin, an even number of crossings per
    # turn so the ping-pong closes without a seam
    u0, v0, u1, v1 = skin_cell
    inset = 0.03
    su0, su1 = u0 + inset * (u1 - u0), u1 - inset * (u1 - u0)
    sv0, sv1 = v0 + inset * (v1 - v0), v1 - inset * (v1 - v0)
    turns = max(2, 2 * round(2 * math.pi * r_max / SWATCH_MM / 2))
    swatch_w_mm = 2 * math.pi * r_max / turns
    swatch_h_mm = swatch_w_mm * (v1 - v0) * 1024 / ((u1 - u0) * 2560)  # atlas is 2560 x 1024
    v_shift = rng.uniform(0, 1)
    u_turn = rng.uniform(0, 2 * math.pi)
    turn = rng.uniform(0, 2 * math.pi)
    z_eq = z[np.argmax(r)]

    def top_uv(x, y):
        c, s_ = math.cos(turn), math.sin(turn)
        xr, yr = (c * x - s_ * y) / r_max, (s_ * x + c * y) / r_max
        return ((top["cx"] + xr * top["r"]) / top["W"], 1.0 - (top["cy"] - yr * top["r"]) / top["H"])

    def calyx_w(x, y, zz):
        if zz < z_eq:
            return 0.0
        rho = math.hypot(x, y) / r_max
        return float(np.clip((CALYX_BLEND[1] - rho) / (CALYX_BLEND[1] - CALYX_BLEND[0]), 0, 1))

    verts, skin, topv, w = [], [], [], []
    ang = 2 * math.pi * np.arange(SEGMENTS + 1) / SEGMENTS

    def add(x, y, zz, su, sv):
        verts.append((x, y, zz))
        skin.append((su, sv))
        topv.append(top_uv(x, y))
        w.append(calyx_w(x, y, zz))

    for zi, ri, ai in zip(z, r, arc):
        sv = sv0 + (sv1 - sv0) * pingpong(ai / swatch_h_mm + v_shift)
        for a in ang:
            add(ri * math.cos(a), ri * math.sin(a), zi, su0 + (su1 - su0) * (0.5 + 0.5 * wrap(a + u_turn, turns)), sv)
    n_rings = len(rows)
    ring = SEGMENTS + 1
    neck_r, neck_z = r[0], z[0]
    cup = [(0.75, -0.06), (0.45, -0.14), (0.18, -0.18)]
    for f, dz in cup:
        for a in ang:
            add(neck_r * f * math.cos(a), neck_r * f * math.sin(a), neck_z + dz * neck_r,
                su0 + (su1 - su0) * (0.5 + 0.5 * wrap(a + u_turn, turns)), sv0)
    add(0.0, 0.0, neck_z - 0.2 * neck_r, su0, sv0)
    cup_centre = len(verts) - 1
    add(0.0, 0.0, z[-1] - 0.1 * r[-1], su0, sv0)  # bottom cap centre, hidden by the stalk
    bottom_centre = len(verts) - 1
    faces = []
    for k in range(n_rings - 1):
        for j in range(SEGMENTS):
            a = k * ring + j
            faces.append((a, a + ring, a + ring + 1, a + 1))
    chain = [0, n_rings, n_rings + 1, n_rings + 2]
    for i in range(3):
        for j in range(SEGMENTS):
            a, b = chain[i] * ring + j, chain[i + 1] * ring + j
            faces.append((a, a + 1, b + 1, b))
    last = (n_rings + 2) * ring
    for j in range(SEGMENTS):
        faces.append((last + j, last + j + 1, cup_centre))
    low = (n_rings - 1) * ring
    for j in range(SEGMENTS):
        faces.append((low + j + 1, low + j, bottom_centre))
    obj = mesh_from(name, verts, faces, {"UVMap": skin, "TopUV": topv}, {"calyx_w": w})
    return obj, neck_z, neck_r, r[-1], r_max


def build_sepals(name, sheet, s, neck_z, neck_r, diameter, rng):
    """Five calyx lobes, each one photographed sepal of the sepal sheet: its
    outline (width per height, and the bend of its tip) gives the mesh, and
    the mesh's UVs run over that same photo, outline to outline. The lobes rise
    from the calyx tube at the neck, spread, roll over towards the tip and
    twist a little; a keeled midrib and some thickness keep them from looking
    like paper."""
    scale = diameter / s["wmax"]
    crown_px = s["neck"] - s["top"]
    length = max(crown_px * scale * 1.1, 0.22 * diameter) * rng.uniform(0.9, 1.1)
    cells, outlines, W, H = sheet["cells"], sheet["outlines"], sheet["W"], sheet["H"]
    verts, faces, uvs = [], [], []
    steps, across = 24, 5
    phase = rng.uniform(0, 2 * math.pi)
    for k in range(SEPALS):
        cell = rng.randrange(len(cells))
        u0, v0, u1, v1 = cells[cell]
        spans = outlines[cell]
        a = phase + 2 * math.pi * k / SEPALS + rng.uniform(-0.12, 0.12)
        out = Vector((math.cos(a), math.sin(a), 0))
        side = Vector((-math.sin(a), math.cos(a), 0))
        L = length * rng.uniform(0.85, 1.1)
        mm_per_u = L / ((v1 - v0) * H) * W  # mm per unit of u, at the photo's own aspect
        axis_u = 0.5 * (spans[0][0] + spans[0][1])  # the base's centre: the midrib's root
        # the five bases may not overlap round the neck
        widest = max(r - l for l, r in spans) * mm_per_u
        squeeze = min(1.0, 0.9 * 2 * math.pi * neck_r / SEPALS / widest)
        spread = math.radians(rng.uniform(5, 20))  # close together where they leave the tube
        curl = math.radians(rng.uniform(110, 170))  # opening out and rolling over towards the tip
        twist = math.radians(rng.uniform(-35, 35))
        p = out * neck_r * 0.92 + Vector((0, 0, neck_z - 0.15 * neck_r))
        d = (Vector((0, 0, 1)) * math.cos(spread) + out * math.sin(spread)).normalized()
        base = len(verts)
        for i in range(steps + 1):
            f = i / steps
            l, r = spans[min(len(spans) - 1, int(f * (len(spans) - 1) + 0.5))]
            inset = 0.04 * (r - l)  # stay inside the cut-out: no grey fringe
            l, r = l + inset, r - inset
            sd = Matrix.Rotation(twist * f, 3, d) @ side
            nrm = d.cross(sd).normalized()
            half = max(0.5 * (r - l) * mm_per_u * squeeze, 0.02)
            for j in range(across):
                g = j / (across - 1) * 2 - 1
                u = l + (g + 1) / 2 * (r - l)
                off = (u - axis_u) * mm_per_u * squeeze  # follows the photo's bend
                keel = (1 - abs(g)) * half * 0.45  # midrib ridge on the outer face
                verts.append(tuple(p + sd * off + nrm * keel))
                uvs.append((u, v0 + f * (v1 - v0)))
            p = p + d * (L / steps)
            d = (Matrix.Rotation(curl / steps * (0.05 + 2.2 * f ** 1.6), 3, side) @ d).normalized()
        for i in range(steps):
            for j in range(across - 1):
                a0 = base + i * across + j
                faces.append((a0, a0 + 1, a0 + across + 1, a0 + across))
    obj = mesh_from(name, verts, faces, {"UVMap": uvs})
    mod = obj.modifiers.new("thick", "SOLIDIFY")
    mod.thickness = max(0.12, 0.022 * diameter)  # fleshy, not a sheet
    mod.offset = 0
    # the rim's UVs would smear the photo's ragged margin into stripes: it
    # takes the second material, the sepal's plain colour
    mod.material_offset_rim = 1
    return obj


def sepal_rim_material(name):
    """Plain grey-green with a woolly sheen, for the cut edge of the sepals."""
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = next(n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    bsdf.inputs["Base Color"].default_value = (0.24, 0.22, 0.15, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.7
    bsdf.inputs["Sheen Weight"].default_value = 0.6
    bsdf.inputs["Sheen Tint"].default_value = (0.95, 0.95, 0.9, 1.0)
    return mat


def build_stalk(name, s, joint_r, diameter, rng):
    """Tube along the photographed stalk's centre line, its bend and taper kept."""
    length = rng.uniform(14.0, 22.0)  # pedicels stay 15-25 mm whatever the fruit size
    rows = np.arange(s["joint"], s["bot"] - 2, 3)
    px_len = rows[-1] - rows[0]
    along = length / px_len  # mm per px down the stalk
    # thickness: the photo's, relative to the fruit, kept within pedicel sizes
    r_top = float(np.clip(s["stalk_half"] / s["wmax"] * diameter * 1.1, 0.45, 1.1))
    turn = rng.uniform(0, 2 * math.pi)
    c, sn = math.cos(turn), math.sin(turn)
    seg = 10
    verts, uvs, faces = [], [], []
    base_centre = s["centre"][rows[0]]
    for row in rows:
        f = (row - rows[0]) / px_len
        lateral = (s["centre"][row] - base_centre) * along
        zc = -(row - rows[0]) * along
        cx, cy = lateral * c, lateral * sn
        r = r_top * (s["half"][row] / s["stalk_half"]) ** 0.5
        if f < 1 / 6:  # from the body's last radius down to the stalk's over the first part
            r = joint_r + (r - joint_r) * f * 6
        r = float(np.clip(r, 0.35, 1.4 if f >= 1 / 6 else joint_r))
        for j in range(seg + 1):
            a = 2 * math.pi * j / seg
            verts.append((cx + r * math.cos(a), cy + r * math.sin(a), zc))
            uvs.append(atlas_uv(s, s["centre"][row] + wrap(a) * s["half"][row] * SIDE_BAND, row))
    for i in range(len(rows) - 1):
        for j in range(seg):
            a = i * (seg + 1) + j
            faces.append((a, a + seg + 1, a + seg + 2, a + 1))
    return mesh_from(name, verts, faces, {"UVMap": uvs})


def hair_material(name):
    """Fine silvery-white hairs: almost no melanin, slightly translucent."""
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    nodes.clear()
    out = nodes.new("ShaderNodeOutputMaterial")
    hair = nodes.new("ShaderNodeBsdfHairPrincipled")
    hair.parametrization = "MELANIN"
    hair.inputs["Melanin"].default_value = 0.05
    hair.inputs["Melanin Redness"].default_value = 0.2
    hair.inputs["Roughness"].default_value = 0.35
    hair.inputs["Radial Roughness"].default_value = 0.6
    mat.node_tree.links.new(hair.outputs["BSDF"], out.inputs["Surface"])
    return mat


def add_hairs(obj, area_mm2, density, length, material, seed):
    """Pubescence as Cycles hair: short, fine, lying close to the skin."""
    mod = obj.modifiers.new("hairs", "PARTICLE_SYSTEM")
    psys = mod.particle_system
    ps = psys.settings
    ps.type = "HAIR"
    ps.count = max(50, int(area_mm2 * density))
    ps.hair_length = length
    ps.use_advanced_hair = True
    ps.normal_factor = 0.35  # leaning over, not standing up
    ps.factor_random = 0.6
    ps.tangent_factor = 0.4
    ps.tangent_phase = 1.0
    ps.child_type = "SIMPLE"
    ps.rendered_child_count = 3
    ps.child_percent = 1  # viewport
    ps.child_radius = length * 0.8
    ps.roughness_1 = 0.4
    ps.roughness_1_size = 0.5
    ps.roughness_endpoint = 0.15
    ps.root_radius = 0.006  # mm: hairs of about 12 um
    ps.tip_radius = 0.0
    ps.radius_scale = 1.0
    ps.hair_step = 4
    ps.display_step = 2
    ps.render_step = 3
    psys.seed = seed
    obj.data.materials.append(material)
    ps.material = len(obj.data.materials)


def skin_material(name, skin_sheet, top_sheet, rng):
    """Skin swatch on UVMap, top view on TopUV, mixed by the calyx_w attribute."""
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nodes, links = nt.nodes, nt.links
    nodes.clear()
    out = nodes.new("ShaderNodeOutputMaterial")
    bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    def img(sheet, fname, uv_name, colour):
        uv = nodes.new("ShaderNodeUVMap")
        uv.uv_map = uv_name
        t = nodes.new("ShaderNodeTexImage")
        t.image = bpy.data.images.load(str(AI / sheet / fname), check_existing=True)
        t.image.colorspace_settings.name = "sRGB" if colour else "Non-Color"
        t.extension = "EXTEND"
        links.new(uv.outputs["UV"], t.inputs["Vector"])
        return t.outputs["Color"]

    w = nodes.new("ShaderNodeAttribute")
    w.attribute_name = "calyx_w"

    def mix(a, b):
        m = nodes.new("ShaderNodeMix")
        m.data_type = "RGBA"
        links.new(w.outputs["Fac"], m.inputs["Factor"])
        links.new(a, m.inputs["A"])
        links.new(b, m.inputs["B"])
        return m.outputs["Result"]

    base = mix(img(skin_sheet, "base_color.png", "UVMap", True), img(top_sheet, "base_color.png", "TopUV", True))
    # blush patch: one side of the fruit (object-space normal towards blush_dir),
    # broken up by noise, scaled by the per-object blush amount
    tc = nodes.new("ShaderNodeTexCoord")
    bdir = nodes.new("ShaderNodeAttribute")
    bdir.attribute_type = "OBJECT"
    bdir.attribute_name = "blush_dir"
    bamt = nodes.new("ShaderNodeAttribute")
    bamt.attribute_type = "OBJECT"
    bamt.attribute_name = "blush"
    dot = nodes.new("ShaderNodeVectorMath")
    dot.operation = "DOT_PRODUCT"
    links.new(tc.outputs["Normal"], dot.inputs[0])
    links.new(bdir.outputs["Vector"], dot.inputs[1])
    side = nodes.new("ShaderNodeMapRange")
    side.inputs["From Min"].default_value = -0.1
    side.inputs["From Max"].default_value = 0.8
    links.new(dot.outputs["Value"], side.inputs["Value"])
    noise = nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 0.25  # object space is mm: patches of a few mm
    noise.inputs["Detail"].default_value = 4.0
    links.new(tc.outputs["Object"], noise.inputs["Vector"])
    streak = nodes.new("ShaderNodeMapRange")
    streak.inputs["From Min"].default_value = 0.35
    streak.inputs["From Max"].default_value = 0.65
    streak.inputs["To Min"].default_value = 0.45
    links.new(noise.outputs["Fac"], streak.inputs["Value"])
    f1 = nodes.new("ShaderNodeMath")
    f1.operation = "MULTIPLY"
    links.new(side.outputs["Result"], f1.inputs[0])
    links.new(streak.outputs["Result"], f1.inputs[1])
    f2 = nodes.new("ShaderNodeMath")
    f2.operation = "MULTIPLY"
    f2.use_clamp = True
    links.new(f1.outputs["Value"], f2.inputs[0])
    links.new(bamt.outputs["Fac"], f2.inputs[1])
    # the calyx eye keeps the top view's own colours
    f3 = nodes.new("ShaderNodeMath")
    f3.operation = "SUBTRACT"
    f3.use_clamp = True
    links.new(f2.outputs["Value"], f3.inputs[0])
    links.new(w.outputs["Fac"], f3.inputs[1])
    blush = nodes.new("ShaderNodeMix")
    blush.data_type = "RGBA"
    blush.blend_type = "MULTIPLY"
    blush.clamp_result = True
    blush.inputs["B"].default_value = BLUSH_COLOUR
    links.new(f3.outputs["Value"], blush.inputs["Factor"])
    links.new(base, blush.inputs["A"])
    jitter = nodes.new("ShaderNodeHueSaturation")
    jitter.inputs["Hue"].default_value = 0.5 + rng.uniform(-0.015, 0.015)
    links.new(blush.outputs["Result"], jitter.inputs["Color"])
    links.new(jitter.outputs["Color"], bsdf.inputs["Base Color"])
    rough = mix(img(skin_sheet, "roughness.png", "UVMap", False), img(top_sheet, "roughness.png", "TopUV", False))
    links.new(rough, bsdf.inputs["Roughness"])
    nrm = mix(img(skin_sheet, "normal.png", "UVMap", False), img(top_sheet, "normal.png", "TopUV", False))
    nmap = nodes.new("ShaderNodeNormalMap")
    # the swatch normals come from colour mottling as much as from relief: keep them faint
    nmap.inputs["Strength"].default_value = 0.12
    links.new(nrm, nmap.inputs["Color"])
    links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])
    # pubescence: a light rim at grazing angles, like the hairs in the sheets
    bsdf.inputs["Sheen Weight"].default_value = 0.6
    bsdf.inputs["Sheen Roughness"].default_value = 0.35
    bsdf.inputs["Sheen Tint"].default_value = (0.95, 0.95, 0.9, 1.0)
    bsdf.inputs["Subsurface Weight"].default_value = 0.1
    return mat


def build_fruitlet(name, diameter, rng, data, materials):
    side_idx = rng.randrange(5) + (5 if diameter > 12 else 0)  # egg-shaped row / round row
    s = data["side"][side_idx]
    # young, hairy, green swatches (top row) for the small stages; the older
    # ones, some with blush (bottom row), for the large
    skin_idx = rng.choice(PLAIN_SKIN_LARGE if diameter > 12 else PLAIN_SKIN_SMALL)
    top_idx = rng.randrange(10)
    grown = float(np.clip((diameter - 5) / 20, 0, 1))
    root = bpy.data.objects.new(name, None)
    root.empty_display_size = diameter * 0.3
    body, neck_z, neck_r, joint_r, _ = build_body(
        f"{name}_body", s, data["skin_cells"][skin_idx], data["top"][top_idx], diameter, rng)
    sep = build_sepals(f"{name}_sepals", data["sepal_sheet"], s, neck_z, neck_r, diameter, rng)
    stalk = build_stalk(f"{name}_pedicel", s, joint_r, diameter, rng)
    body.data.materials.append(materials["skin"])
    # blush: none on about half the fruit, more likely and stronger on bigger ones
    body["blush"] = rng.uniform(0.3, 0.9) * (0.4 + 0.6 * grown) if rng.random() < 0.3 + 0.4 * grown else 0.0
    d = Vector((rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(0.0, 0.8))).normalized()
    body["blush_dir"] = tuple(d)
    sep.data.materials.append(materials["sepal"])
    sep.data.materials.append(materials["sepal_rim"])
    stalk.data.materials.append(materials["side"])
    for o in (root, body, sep, stalk):
        bpy.context.scene.collection.objects.link(o)
    # pubescence: dense and long on young fruitlets, thinning as they swell
    area = sum(poly.area for poly in body.data.polygons)
    add_hairs(body, area, density=HAIR_DENSITY * (1 - 0.6 * grown), length=0.45 * (1 - 0.3 * grown) + 0.004 * diameter,
              material=materials["hair"], seed=rng.randrange(1 << 30))
    add_hairs(sep, sum(poly.area for poly in sep.data.polygons), density=HAIR_DENSITY * 0.8, length=0.3,
              material=materials["hair"], seed=rng.randrange(1 << 30))
    add_hairs(stalk, sum(poly.area for poly in stalk.data.polygons), density=HAIR_DENSITY * 0.5, length=0.3,
              material=materials["hair"], seed=rng.randrange(1 << 30))
    for o in (body, sep, stalk):
        o.parent = root
    root["diameter_mm"] = diameter
    root["cells"] = f"side {side_idx}, skin {skin_idx}, top {top_idx}"
    return root


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--preview", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args(argv)

    from src.material_setup import create_ai_part_material

    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.unit_settings.system = "METRIC"
    sc.unit_settings.scale_length = 0.001
    rng = random.Random(a.seed)
    side_op, top_op = load_mask("fruitlet_side"), load_mask("fruitlet_top")
    data = {
        "side": [side_shape(side_op, c) for c in cells_of("fruitlet_side")],
        "top": [top_shape(top_op, c) for c in cells_of("fruitlet_top")],
        "skin_cells": cells_of("fruitlet_skin"),
        "sepal_sheet": sepal_sheet(),
    }
    materials = {
        "skin": skin_material("Fruitlet_skin_ai_Material", "fruitlet_skin", "fruitlet_top", rng),
        "side": create_ai_part_material("fruitlet_side", "Fruitlet_stalk_ai_Material", rng, 0.12),
        "sepal": create_ai_part_material("fruitlet_sepal", "Fruitlet_sepal_ai_Material", rng, 0.12),
        "sepal_rim": sepal_rim_material("Fruitlet_sepal_rim_Material"),
        "hair": hair_material("Fruitlet_hair_Material"),
    }
    roots = []
    for k, d in enumerate(STAGES_MM):
        for v in range(2):
            root = build_fruitlet(f"Fruitlet_d{d:02d}_{v}", float(d), rng, data, materials)
            root.location = (k * 40.0, v * 40.0, 0)
            roots.append(root)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(a.out.resolve()))
    print(f"{len(roots)} fruitlets -> {a.out}")
    for r in roots:
        print(" ", r.name, r["cells"])
    if a.preview:
        render_preview(roots, a.preview)


def render_preview(roots, out):
    """The first fruitlet of each stage, from the side and from above-front."""
    sc = bpy.context.scene
    front = [r for r in roots if r.name.endswith("_0")]
    for r in roots:
        if r not in front:
            for c in r.children:
                c.hide_render = True
    for i, r in enumerate(front):
        r.location = (i * 42.0, 0, 0)
    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    sc.collection.objects.link(cam)
    sc.camera = cam
    cam.data.type = "ORTHO"
    cam.data.ortho_scale = 5 * 42.0
    cam.data.clip_end = 2000
    w = bpy.data.worlds.new("w")
    sc.world = w
    w.use_nodes = True
    w.node_tree.nodes["Background"].inputs[0].default_value = (0.42, 0.42, 0.43, 1)
    sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
    sc.collection.objects.link(sun)
    sun.data.energy = 3.0
    sun.rotation_euler = (math.radians(50), 0, math.radians(-30))
    sc.render.engine = "CYCLES"
    sc.cycles.device = "CPU"
    sc.cycles.samples = 64
    sc.cycles.use_denoising = True
    sc.view_settings.view_transform = "AgX"
    sc.render.resolution_x, sc.render.resolution_y = 2000, 600
    centre = Vector((2 * 42.0, 0, 8))
    for tag, loc in (("side", Vector((2 * 42.0, -300, 8))), ("oblique", Vector((2 * 42.0, -190, 170)))):
        cam.location = loc
        cam.rotation_euler = (centre - loc).to_track_quat("-Z", "Y").to_euler()
        sc.render.filepath = str(out.with_name(out.stem + f"_{tag}" + out.suffix).resolve())
        bpy.ops.render.render(write_still=True)
    # close-ups of the 8 mm and the 18 mm fruitlet, side-on and a little from above
    sc.render.resolution_x, sc.render.resolution_y = 1200, 1200
    sc.cycles.samples = 128
    for idx, size in ((1, 26.0), (3, 46.0)):
        target = Vector((idx * 42.0, 0, 0.45 * STAGES_MM[idx]))
        cam.data.ortho_scale = size
        cam.location = target + Vector((0, -150, 60))
        cam.rotation_euler = (target - cam.location).to_track_quat("-Z", "Y").to_euler()
        sc.render.filepath = str(out.with_name(out.stem + f"_close{STAGES_MM[idx]:02d}" + out.suffix).resolve())
        bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    main(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
