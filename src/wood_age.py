"""Young (one-year) wood: reddish-brown, smoother bark on the thinnest shoots.

Apple bark changes with age: last season's shoots are smooth and reddish- to
purplish-brown with pale lenticels, two- to three-year wood turns grey-brown, and
older limbs get the grey, fissured bark the bark textures show. The tree meshes
carry one bark material, so without this every twig looks like the trunk.

mark_young_wood() stores a per-vertex float attribute "wood_young" (1 on the
thinnest shoots, 0 from about 3.5 mm radius on). It needs no skeleton: the local
radius is half the wall-to-wall distance found by a ray cast from each vertex
inwards, so it works on any existing tree mesh (scan trees and Sapling alike).
Short separate pieces (the fruiting spurs of scripts/add_spurs.py, < 25 mm long)
stay old wood: spurs are grey-brown and ringed, not young shoots.

tint_young_wood() inserts a hue/saturation shift towards that reddish brown into a
bark material, weighted by the attribute, keeping the texture's luminance so the
bark detail stays. Materials whose meshes lack the attribute read it as 0 and are
unchanged.
"""
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

ATTR = "wood_young"
YOUNG_COLOUR = (0.20, 0.05, 0.03, 1.0)  # linear; about sRGB (124, 63, 48), reddish brown


def _components(n_verts, edges):
    parent = np.arange(n_verts)

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a, b in edges:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
    return np.array([find(i) for i in range(n_verts)])


def mark_young_wood(obj, r_young=(1.6, 3.5), min_piece_mm=25.0, smooth=6):
    """Store ATTR on obj's mesh; returns the share of vertices with ATTR > 0.5."""
    me = obj.data
    mw = obj.matrix_world
    unit = bpy.context.scene.unit_settings.scale_length or 1.0
    mm = 0.001 / unit  # one millimetre in scene units
    co = [mw @ v.co for v in me.vertices]
    nrm_m = mw.to_3x3().inverted().transposed()
    bvh = BVHTree.FromPolygons(co, [p.vertices[:] for p in me.polygons])
    comp = _components(len(co), [e.vertices[:] for e in me.edges])
    # piece length: bounding-box diagonal of each connected component
    pts = np.array([tuple(c) for c in co])
    young = np.zeros(len(co))
    short = set()
    for c in np.unique(comp):
        idx = np.nonzero(comp == c)[0]
        if np.linalg.norm(pts[idx].max(0) - pts[idx].min(0)) < min_piece_mm * mm:
            short.add(c)
    lo, hi = r_young[0] * mm, r_young[1] * mm
    eps = 0.05 * mm
    for i, v in enumerate(me.vertices):
        if comp[i] in short:
            continue
        n = (nrm_m @ v.normal).normalized()
        hit = bvh.ray_cast(co[i] - n * eps, -n, 40 * mm)
        if hit[0] is None:
            continue
        r = (hit[3] + eps) / 2
        t = min(max((hi - r) / (hi - lo), 0.0), 1.0)
        young[i] = t * t * (3 - 2 * t)
    # a ray now and then misreads (at junctions, or hitting a neighbouring branch):
    # median over each vertex's neighbours, then a few rounds of averaging
    e = np.array([ed.vertices[:] for ed in me.edges], dtype=np.int64).reshape(-1, 2)
    nbrs = [[i] for i in range(len(co))]
    for a, b in e:
        nbrs[a].append(b)
        nbrs[b].append(a)
    young = np.array([np.median(young[n]) for n in nbrs])
    deg = np.bincount(e.ravel(), minlength=len(co)) + 1.0
    for _ in range(smooth):
        acc = young.copy()
        np.add.at(acc, e[:, 0], young[e[:, 1]])
        np.add.at(acc, e[:, 1], young[e[:, 0]])
        young = acc / deg
    for c in short:
        young[comp == c] = 0.0
    if ATTR in me.attributes:
        me.attributes.remove(me.attributes[ATTR])
    me.attributes.new(ATTR, "FLOAT", "POINT").data.foreach_set("value", young.astype(np.float32))
    return float((young > 0.5).mean())


def tint_young_wood(mat, strength=0.85):
    """Shift mat's base colour towards YOUNG_COLOUR where the mesh's ATTR is high."""
    if mat is None or not mat.use_nodes or mat.get("young_wood_tint"):
        return False
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    bsdf = next((n for n in nodes if n.type == "BSDF_PRINCIPLED"), None)
    if bsdf is None:
        return False
    sock = bsdf.inputs["Base Color"]
    attr = nodes.new("ShaderNodeAttribute")
    attr.attribute_type = "GEOMETRY"
    attr.attribute_name = ATTR
    k = nodes.new("ShaderNodeMath")
    k.operation = "MULTIPLY"
    k.inputs[1].default_value = strength
    links.new(attr.outputs["Fac"], k.inputs[0])
    mix = nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    mix.blend_type = "COLOR"  # hue and saturation of B, luminance of A: the bark detail stays
    mix.inputs["B"].default_value = YOUNG_COLOUR
    links.new(k.outputs["Value"], mix.inputs["Factor"])
    if sock.is_linked:
        src = sock.links[0].from_socket
        links.new(src, mix.inputs["A"])
    else:
        mix.inputs["A"].default_value = sock.default_value
    # young bark is also a little darker than the grey texture's luminance
    dark = nodes.new("ShaderNodeMix")
    dark.data_type = "RGBA"
    dark.blend_type = "MULTIPLY"
    dark.inputs["B"].default_value = (0.8, 0.8, 0.8, 1.0)
    links.new(k.outputs["Value"], dark.inputs["Factor"])
    links.new(mix.outputs["Result"], dark.inputs["A"])
    links.new(dark.outputs["Result"], sock)
    mat["young_wood_tint"] = 1
    return True
