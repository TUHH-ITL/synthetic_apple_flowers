"""Export a generated orchard .blend to USD for the Isaac Sim thinning simulation.

Built to the oskar Isaac/ROS session's requirements (Isaac Sim 6.0.1, RTX
real-time, ZED X on a UR20 wrist):

- orchard.usda (metersPerUnit 1, Z up, ground at z = 0) references one
  AppleTree_NN.usdc per tree, so a subset can be loaded. Rows run along +Y;
  row 0's centreline is x = 0 and its first trunk sits at y = 0. Further rows
  lie at x = -row_spacing, -2 row_spacing, ...
- Per tree: tree_trunk, tree_branches_thick (diameter >= 1 cm) and tree_twigs
  meshes (scaffolds of this generator are ~8 mm thick, so the collider
  threshold is 6 mm diameter, not 1 cm), a leaves mesh, a Looks scope, and one direct child Xform per flower,
  Flower_C<corymb>_<K|S>_<n>, whose origin is the flower centre (receptacle).
  Each flower holds three merged meshes: petals, green (sepals, receptacle,
  pedicel) and stamens.
- Static colliders (UsdPhysics CollisionAPI, approximation meshSimplification,
  no rigid body) on tree_trunk and tree_branches_thick only, and on the ground.
- UsdPreviewSurface materials with the textures copied to textures/ and all
  asset paths relative; UsdSemantics class labels (trunk, branch, leaf,
  flower, ground).
- Twigs are decimated by a ratio and every flower part to a triangle target
  per object, so procedural (~2.8k triangles per flower) and artist flowers
  (~70k) both end up near 300k triangles per tree.

Large orchards (artist flowers: ~2.3 GB of .blend per tree) are generated
in chunks and exported into one directory: each chunk run names its trees
from --tree-start on, places them at --row / --col-start, records them in
placements.json and rewrites orchard.usda with every tree recorded so far.

The .blend is in millimetres (generate_orchard.py); everything is written in
metres.

    blender -b ORCHARD.blend --python scripts/export_isaac_orchard.py -- --out DIR
    blender -b CHUNK_k.blend --python scripts/export_isaac_orchard.py -- --out DIR \
        --tree-start 2k --row r --col-start c
"""
import argparse
import json
import math
import shutil
import sys
import zlib
from collections import defaultdict
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import material_setup as ms  # noqa: E402

MM = 0.001  # .blend units are millimetres


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--row-spacing-mm", type=float, default=3500.0,
                    help="nominal row spacing in the .blend (generate_orchard.py ORCHARD_LAYOUT)")
    ap.add_argument("--thick-radius-mm", type=float, default=3.0,
                    help="branches at least this radius get colliders. Sapling scaffolds are ~4 mm, twigs ~1.6 mm")
    ap.add_argument("--ground-margin-x", type=float, default=6.0,
                    help="ground extends this far (m) beyond the outer rows, covering the driving alleys")
    ap.add_argument("--ground-margin-y", type=float, default=5.0,
                    help="ground extends this far (m) past both row ends")
    ap.add_argument("--twig-ratio", type=float, default=0.2)
    ap.add_argument("--branch-ratio", type=float, default=0.6)
    ap.add_argument("--petal-tris", type=int, default=70, help="triangle target per petal")
    ap.add_argument("--stamen-tris", type=int, default=6, help="triangle target per stamen or pistil")
    ap.add_argument("--green-tris", type=int, default=40, help="per sepal, receptacle or pedicel")
    ap.add_argument("--tree-start", type=int, default=None,
                    help="chunk export: name this .blend's trees AppleTree_<start>, <start+1>, ...")
    ap.add_argument("--row", type=int, default=0, help="chunk export: orchard row of this .blend's trees")
    ap.add_argument("--col-start", type=int, default=0, help="chunk export: column of its first tree")
    ap.add_argument("--tree-spacing-mm", type=float, default=1000.0)
    return ap.parse_args(argv)


# ---------------------------------------------------------------- geometry

def to_m(m):
    """A Blender world/local matrix in mm -> the same matrix in metres."""
    m = m.copy()
    for i in range(3):
        m[i][3] *= MM
    return m


def gf(m):
    """Blender Matrix (column vectors) -> Gf.Matrix4d (row vectors)."""
    return Gf.Matrix4d(*[m[j][i] for i in range(4) for j in range(4)])


def decimate(obj, ratio=None, target=None):
    """Add a Decimate modifier, by ratio or to a triangle target. All are added
    before the first evaluation: every new modifier makes the next depsgraph
    evaluation redo the whole scene."""
    if target is not None:
        n = sum(len(p.vertices) - 2 for p in obj.data.polygons)
        ratio = target / n if n else None
    if ratio is not None and ratio < 1.0:
        obj.modifiers.new("export_decimate", "DECIMATE").ratio = ratio


def mesh_arrays(obj):
    """Evaluated mesh of obj (with its modifiers) as numpy arrays in the object's own space."""
    dg = bpy.context.evaluated_depsgraph_get()
    ev = obj.evaluated_get(dg)
    me = ev.to_mesh()
    n_v, n_l, n_p = len(me.vertices), len(me.loops), len(me.polygons)
    co = np.empty(n_v * 3, np.float32)
    me.vertices.foreach_get("co", co)
    idx = np.empty(n_l, np.int32)
    me.loops.foreach_get("vertex_index", idx)
    counts = np.empty(n_p, np.int32)
    me.polygons.foreach_get("loop_total", counts)
    mat_idx = np.empty(n_p, np.int32)
    me.polygons.foreach_get("material_index", mat_idx)
    nrm = np.empty(n_l * 3, np.float32)
    me.corner_normals.foreach_get("vector", nrm)
    uv = None
    layer = me.uv_layers.active
    if layer is not None:
        uv = np.empty(n_l * 2, np.float32)
        layer.data.foreach_get("uv", uv)
        uv = uv.reshape(-1, 2)
    out = dict(co=co.reshape(-1, 3), idx=idx, counts=counts, nrm=nrm.reshape(-1, 3), uv=uv, mat=mat_idx)
    ev.to_mesh_clear()
    return out


def transform(arr, m):
    """Apply a 4x4 Blender matrix to an arrays dict (points and normals)."""
    a = np.array(m, dtype=np.float64)
    co = arr["co"] @ a[:3, :3].T + a[:3, 3]
    n = arr["nrm"] @ np.linalg.inv(a[:3, :3])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    return dict(arr, co=co.astype(np.float32), nrm=n.astype(np.float32))


def merge(parts):
    parts = [p for p in parts if len(p["counts"])]
    if not parts:
        return None
    off = np.cumsum([0] + [len(p["co"]) for p in parts[:-1]])
    has_uv = all(p["uv"] is not None for p in parts)
    return dict(co=np.concatenate([p["co"] for p in parts]),
                idx=np.concatenate([p["idx"] + o for p, o in zip(parts, off)]),
                counts=np.concatenate([p["counts"] for p in parts]),
                nrm=np.concatenate([p["nrm"] for p in parts]),
                uv=np.concatenate([p["uv"] for p in parts]) if has_uv else None)


def tris(arr):
    return int((arr["counts"] - 2).sum()) if arr is not None else 0


def write_mesh(stage, path, arr, material=None, label=None):
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(arr["co"]))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(arr["counts"]))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(arr["idx"]))
    mesh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(arr["nrm"]))
    mesh.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    mesh.CreateDoubleSidedAttr(True)
    lo, hi = arr["co"].min(0), arr["co"].max(0)
    mesh.CreateExtentAttr([Gf.Vec3f(*map(float, lo)), Gf.Vec3f(*map(float, hi))])
    if arr["uv"] is not None:
        st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray,
                                                     UsdGeom.Tokens.faceVarying)
        st.Set(Vt.Vec2fArray.FromNumpy(arr["uv"].astype(np.float32)))
    if material is not None:
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
    if label:
        semantic(mesh.GetPrim(), label)
    return mesh


def semantic(prim, label):
    prim.AddAppliedSchema("SemanticsLabelsAPI:class")
    prim.CreateAttribute("semantics:labels:class", Sdf.ValueTypeNames.TokenArray, custom=False).Set([label])


def collider(prim):
    UsdPhysics.CollisionAPI.Apply(prim)
    UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr(UsdPhysics.Tokens.meshSimplification)


def split_bark(tree, thick_radius_mm):
    """Face sets of the tree's bark: trunk (the loose part holding the lowest
    vertex), branches with an estimated radius >= thick_radius_mm, and twigs.
    Sapling builds every branch as its own tube; its radius is estimated as
    area / (2 pi length), with the length its extent along the principal axis."""
    bm = bmesh.new()
    bm.from_mesh(tree.data)
    bm.faces.ensure_lookup_table()
    seen = np.zeros(len(bm.faces), bool)
    parts = []
    for f in bm.faces:
        if seen[f.index]:
            continue
        seen[f.index] = True
        stack, comp = [f], []
        while stack:
            g = stack.pop()
            comp.append(g.index)
            for e in g.edges:
                for h in e.link_faces:
                    if not seen[h.index]:
                        seen[h.index] = True
                        stack.append(h)
        parts.append(comp)
    co = np.array([v.co[:] for v in bm.verts])
    zmin = co[:, 2].min()
    sets = {"tree_trunk": [], "tree_branches_thick": [], "tree_twigs": []}
    for comp in parts:
        vids = np.unique([v.index for i in comp for v in bm.faces[i].verts])
        p = co[vids]
        area = sum(bm.faces[i].calc_area() for i in comp)
        c = p - p.mean(0)
        axis = np.linalg.svd(c, full_matrices=False)[2][0]
        length = max(float(np.ptp(c @ axis)), 1e-6)
        radius = area / (2 * math.pi * length)
        if p[:, 2].min() <= zmin + 1e-6:
            sets["tree_trunk"] += comp
        elif radius >= thick_radius_mm:
            sets["tree_branches_thick"] += comp
        else:
            sets["tree_twigs"] += comp
    out = {}
    for name, faces in sets.items():
        if not faces:
            continue
        keep = set(faces)
        b2 = bm.copy()
        b2.faces.ensure_lookup_table()
        bmesh.ops.delete(b2, geom=[f for f in b2.faces if f.index not in keep], context="FACES")
        me = bpy.data.meshes.new(f"{tree.name}_{name}")
        b2.to_mesh(me)
        b2.free()
        obj = bpy.data.objects.new(me.name, me)
        bpy.context.scene.collection.objects.link(obj)
        obj.matrix_world = tree.matrix_world
        out[name] = obj
    bm.free()
    return out


# ---------------------------------------------------------------- materials

class Materials:
    """UsdPreviewSurface materials under <tree>/Looks, textures copied to out/textures."""

    def __init__(self, stage, root, out):
        self.stage, self.looks, self.out = stage, f"{root}/Looks", out
        UsdGeom.Scope.Define(stage, self.looks)
        self.cache = {}

    def texture(self, src):
        dst = self.out / "textures" / Path(src).name
        if not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(src, dst)
        return f"./textures/{dst.name}"

    def make(self, name, color=None, diffuse=None, tint=None, opacity=None, roughness=None,
             normal=None, rough_value=0.6):
        if name in self.cache:
            return self.cache[name]
        path = f"{self.looks}/{name}"
        mat = UsdShade.Material.Define(self.stage, path)
        sh = UsdShade.Shader.Define(self.stage, f"{path}/PreviewSurface")
        sh.CreateIdAttr("UsdPreviewSurface")
        mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
        sh.CreateInput("useSpecularWorkflow", Sdf.ValueTypeNames.Int).Set(0)
        sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
        reader = None

        def tex(file, out_name, out_type, colorspace, scale=None):
            nonlocal reader
            if reader is None:
                reader = UsdShade.Shader.Define(self.stage, f"{path}/st")
                reader.CreateIdAttr("UsdPrimvarReader_float2")
                reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
            t = UsdShade.Shader.Define(self.stage, f"{path}/{out_name}_tex")
            t.CreateIdAttr("UsdUVTexture")
            t.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(self.texture(file))
            t.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(), "result")
            t.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
            t.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
            t.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set(colorspace)
            if scale is not None:
                t.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(*scale))
            t.CreateOutput(out_type, Sdf.ValueTypeNames.Float3 if out_type == "rgb" else Sdf.ValueTypeNames.Float)
            return t

        if diffuse:
            t = tex(diffuse, "diffuse", "rgb", "sRGB", (*tint, 1.0) if tint else None)
            sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(t.ConnectableAPI(), "rgb")
        else:
            sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color[:3]))
        if opacity:
            t = tex(opacity, "opacity", "r", "raw")
            sh.CreateInput("opacity", Sdf.ValueTypeNames.Float).ConnectToSource(t.ConnectableAPI(), "r")
            sh.CreateInput("opacityThreshold", Sdf.ValueTypeNames.Float).Set(0.5)
        if roughness:
            t = tex(roughness, "roughness", "r", "raw")
            sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).ConnectToSource(t.ConnectableAPI(), "r")
        else:
            sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(rough_value)
        if normal:
            t = tex(normal, "normal", "rgb", "raw")
            t.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(2, 2, 2, 1))
            t.CreateInput("bias", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(-1, -1, -1, 0))
            sh.CreateInput("normal", Sdf.ValueTypeNames.Normal3f).ConnectToSource(t.ConnectableAPI(), "rgb")
        self.cache[name] = mat
        return mat


def principled_color(mat):
    """Base Color default of a material's Principled BSDF (for untextured flower parts)."""
    if mat and mat.use_nodes:
        for n in mat.node_tree.nodes:
            if n.type == "BSDF_PRINCIPLED":
                return tuple(n.inputs["Base Color"].default_value)[:3]
    return (0.3, 0.5, 0.2)


ASSETS = ROOT / "assets"
BARK = ASSETS / "beech_bark_thspcaes_4k"
LEAF = ASSETS / "apple_tree_qfynd2_4k"
PETAL_DIRS = {"white": ("petal_white", "base_color_white.png"),
              "light": ("petal_pink_light", "base_color_light_pink.png"),
              "medium": ("petal_pink_medium", "base_color_medium_pink.png"),
              "heavy": ("petal_pink_heavy", "base_color_heavy_pink.png")}


def petal_material(mats, blender_name):
    level = blender_name.split("_")[1] if blender_name.startswith("FlowerPetal_") else "medium"
    folder, base = PETAL_DIRS.get(level, PETAL_DIRS["medium"])
    d = ASSETS / folder
    tint = ms.PETAL_TINT.get(level, ms.PETAL_TINT["medium"])
    return mats.make(f"Petal_{level}", diffuse=d / base, tint=tint, opacity=d / "opacity_map.png",
                     roughness=d / "roughness_map.png")


def petal_uv(uv, name):
    """Bake the petal shader's atlas mapping into the UVs: one of the five
    atlas cells per petal, picked from its name (the .blend picks it per object)."""
    cell = zlib.crc32(name.encode()) % ms.PETAL_ATLAS_CELLS
    u0 = ms.PETAL_ATLAS_U0 + cell * ms.PETAL_ATLAS_STRIDE
    return uv * np.array([ms.PETAL_ATLAS_W, ms.PETAL_ATLAS_H], np.float32) + np.array([u0, ms.PETAL_ATLAS_V0], np.float32)


# ---------------------------------------------------------------- export

def flower_prim_names(flowers):
    """Flower_C00_S, Flower_C00_S.001, ... -> Flower_C00_S_0, Flower_C00_S_1, ..."""
    n = defaultdict(int)
    names = {}
    for f in sorted(flowers, key=lambda o: o.name):
        base = f.name.split(".")[0]
        names[f] = f"{base}_{n[base]}"
        n[base] += 1
    return names


def flower_kind(g, args):
    """(group, triangle target) of one flower part mesh, from its material."""
    mname = g.active_material.name.split(".")[0] if g.active_material else ""
    if mname.startswith("FlowerPetal"):
        return "petals", args.petal_tris
    if mname.startswith("Stamen"):
        return "stamens", args.stamen_tris
    if mname.startswith("FlowerPistil"):
        return "pistil", args.stamen_tris
    return "green", args.green_tris


RATIOS = lambda args: {"tree_trunk": None, "tree_branches_thick": args.branch_ratio,  # noqa: E731
                       "tree_twigs": args.twig_ratio}


def prepare(trees, args):
    """Split every tree's bark and add all Decimate modifiers up front."""
    bark = {}
    for t in trees:
        bark[t.name] = split_bark(t, args.thick_radius_mm)
        for part, obj in bark[t.name].items():
            decimate(obj, RATIOS(args)[part])
        for f in t.children:
            if f.name.startswith("Flower_C"):
                for g in f.children_recursive:
                    if g.type == "MESH":
                        decimate(g, target=flower_kind(g, args)[1])
    return bark


def export_tree(tree, bark_parts, out, args):
    name = tree.name
    stage = Usd.Stage.CreateNew(str(out / f"{name}.usdc"))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, f"/{name}")
    stage.SetDefaultPrim(root.GetPrim())
    mats = Materials(stage, f"/{name}", out)
    inv = tree.matrix_world.inverted()
    local = lambda obj: to_m(inv @ obj.matrix_world)  # noqa: E731
    count = {}

    bark = mats.make("Bark", diffuse=BARK / "Beech_Bark_thspcaes_4K_BaseColor.jpg",
                     roughness=BARK / "Beech_Bark_thspcaes_4K_Roughness.jpg",
                     normal=BARK / "Beech_Bark_thspcaes_4K_Normal.jpg")
    for part, obj in bark_parts.items():
        arr = transform(mesh_arrays(obj), Matrix.Scale(MM, 4))
        if arr["uv"] is not None:
            arr["uv"] = arr["uv"] * np.array([4.0, 1.0], np.float32)  # the bark shader's Mapping scale
        mesh = write_mesh(stage, f"/{name}/{part}", arr, bark, "trunk" if part == "tree_trunk" else "branch")
        if part != "tree_twigs":
            collider(mesh.GetPrim())
        count[part] = tris(arr)

    leaf_mat = mats.make("Leaf", diffuse=LEAF / "Apple_Tree_qfynD2_4K_BaseColor.jpg",
                         opacity=LEAF / "Apple_Tree_qfynD2_4K_Opacity.jpg",
                         roughness=LEAF / "Apple_Tree_qfynD2_4K_Roughness.jpg",
                         normal=LEAF / "Apple_Tree_qfynD2_4K_Normal.jpg")
    leaves = [c for c in tree.children if c.name.startswith("leaves") and c.type == "MESH"]
    arr = merge([transform(mesh_arrays(c), local(c) @ Matrix.Scale(MM, 4)) for c in leaves])
    if arr is not None:
        write_mesh(stage, f"/{name}/leaves", arr, leaf_mat, "leaf")
        count["leaves"] = tris(arr)

    part_mats = {}
    flowers = [c for c in tree.children if c.name.startswith("Flower_C")]
    names = flower_prim_names(flowers)
    fl_tris = 0
    for f in flowers:
        groups = defaultdict(list)
        petal_mat = None
        centre = []
        f_local = local(f)
        for g in f.children_recursive:
            if g.type != "MESH" or not g.data.polygons:
                continue
            kind, _ = flower_kind(g, args)
            if kind == "petals":
                petal_mat = petal_mat or petal_material(mats, g.active_material.name.split(".")[0])
            elif kind not in part_mats:
                part_mats[kind] = mats.make({"stamens": "Stamen", "pistil": "Pistil", "green": "FlowerGreen"}[kind],
                                            color=principled_color(g.active_material), rough_value=0.7)
            arr = transform(mesh_arrays(g), local(g) @ Matrix.Scale(MM, 4))  # tree-local metres
            if kind == "petals" and arr["uv"] is not None:
                arr["uv"] = petal_uv(arr["uv"], g.name)
            if "Receptacle" in g.name:
                centre.append(arr["co"].mean(0))
            groups[kind].append(arr)
        if not groups:
            continue
        # The Xform keeps the flower empty's orientation and scale but sits at the
        # flower centre: the receptacle's centroid, else the empty's origin.
        xf = f_local.copy()
        if centre:
            xf.translation = Vector(np.mean(centre, 0).tolist())
        to_flower = xf.inverted()
        fpath = f"/{name}/{names[f]}"
        fx = UsdGeom.Xform.Define(stage, fpath)
        fx.AddTransformOp().Set(gf(xf))
        semantic(fx.GetPrim(), "flower")
        for kind, mat in (("petals", petal_mat), *((k, part_mats.get(k)) for k in ("green", "stamens", "pistil"))):
            arr = merge(groups.get(kind, []))
            if arr is None:
                continue
            arr = transform(arr, to_flower)
            write_mesh(stage, f"{fpath}/{kind}", arr, mat)
            fl_tris += tris(arr)
    count["flowers"] = fl_tris
    count["n_flowers"] = len(flowers)
    stage.GetRootLayer().Save()
    return count


def grass_texture(path, size=1024, seed=0):
    """Tileable grass-like noise (green with brown patches) as a PNG."""
    rng = np.random.default_rng(seed)
    acc = np.zeros((size, size), np.float32)
    x = np.arange(size) / size
    for octave in range(1, 8):
        n = 2 ** octave
        g = rng.random((n + 1, n + 1)).astype(np.float32)
        g[n, :], g[:, n] = g[0, :], g[:, 0]  # wrap, so the texture tiles
        # Bilinear upsampling of the lattice, smoothstepped: smooth value noise.
        t = x * n
        i = t.astype(int)
        f = t - i
        f = f * f * (3 - 2 * f)
        rows = g[i] * (1 - f)[:, None] + g[i + 1] * f[:, None]
        acc += (rows[:, i] * (1 - f)[None, :] + rows[:, i + 1] * f[None, :]) / octave
    acc = (acc - acc.min()) / np.ptp(acc)
    fine = rng.random((size, size)).astype(np.float32)
    grass = np.array([0.18, 0.32, 0.09]); soil = np.array([0.30, 0.24, 0.14])
    w = np.clip((acc - 0.35) * 3, 0, 1)[..., None]
    rgb = (grass * w + soil * (1 - w)) * (0.75 + 0.5 * fine[..., None])
    img = bpy.data.images.new("grass", size, size)
    img.pixels.foreach_set(np.concatenate([np.clip(rgb, 0, 1), np.ones((size, size, 1))], -1).astype(np.float32).ravel())
    img.filepath_raw = str(path)
    img.file_format = "PNG"
    img.save()


def main():
    args = parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    trees = sorted((o for o in bpy.data.objects if o.name.startswith("AppleTree_") and o.parent is None),
                   key=lambda o: o.name)
    if args.tree_start is not None:
        for i, t in enumerate(trees):
            t.name = f"_chunk_{i}"
        for i, t in enumerate(trees):
            t.name = f"AppleTree_{args.tree_start + i:02d}"

    # Orchard frame: the generator lays rows along +X at y = row * spacing.
    # Rotate +90 deg about Z so rows run along +Y and row r lies at x = -r * spacing,
    # then shift so the first tree's trunk is at y = 0. Row 0's nominal
    # centreline is the generator's y = 0, which maps to x = 0. A chunk is
    # then moved to its row and column.
    rot = Matrix.Rotation(math.pi / 2, 4, "Z")
    first = rot @ (trees[0].matrix_world.translation * MM)
    frame = Matrix.Translation((-args.row * args.row_spacing_mm * MM,
                                args.col_start * args.tree_spacing_mm * MM - first.y, 0)) @ rot

    placements_file = out / "placements.json"
    placements = json.loads(placements_file.read_text()) if placements_file.exists() else {}
    bark = prepare(trees, args)
    for t in trees:
        counts = export_tree(t, bark[t.name], out, args)
        m = frame @ to_m(t.matrix_world)
        placements[t.name] = [[m[r][c] for c in range(4)] for r in range(4)]
        total = sum(v for k, v in counts.items() if k != "n_flowers")
        print(f"{t.name}: at x={m.translation.x:.2f} y={m.translation.y:.2f} m, {counts['n_flowers']} flowers, "
              f"{total} triangles {counts}", flush=True)
    placements_file.write_text(json.dumps(placements, indent=1))
    compose(out, placements, args)


def compose(out, placements, args):
    """orchard.usda: every recorded tree, referenced and placed, plus the ground."""
    stage = Usd.Stage.CreateNew(str(out / "orchard.usda"))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    orchard = UsdGeom.Xform.Define(stage, "/Orchard")
    stage.SetDefaultPrim(orchard.GetPrim())
    xs, ys = [], []
    for name in sorted(placements):
        m = Matrix(placements[name])
        prim = UsdGeom.Xform.Define(stage, f"/Orchard/{name}")
        prim.GetPrim().GetReferences().AddReference(f"./{name}.usdc")
        prim.AddTransformOp().Set(gf(m))
        xs.append(m.translation.x)
        ys.append(m.translation.y)

    # Ground: a flat textured quad covering the alleys and headlands, with a static collider.
    if not (out / "textures" / "grass.png").exists():
        grass_texture(out / "textures" / "grass.png")
    x0, x1 = min(xs) - args.ground_margin_x, max(xs) + args.ground_margin_x
    y0, y1 = min(ys) - args.ground_margin_y, max(ys) + args.ground_margin_y
    gmats = Materials(stage, "/Orchard", out)
    gmat = gmats.make("Ground", diffuse=out / "textures" / "grass.png", rough_value=0.9)
    tile = 2.0  # metres per texture repeat
    arr = dict(co=np.array([[x0, y0, 0], [x1, y0, 0], [x1, y1, 0], [x0, y1, 0]], np.float32),
               idx=np.array([0, 1, 2, 3], np.int32), counts=np.array([4], np.int32),
               nrm=np.tile(np.array([0, 0, 1], np.float32), (4, 1)),
               uv=np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float32) / tile)
    ground = write_mesh(stage, "/Orchard/Ground", arr, gmat, "ground")
    UsdPhysics.CollisionAPI.Apply(ground.GetPrim())
    stage.GetRootLayer().Save()
    print(f"wrote {out}/orchard.usda with {len(placements)} trees", flush=True)


if __name__ == "__main__":
    main()
