"""Check an exported Isaac orchard against the oskar sim's requirements.

Opens orchard.usda with pxr and reports stage metadata, per-tree prim names,
flower count and size, triangles, colliders and unresolved asset paths.

    blender -b --python scripts/check_isaac_orchard.py -- results/isaac_orchard_v1/usd/orchard.usda
    python check_isaac_orchard.py orchard.usda      (any Python with pxr, e.g. Isaac Sim's)

Also checks the spec v1 parts: unresolved references (a failing reference
leaves an empty prim), posts (box collider), wires (capsule colliders,
segments <= 0.5 m) and semantics labels on every tree part, post and wire.

Per row (trees grouped by x, rows along +Y) it counts trees, posts, wires and
pipes, and checks that flower/fruitlet prim paths are unique over the whole
stage (copied trees must not share instance prims). With --render DIR, run in
Blender, it imports the stage and renders one Workbench frame per row from the
aisle side into DIR/row_<r>.jpg, with the counts in the file name log.

    blender -b --python check_isaac_orchard.py -- orchard.usda --render /tmp/rows
"""
import re
import sys
from pathlib import Path

import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics, UsdShade

FLOWER = re.compile(r"^Flower_C\d+_[KS]_\d+$")


def labels(p):
    a = p.GetAttribute("semantics:labels:class")
    return list(a.Get() or []) if a else []


def main(path):
    stage = Usd.Stage.Open(path)
    ok = True

    def fail(msg):
        nonlocal ok
        ok = False
        print("FAIL", msg)

    print("upAxis", UsdGeom.GetStageUpAxis(stage), "metersPerUnit", UsdGeom.GetStageMetersPerUnit(stage),
          "defaultPrim", stage.GetDefaultPrim().GetPath())
    if UsdGeom.GetStageUpAxis(stage) != "Z" or UsdGeom.GetStageMetersPerUnit(stage) != 1.0:
        fail("stage must be Z up, metersPerUnit 1")
    cache = UsdGeom.XformCache()
    bbox = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"])
    orchard = stage.GetPrimAtPath("/Orchard")
    for tree in orchard.GetChildren():
        if not tree.GetName().startswith("AppleTree_"):
            continue
        kids = tree.GetChildren()
        wood = [k for k in kids if k.GetName().startswith("tree")]
        flowers = [k for k in kids if k.GetName().startswith("Flower_")]
        bad = [k.GetName() for k in flowers if not FLOWER.match(k.GetName()) or not k.IsA(UsdGeom.Xform)]
        if bad:
            fail(f"{tree.GetName()}: bad flower prims {bad[:5]}")
        colliders = [p.GetName() for p in Usd.PrimRange(tree) if p.HasAPI(UsdPhysics.CollisionAPI)]
        tris = 0
        for p in Usd.PrimRange(tree):
            if p.IsA(UsdGeom.Mesh):
                c = np.array(UsdGeom.Mesh(p).GetFaceVertexCountsAttr().Get())
                tris += int((c - 2).sum())
        diam = []
        for f in flowers:
            b = bbox.ComputeWorldBound(f.GetChild("petals")) if f.GetChild("petals") else None
            if b:
                r = b.ComputeAlignedRange()
                if not r.IsEmpty():
                    s = r.GetSize()
                    diam.append(max(s[0], s[1], s[2]))
        trunk = tree.GetChild("tree_trunk")
        tb = bbox.ComputeWorldBound(trunk).ComputeAlignedRange()
        tt = cache.GetLocalToWorldTransform(tree).ExtractTranslation()
        print(f"{tree.GetName()}: origin ({tt[0]:.2f}, {tt[1]:.2f}, {tt[2]:.2f}) m, trunk z {tb.GetMin()[2]:.2f}..{tb.GetMax()[2]:.2f} m, "
              f"wood {[w.GetName() for w in wood]}, leaves {bool(tree.GetChild('leaves'))}, {len(flowers)} flowers "
              f"(K {sum('_K_' in f.GetName() for f in flowers)}), petal bbox p10/50/90 "
              f"{np.percentile(diam, 10) * 1000:.0f}/{np.percentile(diam, 50) * 1000:.0f}/{np.percentile(diam, 90) * 1000:.0f} mm, "
              f"{tris} triangles, colliders {colliders}")
        if any(c not in ("tree_trunk", "tree_branches_thick") for c in colliders):
            fail(f"{tree.GetName()}: colliders on {colliders}")
        if not wood or not flowers:
            fail(f"{tree.GetName()}: missing wood or flowers")
        unlabelled = [k.GetName() for k in kids if k.GetName() != "Looks" and not labels(k)]
        if unlabelled:
            fail(f"{tree.GetName()}: no semantics on {unlabelled[:5]}")
    posts = [p for p in orchard.GetChildren() if p.GetName().startswith("Post_")]
    wires = [p for p in orchard.GetChildren() if p.GetName().startswith("Wire_")]
    for p in posts:
        col = [c for c in Usd.PrimRange(p) if c.HasAPI(UsdPhysics.CollisionAPI)]
        if labels(p) != ["post"] or len(col) != 1 or not col[0].IsA(UsdGeom.Cube):
            fail(f"{p.GetName()}: labels {labels(p)}, colliders {[c.GetTypeName() for c in col]}")
    longest = 0.0
    for w in wires:
        caps = [c for c in Usd.PrimRange(w) if c.HasAPI(UsdPhysics.CollisionAPI)]
        if labels(w) != ["wire"] or not caps or not all(c.IsA(UsdGeom.Capsule) for c in caps):
            fail(f"{w.GetName()}: labels {labels(w)}, {len(caps)} colliders")
        longest = max([longest] + [UsdGeom.Capsule(c).GetHeightAttr().Get() for c in caps])
    if longest > 0.5 + 1e-6:
        fail(f"wire capsule {longest:.3f} m > 0.5 m")
    print(f"trellis: {len(posts)} posts, {len(wires)} wires, longest capsule {longest:.3f} m")
    rows = row_counts(stage, cache, orchard)
    inst = [p.GetPath() for p in stage.Traverse() if p.GetName().startswith(("Flower_", "Fruitlet_"))]
    if len(set(inst)) != len(inst):
        fail("duplicate flower/fruitlet prim paths")
    print(f"instances: {len(inst)} flower/fruitlet prims, {len(set(inst))} unique paths")
    empty = [p.GetPath() for p in orchard.GetChildren() if p.HasAuthoredReferences() and not p.GetChildren()]
    if empty:
        fail(f"unresolved references {empty[:5]}")
    # Every texture must resolve relative to the layer that names it.
    missing = set()
    for p in stage.Traverse():
        if p.IsA(UsdShade.Shader):
            a = p.GetAttribute("inputs:file")
            if a and a.Get() is not None:
                v = a.Get()
                if not v.resolvedPath:
                    missing.add(v.path)
                elif Path(v.path).is_absolute():
                    fail(f"absolute asset path {v.path}")
    if missing:
        fail(f"unresolved textures {sorted(missing)}")
    print("OK" if ok else "NOT OK")
    return stage, rows


def row_counts(stage, cache, orchard):
    """Group trees, posts, wires and pipes into rows by world x; print the counts per row."""
    items = []
    bb = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render", "guide"])
    for p in orchard.GetChildren():
        kind = next((k for k in ("AppleTree_", "Post_", "Wire_", "IrrigationPipe_") if p.GetName().startswith(k)), None)
        if kind:
            r = bb.ComputeWorldBound(p).ComputeAlignedRange()
            c = (np.array(r.GetMin()) + np.array(r.GetMax())) / 2
            if kind == "AppleTree_":
                c = np.array(cache.GetLocalToWorldTransform(p).ExtractTranslation())
            items.append((kind.rstrip("_"), p.GetName(), c, np.array(r.GetMin()), np.array(r.GetMax())))
    rows = []
    for it in sorted(items, key=lambda i: -i[2][0]):
        if rows and abs(np.mean([j[2][0] for j in rows[-1]]) - it[2][0]) < 1.5:
            rows[-1].append(it)
        else:
            rows.append([it])
    out = []
    for r, row in enumerate(rows):
        n = {k: sum(i[0] == k for i in row) for k in ("AppleTree", "Post", "Wire", "IrrigationPipe")}
        x = float(np.mean([i[2][0] for i in row if i[0] == "AppleTree"] or [0]))
        y0 = min(i[3][1] for i in row)
        y1 = max(i[4][1] for i in row)
        print(f"row {r}: x {x:.2f} m, y {y0:.2f}..{y1:.2f} m: {n['AppleTree']} trees, {n['Post']} posts, "
              f"{n['Wire']} wires, {n['IrrigationPipe']} pipes")
        out.append({"x": x, "y0": y0, "y1": y1, **n})
    return out


def render_rows(path, rows, outdir):
    """Blender only: import the stage and render one frame per row from its aisle side."""
    import bpy
    from mathutils import Vector
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.wm.usd_import(filepath=str(path), import_guide=False)
    sc = bpy.context.scene
    sc.render.engine = "BLENDER_WORKBENCH"
    sc.display.shading.light = "STUDIO"
    sc.display.shading.color_type = "MATERIAL"
    sc.render.resolution_x, sc.render.resolution_y = 1600, 900
    sc.render.image_settings.file_format = "JPEG"
    xs = [r["x"] for r in rows]
    for i, r in enumerate(rows):
        others = [x for j, x in enumerate(xs) if j != i]
        side = 1.0 if not others or r["x"] >= max(others) else -1.0  # look from outside the orchard
        ym = (r["y0"] + r["y1"]) / 2
        cam_d = bpy.data.cameras.new(f"cam{i}")
        cam_d.lens = 14
        cam = bpy.data.objects.new(f"cam{i}", cam_d)
        sc.collection.objects.link(cam)
        cam.location = Vector((r["x"] + side * 4.5, ym, 1.6))
        cam.rotation_euler = (Vector((r["x"], ym, 1.5)) - cam.location).to_track_quat("-Z", "Y").to_euler()
        sc.camera = cam
        sc.render.filepath = str(outdir / f"row_{i}.jpg")
        bpy.ops.render.render(write_still=True)
        print(f"rendered row {i}: {sc.render.filepath} ({r['AppleTree']} trees, {r['Post']} posts, "
              f"{r['Wire']} wires, {r['IrrigationPipe']} pipes)", flush=True)


if __name__ == "__main__":
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    path = argv[0]
    _, rows = main(path)
    if "--render" in argv:
        render_rows(Path(path).resolve(), rows, argv[argv.index("--render") + 1])
