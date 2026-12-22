"""Check an exported Isaac orchard against the oskar sim's requirements.

Opens orchard.usda with pxr and reports stage metadata, per-tree prim names,
flower count and size, triangles, colliders and unresolved asset paths.

    blender -b --python scripts/check_isaac_orchard.py -- results/isaac_orchard_v1/usd/orchard.usda
    python check_isaac_orchard.py orchard.usda      (any Python with pxr, e.g. Isaac Sim's)

Also checks the spec v1 parts: unresolved references (a failing reference
leaves an empty prim), posts (box collider), wires (capsule colliders,
segments <= 0.5 m) and semantics labels on every tree part, post and wire.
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


if __name__ == "__main__":
    main(sys.argv[sys.argv.index("--") + 1] if "--" in sys.argv else sys.argv[1])
