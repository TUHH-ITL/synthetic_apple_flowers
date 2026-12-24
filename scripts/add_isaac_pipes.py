"""Add irrigation pipes to an exported Isaac orchard package without re-exporting it.

Run inside Blender (for pxr and the exporter's USD helpers):

    blender -b --python scripts/add_isaac_pipes.py -- --src /path/v1 --out /path/v1_1

Copies the package, then per row of posts adds /Trellis/IrrigationPipe_<rr> to
trellis.usdc: a black tube along the posts on the side away from the wires, at
0.35-0.6 m, radius 8-10 mm (as scripts/add_trellis.py builds it), with a visual
mesh, semantic class "pipe" and static capsule colliders of at most
--segment m. orchard.usda gets a reference per pipe; MANIFEST.json and README.md
list the pipes. Only trellis.usdc, orchard.usda, MANIFEST.json and README.md
change; tree USDs and textures are copied as they are.
"""
import argparse
import json
import random
import shutil
import sys
from pathlib import Path

import numpy as np
from pxr import Gf, Usd, UsdGeom, UsdPhysics

sys.path.insert(0, str(Path(__file__).resolve().parent))
from export_isaac_orchard import Materials, capsules, semantic, write_mesh  # noqa: E402


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--version", default="v1.1")
    ap.add_argument("--seed", type=int, default=51)
    ap.add_argument("--rows", type=float, default=1.0, help="probability of a pipe per row (1 = every row)")
    ap.add_argument("--height", type=float, nargs=2, default=(0.35, 0.6), help="m")
    ap.add_argument("--radius", type=float, nargs=2, default=(0.008, 0.010), help="m")
    ap.add_argument("--extend", type=float, default=0.5, help="m past the end posts")
    ap.add_argument("--segment", type=float, default=0.5, help="m, longest capsule")
    ap.add_argument("--sides", type=int, default=12)
    return ap.parse_args(argv)


def world_box(cache, prim):
    r = cache.ComputeWorldBound(prim).ComputeAlignedRange()
    return np.array(r.GetMin()), np.array(r.GetMax())


def post_axis(prim):
    """(point at world height z, half width along world x) for a post's box collider."""
    col = UsdGeom.Xformable(prim.GetChild("collider"))
    m = col.ComputeLocalToWorldTransform(Usd.TimeCode.Default())  # unit cube -> world
    p0 = np.array(m.Transform(Gf.Vec3d(0, 0, -0.5)))
    p1 = np.array(m.Transform(Gf.Vec3d(0, 0, 0.5)))
    half_x = 0.5 * np.linalg.norm(np.array(m.TransformDir(Gf.Vec3d(1, 0, 0))))

    def at(z):
        t = (z - p0[2]) / (p1[2] - p0[2])
        return p0 + t * (p1 - p0)
    return at, half_x


def tube(points, radius, sides):
    """Closed-side tube along a polyline: arrays dict for write_mesh (smooth normals per corner)."""
    pts = np.asarray(points, float)
    d = np.gradient(pts, axis=0)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    ref = np.array([0.0, 0.0, 1.0])
    rings, norms = [], []
    for p, t in zip(pts, d):
        u = np.cross(t, ref)
        u /= np.linalg.norm(u)
        v = np.cross(t, u)
        ang = np.linspace(0, 2 * np.pi, sides, endpoint=False)
        n = np.cos(ang)[:, None] * u + np.sin(ang)[:, None] * v
        rings.append(p + radius * n)
        norms.append(n)
    co = np.concatenate(rings).astype(np.float32)
    nv = np.concatenate(norms).astype(np.float32)
    idx = []
    for i in range(len(pts) - 1):
        for k in range(sides):
            a, b = i * sides + k, i * sides + (k + 1) % sides
            idx += [a, b, b + sides, a + sides]
    idx = np.array(idx, np.int32)
    return dict(co=co, idx=idx, counts=np.full(len(idx) // 4, 4, np.int32), nrm=nv[idx], uv=None)


def main():
    a = parse_args()
    if a.out.exists():
        sys.exit(f"{a.out} exists; pick a new --out")
    shutil.copytree(a.src, a.out)
    rng = random.Random(a.seed)
    stage = Usd.Stage.Open(str(a.out / "trellis.usdc"))
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.guide])
    root = stage.GetPrimAtPath("/Trellis")
    posts, wires = [], []
    for c in root.GetChildren():
        if c.GetName().startswith("Post_"):
            lo, hi = world_box(cache, c.GetChild("collider"))
            posts.append((c.GetName(), lo, hi, *post_axis(c)))
        elif c.GetName().startswith("Wire_"):
            wires.append(world_box(cache, c))
    # rows run along +Y: group posts by x
    rows = []
    for post in sorted(posts, key=lambda p: -(p[1][0] + p[2][0])):
        cx = (post[1][0] + post[2][0]) / 2
        if rows and abs(rows[-1][0][1][0] + rows[-1][0][2][0] - 2 * cx) < 2.0:
            rows[-1].append(post)
        else:
            rows.append([post])
    info = []
    for r, row in enumerate(rows):
        if rng.random() >= a.rows:
            continue
        row.sort(key=lambda p: p[1][1])
        xc = np.mean([(p[1][0] + p[2][0]) / 2 for p in row])
        wx = [(lo[0] + hi[0]) / 2 for lo, hi in wires if abs((lo[0] + hi[0]) / 2 - xc) < 1.0]
        side = np.sign(np.mean(wx) - xc) if wx else 1.0
        z = rng.uniform(*a.height)
        rad = rng.uniform(*a.radius)
        # touching the face of each (leaning) post at the pipe height
        pts = [(at(z)[0] - side * (hx + rad), at(z)[1], z) for _, _, _, at, hx in row]
        pts = [(pts[0][0], pts[0][1] - a.extend, z)] + pts + [(pts[-1][0], pts[-1][1] + a.extend, z)]
        # densify so the tube follows the polyline and capsules stay short
        dense = []
        for p0, p1 in zip(pts[:-1], pts[1:]):
            n = max(1, int(np.ceil(np.linalg.norm(np.subtract(p1, p0)) / 0.1)))
            dense += [tuple(np.add(p0, np.subtract(p1, p0) * t)) for t in np.arange(n) / n]
        dense.append(pts[-1])
        dense = np.array(dense)
        name = f"IrrigationPipe_{r:02d}"
        xf = UsdGeom.Xform.Define(stage, f"/Trellis/{name}")
        semantic(xf.GetPrim(), "pipe")
        mats = Materials(stage, f"/Trellis/{name}", a.out)
        mat = mats.make(f"pipe_{r:02d}", color=(0.018, 0.018, 0.02), rough_value=rng.uniform(0.3, 0.5))
        write_mesh(stage, f"/Trellis/{name}/visual", tube(dense, rad, a.sides), mat, "pipe")
        segs = capsules(dense, a.segment)
        for k, (p0, p1) in enumerate(segs):
            d = p1 - p0
            length = float(np.linalg.norm(d))
            cap = UsdGeom.Capsule.Define(stage, f"/Trellis/{name}/collider_{k:03d}")
            cap.CreateAxisAttr(UsdGeom.Tokens.z)
            cap.CreateRadiusAttr(float(rad))
            cap.CreateHeightAttr(length)
            rot = Gf.Rotation(Gf.Vec3d(0, 0, 1), Gf.Vec3d(*map(float, d / max(length, 1e-9))))
            m = Gf.Matrix4d().SetRotate(rot) * Gf.Matrix4d().SetTranslate(Gf.Vec3d(*map(float, (p0 + p1) / 2)))
            cap.AddTransformOp().Set(m)
            cap.CreatePurposeAttr(UsdGeom.Tokens.guide)
            UsdPhysics.CollisionAPI.Apply(cap.GetPrim())
        length = float(np.linalg.norm(np.diff(dense, axis=0), axis=1).sum())
        info.append({"name": name, "height_m": round(z, 3), "diameter_mm": round(2000 * rad, 1),
                     "x_m": round(float(dense[1][0]), 3), "length_m": round(length, 2), "capsules": len(segs),
                     "posts": [p[0] for p in row]})
        print(f"{name}: row of {', '.join(p[0] for p in row)}, z {z:.2f} m, d {2000 * rad:.0f} mm, "
              f"x {dense[1][0]:.3f} m (wires at {np.mean(wx) if wx else float('nan'):.3f}), "
              f"{length:.2f} m, {len(segs)} capsules")
    stage.GetRootLayer().Save()

    orch = Usd.Stage.Open(str(a.out / "orchard.usda"))
    for p in info:
        prim = orch.DefinePrim(f"/Orchard/{p['name']}", "Xform")
        prim.GetReferences().AddReference("./trellis.usdc", f"/Trellis/{p['name']}")
    orch.GetRootLayer().Save()

    man = json.loads((a.out / "MANIFEST.json").read_text())
    man["version"] = a.version
    man["trellis"]["pipes"] = info
    if "pipe" not in man["semantics"]:
        man["semantics"].insert(man["semantics"].index("wire") + 1, "pipe")
    man["colliders"]["pipe"] = f"capsules r = pipe radius, <= {a.segment} m"
    files = [f for f in a.out.rglob("*") if f.is_file()]
    man["package_mb"] = round(sum(f.stat().st_size for f in files) / 1e6, 1)
    man["files"] = len(files)
    (a.out / "MANIFEST.json").write_text(json.dumps(man, indent=1))
    readme = (a.out / "README.md").read_text().replace(f"orchard {man.get('version_src', 'v1')} for", f"orchard {a.version} for")
    table = ["", "| pipe | height m | diameter mm | length m | capsules |", "|---|---|---|---|---|"]
    table += [f"| {p['name']} | {p['height_m']} | {p['diameter_mm']} | {p['length_m']} | {p['capsules']} |" for p in info]
    readme = readme.replace("\nPollinator trees:", "\n".join(table) + "\n\nPollinator trees:", 1)
    readme = readme.replace("posts (box) and wires (capsules);", "posts (box), wires and irrigation pipes (capsules);")
    (a.out / "README.md").write_text(readme)
    print(f"wrote {a.out}: {len(info)} pipes, {man['package_mb']} MB", flush=True)


if __name__ == "__main__":
    main()
