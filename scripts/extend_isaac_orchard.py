"""Extend an Isaac orchard package along its rows with rotated copies of its own trees.

Run inside Blender (for pxr and the exporter's USD helpers):

    blender -b --python scripts/extend_isaac_orchard.py -- --src /path/v1_1 --out /path/v1_2 --per-row 3

Each row gets --per-row more trees past its last tree, spaced like the
existing ones. A new tree is a reference to one of the package's existing tree
USDs, rotated about its trunk (Z) by a random angle of at least --min-angle
degrees away from the source and placed at the new position. Sources are taken
from the *other* rows, so a tree never stands in the same row as its own copy
(with one row, sources are spread so a copy is never next to its source).

Each new tree gets a post: the source tree's post, shifted with the tree (same
offset to the trunk, not rotated). Wires and irrigation pipes are rebuilt from
the first to the last post of each row: the existing polyline up to the old
last post is kept, the extension hangs between the new posts at the row's mean
attachment height and offset with a small sag, and ends with the old overhang.
Visual tubes and capsule colliders (<= --segment m) are rewritten with the
original radii and materials. The ground plane is enlarged.

Tree USDs and textures are copied unchanged; trellis.usdc, orchard.usda,
MANIFEST.json and README.md are rewritten. MANIFEST/README list every copy with
its source tree and rotation angle.
"""
import argparse
import json
import math
import random
import shutil
import sys
from pathlib import Path

import numpy as np
from pxr import Gf, Usd, UsdGeom, UsdPhysics, Vt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from add_isaac_pipes import tube  # noqa: E402
from export_isaac_orchard import capsules, write_mesh  # noqa: E402


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--version", default="v1.2")
    ap.add_argument("--per-row", type=int, default=3, help="trees to add at the end of each row")
    ap.add_argument("--spacing", type=float, nargs=2, default=(0.9, 1.1), help="m between trees along the row")
    ap.add_argument("--jitter-x", type=float, default=0.05, help="m, across the row")
    ap.add_argument("--min-angle", type=float, default=60.0, help="deg, rotation away from the source")
    ap.add_argument("--sag", type=float, nargs=2, default=(0.01, 0.02), help="m, wire/pipe sag mid-span")
    ap.add_argument("--segment", type=float, default=0.5, help="m, longest capsule")
    ap.add_argument("--seed", type=int, default=12)
    return ap.parse_args(argv)


def centerline(stage, prim):
    """Ordered polyline (N x 3), visual radius, ring size and collider radius of a wire/pipe.

    The visual is a tube of rings (the exporter's and add_isaac_pipes.py's layout):
    ring centres give the exact centreline, ring spread the visual radius."""
    vis = UsdGeom.Mesh(prim.GetChild("visual"))
    p = np.array(vis.GetPointsAttr().Get(), float)
    idx = np.array(vis.GetFaceVertexIndicesAttr().Get())
    diffs = sorted({abs(int(d)) for d in idx[1:4] - idx[0]})
    sides = min(d for d in diffs if d > 1 and len(p) % d == 0)
    rings = p.reshape(-1, sides, 3)
    line = rings.mean(1)
    vrad = float(np.linalg.norm(rings - line[:, None], axis=2).mean())
    if line[0][1] > line[-1][1]:
        line = line[::-1]
    crad = next(UsdGeom.Capsule(c).GetRadiusAttr().Get() for c in prim.GetChildren() if c.IsA(UsdGeom.Capsule))
    return line, vrad, sides, float(crad)


def densify(pts, step=0.1):
    out = [pts[0]]
    for p0, p1 in zip(pts[:-1], pts[1:]):
        n = max(1, int(math.ceil(np.linalg.norm(p1 - p0) / step)))
        out += [p0 + (p1 - p0) * (k / n) for k in range(1, n + 1)]
    return np.array(out)


def at_y(line, y):
    """Point on the polyline at world y (linear)."""
    return np.array([np.interp(y, line[:, 1], line[:, k]) for k in range(3)])


def hang(p0, p1, sag, step=0.1):
    n = max(2, int(math.ceil(np.linalg.norm(p1 - p0) / step)))
    t = np.arange(n) / n
    pts = p0 + np.outer(t, p1 - p0)
    pts[:, 2] -= sag * 4 * t * (1 - t)
    return pts


def main():
    a = parse_args()
    if a.out.exists():
        sys.exit(f"{a.out} exists; pick a new --out")
    rng = random.Random(a.seed)
    man = json.loads((a.src / "MANIFEST.json").read_text())
    shutil.copytree(a.src, a.out)

    orch = Usd.Stage.Open(str(a.out / "orchard.usda"))
    trel = Usd.Stage.Open(str(a.out / "trellis.usdc"))
    cache = UsdGeom.XformCache()
    trees = {n: dict(t) for n, t in man["trees"].items()}
    for n, t in trees.items():
        m = cache.GetLocalToWorldTransform(orch.GetPrimAtPath(f"/Orchard/{n}"))
        t["matrix"] = Gf.Matrix4d(m)
        t["pos"] = np.array(m.ExtractTranslation())
    posts = {p["tree"]: p for p in man["trellis"]["posts"]}

    # rows along +Y, grouped by x
    rows = []
    for n in sorted(trees, key=lambda n: trees[n]["pos"][0], reverse=True):
        if rows and abs(trees[rows[-1][0]]["pos"][0] - trees[n]["pos"][0]) < 1.5:
            rows[-1].append(n)
        else:
            rows.append([n])
    for r in rows:
        r.sort(key=lambda n: trees[n]["pos"][1])
    print("rows:", rows, flush=True)

    next_id = len(trees)
    copies, new_posts = [], []
    row_new = []
    for ri, row in enumerate(rows):
        others = [n for rj, rr in enumerate(rows) if rj != ri for n in rr] or row
        pool = others[:]
        rng.shuffle(pool)
        xs = [trees[n]["pos"][0] for n in row]
        y = trees[row[-1]]["pos"][1]
        added = []
        for k in range(a.per_row):
            if not pool:
                pool = others[:]
                rng.shuffle(pool)
            src = pool.pop()
            if len(rows) == 1:  # never next to its own source or the previous copy of it
                prev = [row[-1]] + [c["source"] for c in added[-1:]]
                if src in prev and pool:
                    pool.insert(0, src)
                    src = pool.pop()
            y += rng.uniform(*a.spacing)
            x = float(np.mean(xs)) + rng.uniform(-a.jitter_x, a.jitter_x)
            ang = rng.uniform(a.min_angle, 360 - a.min_angle)
            name = f"AppleTree_{next_id:02d}"
            next_id += 1
            m = Gf.Matrix4d(trees[src]["matrix"])
            m.SetTranslateOnly(Gf.Vec3d(0, 0, 0))
            m = m * Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(0, 0, 1), ang))
            m.SetTranslateOnly(Gf.Vec3d(x, y, float(trees[src]["pos"][2])))
            prim = orch.DefinePrim(f"/Orchard/{name}", "Xform")
            prim.GetReferences().AddReference(f"./{src}.usdc")
            xf = UsdGeom.Xformable(prim)
            xf.ClearXformOpOrder()
            xf.AddTransformOp().Set(m)
            delta = np.array([x, y, 0.0]) - trees[src]["pos"] * np.array([1, 1, 0])
            sp = posts[src]
            pname = f"Post_{int(name[-2:]):02d}"
            pm = Gf.Matrix4d(cache.GetLocalToWorldTransform(orch.GetPrimAtPath(f"/Orchard/{sp['name']}")))
            pm.SetTranslateOnly(pm.ExtractTranslation() + Gf.Vec3d(*map(float, delta)))
            pp = orch.DefinePrim(f"/Orchard/{pname}", "Xform")
            pp.GetReferences().AddReference("./trellis.usdc", f"/Trellis/{sp['name']}")
            pxf = UsdGeom.Xformable(pp)
            pxf.ClearXformOpOrder()
            pxf.AddTransformOp().Set(pm)
            c = {"name": name, "source": src, "rotation_deg": round(ang, 1), "x": round(x, 3), "y": round(y, 3),
                 "height_m": trees[src]["height_m"], "usd_mb": trees[src]["usd_mb"], "post": pname}
            added.append(c)
            copies.append(c)
            new_posts.append({"name": pname, "x": round(sp["x"] + float(delta[0]), 3),
                              "y": round(sp["y"] + float(delta[1]), 3), "height_m": sp["height_m"],
                              "tree": name, "copy_of": sp["name"]})
            print(f"{name} = {src} rotated {ang:.0f} deg at ({x:.2f}, {y:.2f}), {pname} = {sp['name']} shifted", flush=True)
        row_new.append(added)

    # wires and pipes: keep the old polyline to the old last post, hang the rest from the new posts
    info = {"wires": [], "pipes": []}
    for prim in list(trel.GetPrimAtPath("/Trellis").GetChildren()):
        nm = prim.GetName()
        if not nm.startswith(("Wire_", "IrrigationPipe_")):
            continue
        line, vrad, sides, crad = centerline(trel, prim)
        ri = int(np.argmin([abs(np.mean([trees[n]["pos"][0] for n in r]) - line[:, 0].mean()) for r in rows]))
        row_posts = [posts[n] for n in rows[ri]]
        old_ys = [p["y"] for p in row_posts]
        attach = np.array([at_y(line, yy) for yy in old_ys])
        dx = float(np.mean(attach[:, 0] - np.array([p["x"] for p in row_posts])))
        z0 = float(attach[:, 2].mean())
        overhang = line[-1][1] - old_ys[-1]
        kept = line[line[:, 1] < old_ys[-1] - 1e-6]
        pts = [kept, attach[-1:]]
        prev = attach[-1]
        extra = [p for p in new_posts if p["tree"] in {c["name"] for c in row_new[ri]}]
        for p in sorted(extra, key=lambda p: p["y"]):
            nxt = np.array([p["x"] + dx, p["y"], z0 + rng.uniform(-0.01, 0.01)])
            pts.append(hang(prev, nxt, rng.uniform(*a.sag))[1:])
            pts.append(nxt[None])
            prev = nxt
        pts.append(np.array([[prev[0], prev[1] + overhang, prev[2]]]))
        dense = densify(np.concatenate(pts))
        for c in prim.GetChildren():
            if c.GetName() == "visual" or c.GetName().startswith("collider_"):
                trel.RemovePrim(c.GetPath())
        mat = trel.GetPrimAtPath(f"{prim.GetPath()}/Looks")
        mat = [m for m in mat.GetChildren()][0] if mat else None
        from pxr import UsdShade
        label = "pipe" if nm.startswith("Irrigation") else "wire"
        write_mesh(trel, f"{prim.GetPath()}/visual", tube(dense, vrad, sides),
                   UsdShade.Material(mat) if mat else None, label)
        segs = capsules(dense, a.segment)
        for k, (p0, p1) in enumerate(segs):
            d = p1 - p0
            length = float(np.linalg.norm(d))
            cap = UsdGeom.Capsule.Define(trel, f"{prim.GetPath()}/collider_{k:03d}")
            cap.CreateAxisAttr(UsdGeom.Tokens.z)
            cap.CreateRadiusAttr(crad)
            cap.CreateHeightAttr(length)
            rot = Gf.Rotation(Gf.Vec3d(0, 0, 1), Gf.Vec3d(*map(float, d / max(length, 1e-9))))
            m = Gf.Matrix4d().SetRotate(rot) * Gf.Matrix4d().SetTranslate(Gf.Vec3d(*map(float, (p0 + p1) / 2)))
            cap.AddTransformOp().Set(m)
            cap.CreatePurposeAttr(UsdGeom.Tokens.guide)
            UsdPhysics.CollisionAPI.Apply(cap.GetPrim())
        length = float(np.linalg.norm(np.diff(dense, axis=0), axis=1).sum())
        longest = max(float(np.linalg.norm(p1 - p0)) for p0, p1 in segs)
        key = "pipes" if label == "pipe" else "wires"
        old = next(w for w in man["trellis"][key] if w["name"] == nm)
        new = dict(old, length_m=round(length, 2), capsules=len(segs))
        if key == "wires":
            new["longest_capsule_m"] = round(longest, 2)
        else:
            new["posts"] = old["posts"] + [p["name"] for p in extra]
        info[key].append(new)
        print(f"{nm}: row {ri}, {length:.2f} m, {len(segs)} capsules (<= {longest:.2f} m), radius visual "
              f"{vrad * 1000:.1f} mm collider {crad * 1000:.1f} mm", flush=True)
    trel.GetRootLayer().Save()

    # ground covers the longer rows
    g = UsdGeom.Mesh(orch.GetPrimAtPath("/Orchard/Ground"))
    p = np.array(g.GetPointsAttr().Get())
    ymax = max(c["y"] for c in copies) + 5.0
    p[p[:, 1] == p[:, 1].max(), 1] = ymax
    g.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(p.astype(np.float32)))
    g.GetExtentAttr().Set([Gf.Vec3f(*map(float, p.min(0))), Gf.Vec3f(*map(float, p.max(0)))])
    st = UsdGeom.PrimvarsAPI(g).GetPrimvar("st")
    st.Set(Vt.Vec2fArray.FromNumpy((p[:, :2] / 2.0).astype(np.float32)))
    orch.GetRootLayer().Save()

    man["version"] = a.version
    for c in copies:
        man["trees"][c["name"]] = {"x": c["x"], "y": c["y"], "height_m": c["height_m"], "usd_mb": c["usd_mb"],
                                   "copy_of": c["source"], "rotation_deg": c["rotation_deg"]}
    man["trellis"]["posts"] += new_posts
    man["trellis"]["wires"] = sorted(info["wires"], key=lambda w: w["name"])
    man["trellis"]["pipes"] = sorted(info["pipes"], key=lambda w: w["name"])
    man["layout"] = f"{len(rows)} rows x {len(rows[0]) + a.per_row} trees"
    man["copies_note"] = (f"{', '.join(c['name'] for c in copies)} are rotated copies of the scanned trees "
                          f"(same USD file, rotated about the trunk by rotation_deg, placed in the other row); "
                          f"they are not new scans. Posts of the copies are shifted copies of the source tree's post.")
    files = [f for f in a.out.rglob("*") if f.is_file()]
    man["package_mb"] = round(sum(f.stat().st_size for f in files) / 1e6, 1)
    man["files"] = len(files)
    (a.out / "MANIFEST.json").write_text(json.dumps(man, indent=1))

    t = man["trees"]
    lines = [f"# Scanned-tree orchard {a.version} for Isaac Sim", "",
             f"{man['layout']}. Open `orchard.usda` (metersPerUnit 1, Z up, ground z = 0, rows along +Y). One USD per "
             "scanned tree, posts, wires and irrigation pipes in `trellis.usdc`; all paths relative. "
             "Check: `python check_isaac_orchard.py orchard.usda` (fails on unresolved references; with Blender, "
             "`--render DIR` renders one frame per row).", "",
             f"**{', '.join(c['name'] for c in copies)} are rotated copies** of the 6 scanned trees: the same tree "
             "USD, rotated about its trunk and placed in the other row, so no tree shares a row with its own copy. "
             "They are not new scans. Prim paths are unique (/Orchard/AppleTree_NN/...), so flower and fruitlet "
             "instances of a copy are separate prims.", "",
             "| tree | x m | y m | height m | copy of | rotation deg |", "|---|---|---|---|---|---|"]
    lines += [f"| {n} | {v['x']} | {v['y']} | {v['height_m']} | {v.get('copy_of', '-')} | "
              f"{v.get('rotation_deg', '-')} |" for n, v in sorted(t.items())]
    lines += ["", "| post | x m | y m | height m | tree |", "|---|---|---|---|---|"]
    lines += [f"| {p['name']} | {p['x']} | {p['y']} | {p['height_m']} | {p['tree']} |"
              for p in man["trellis"]["posts"]]
    lines += ["", "| wire | height m | length m | capsules |", "|---|---|---|---|"]
    lines += [f"| {w['name']} | {w['height_m']} | {w['length_m']} | {w['capsules']} |" for w in man["trellis"]["wires"]]
    lines += ["", "| pipe | height m | diameter mm | length m | capsules |", "|---|---|---|---|---|"]
    lines += [f"| {p['name']} | {p['height_m']} | {p['diameter_mm']} | {p['length_m']} | {p['capsules']} |"
              for p in man["trellis"]["pipes"]]
    lines += ["", "Pollinator trees: none.", "",
              f"Colliders: static CollisionAPI only (no rigid bodies) on tree_trunk, tree_branches_thick (branches >= "
              f"{man.get('thick_branch_min_diameter_mm', 10):.0f} mm diameter), posts (box), wires and irrigation pipes "
              "(capsules); none on twigs, leaves or flowers. Collider prims have purpose guide (invisible).", "",
              f"Package size {man['package_mb'] / 1000:.2f} GB, {man['files']} files."]
    (a.out / "README.md").write_text("\n".join(lines) + "\n")
    print(f"wrote {a.out}: {len(copies)} copies, {man['package_mb']} MB", flush=True)


if __name__ == "__main__":
    main()
