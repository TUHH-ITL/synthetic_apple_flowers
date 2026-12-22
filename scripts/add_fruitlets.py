"""Replace the flower clusters of an orchard .blend by fruitlet clusters.

Each placed blossom cluster (Flower_C<idx>_<K|S> empties parented to an
AppleTree_*) becomes a fruitlet cluster at the same spurs:
- king fruitlet at the king flower, side fruitlets at side flowers;
- natural drop: 4-6 fruitlets remain per cluster (never more than there were
  flowers), the king almost always among them;
- one growth stage per scene (--stage-mm), king 10-30% larger than the sides,
  sides spread +-25%, a few stragglers much smaller (they would drop next);
- fruitlets droop with size: the body axis turns from the flower's facing
  direction towards hanging down, by up to --droop-deg at 25 mm.

Fruitlet meshes come from assets/fruitlet/fruitlets.blend (scripts/build_fruitlets.py),
linked as data (no mesh copies), nearest stage variant scaled to the target
diameter. Placed fruitlets are empties Fruitlet_C<idx>_<K|S> with children
<name>_body / _sepals / _pedicel and props diameter_mm, cluster, is_king.

    blender -b orchard.blend --python scripts/add_fruitlets.py -- --out orchard_fruitlets.blend \\
        --stage-mm 10 --seed 3
"""
import argparse
import math
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

import bpy
from mathutils import Matrix, Quaternion, Vector

ROOT = Path(__file__).resolve().parent.parent
LIB = ROOT / "assets/fruitlet/fruitlets.blend"
CLUSTER_RE = re.compile(r"^Flower_C(\d+)_([KS])(\.\d+)?$")


def load_library(path):
    with bpy.data.libraries.load(str(path), link=False) as (src, dst):
        dst.objects = [n for n in src.objects if n.startswith("Fruitlet_d")]
    coll = bpy.data.collections.new("FruitletVariants")
    bpy.context.scene.collection.children.link(coll)
    roots = []
    for o in dst.objects:
        coll.objects.link(o)
        o.hide_render = True
        o.hide_viewport = True
        if o.type == "EMPTY" and o.parent is None:
            roots.append(o)
    variants = defaultdict(list)
    for r in roots:
        variants[float(r["diameter_mm"])].append(r)
    return variants


def clusters_of_scene():
    groups = defaultdict(list)
    for o in bpy.data.objects:
        m = CLUSTER_RE.match(o.name)
        if o.type == "EMPTY" and m and o.parent is not None and o.parent.name.startswith("AppleTree_"):
            groups[(o.parent.name, int(m.group(1)))].append((o, m.group(2) == "K"))
    return groups


def delete_tree(obj):
    for c in list(obj.children_recursive):
        bpy.data.objects.remove(c, do_unlink=True)
    bpy.data.objects.remove(obj, do_unlink=True)


def droop(rot, angle):
    """Turn the +Z axis of rotation `rot` towards world -Z by `angle` radians."""
    z = rot @ Vector((0, 0, 1))
    axis = z.cross(Vector((0, 0, -1)))
    if axis.length < 1e-6:
        return rot
    full = z.angle(Vector((0, 0, -1)))
    return Quaternion(axis.normalized(), min(angle, full)) @ rot


def place(variant, name, parent, loc, rot, scale, coll):
    root = bpy.data.objects.new(name, None)
    root.empty_display_size = variant.empty_display_size
    coll.objects.link(root)
    for c in variant.children:
        o = c.copy()  # shares the mesh, keeps the hair particle modifier and props
        o.name = f"{name}_{c.name.rsplit('_', 1)[-1]}"
        o.hide_render = o.hide_viewport = False
        coll.objects.link(o)
        o.parent = root
        o.matrix_parent_inverse = Matrix.Identity(4)
        o.matrix_basis = c.matrix_basis.copy()
    root.matrix_world = Matrix.LocRotScale(loc, rot, Vector((scale,) * 3))
    # keep the world pose while parenting to the tree
    mw = root.matrix_world.copy()
    root.parent = parent
    root.matrix_world = mw
    return root


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--stage-mm", default="10", help="median side-fruitlet diameter (mm); 'a,b' draws one per tree")
    ap.add_argument("--keep", default="4,6", help="fruitlets left per cluster after drop (min,max)")
    ap.add_argument("--droop-deg", type=float, default=70.0, help="droop at 25 mm (less on smaller ones)")
    ap.add_argument("--fraction", type=float, default=1.0, help="share of clusters converted")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    rng = random.Random(a.seed)
    kmin, kmax = (int(x) for x in a.keep.split(","))
    lo, hi = (float(x) for x in (a.stage_mm + "," + a.stage_mm).split(",")[:2])
    tree_stage = {}

    variants = load_library(LIB)
    stages = sorted(variants)
    coll = bpy.data.collections.new("Fruitlets")
    bpy.context.scene.collection.children.link(coll)
    groups = clusters_of_scene()
    n_fl = n_fr = n_cl = 0
    for (tree_name, idx), members in sorted(groups.items()):
        if rng.random() > a.fraction:
            continue
        tree = bpy.data.objects[tree_name]
        stage_mm = tree_stage.setdefault(tree_name, rng.uniform(lo, hi))
        poses = [(o.matrix_world.decompose(), king) for o, king in members]
        n_fl += len(members)
        for o, _ in members:
            delete_tree(o)
        kings = [p for p in poses if p[1]]
        sides = [p for p in poses if not p[1]]
        rng.shuffle(sides)
        n = min(len(poses), rng.randint(kmin, kmax))
        keep_king = bool(kings) and rng.random() < 0.95
        chosen = (kings[:1] if keep_king else []) + sides[: n - (1 if keep_king else 0)]
        for (loc, rot, sc), king in chosen:
            d = stage_mm * (rng.uniform(1.1, 1.3) if king else rng.uniform(0.75, 1.25))
            if not king and rng.random() < 0.12:
                d *= rng.uniform(0.45, 0.65)  # straggler about to drop
            d = max(d, 3.0)
            stage = min(stages, key=lambda s: abs(math.log(s / d)))
            var = rng.choice(variants[stage])
            grown = min(max((d - 4.0) / 21.0, 0.0), 1.0)
            ang = math.radians(a.droop_deg) * grown * rng.uniform(0.6, 1.2)
            r = droop(rot, ang) @ Quaternion(Vector((0, 0, 1)), rng.uniform(0, 2 * math.pi))
            name = f"Fruitlet_C{idx:02d}_{'K' if king else 'S'}"
            root = place(var, name, tree, loc, r, d / stage, coll)
            root["diameter_mm"] = round(d, 2)
            root["cluster"] = idx
            root["is_king"] = int(king)
            n_fr += 1
        n_cl += 1
    print(f"fruitlets: {n_cl} clusters, {n_fl} flowers -> {n_fr} fruitlets; stage per tree (mm): "
          + ", ".join(f"{k} {v:.1f}" for k, v in sorted(tree_stage.items())))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(a.out.resolve()), compress=False)


if __name__ == "__main__":
    main(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
