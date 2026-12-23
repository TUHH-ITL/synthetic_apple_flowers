"""Age the open flowers of an orchard: browning petals, browned anthers, petal fall.

The flower library covers pink bud, early bloom and full bloom. A real orchard on
any one day also has flowers past their best (BBCH 65-67): petals browning from
the tip and margin inwards, anthers turned brown once their pollen is shed, and
flowers that have already dropped a petal or three. The king flower opens first,
so it ages first. Frost and rain damage look much the same: brown patches.

Per tree a bloom progress p ~ uniform(--progress) sets how far the tree is:
- each open flower (not a pink bud) ages with probability
  --age-share[0] + (--age-share[1] - --age-share[0]) * p, twice that for the king;
- an ageing flower's petals get a browned copy of their own material at one of
  three levels: tinge (tip and margin), half, or whole petal; later levels are
  likelier at higher p. The copy keeps the texture and every per-flower input the
  dataset generator drives (tint, material DR); it is assigned through
  object-linked material slots, so the shared petal meshes stay as they are;
- its anthers turn dark brown (80 %);
- with probability --fall-p * p it has lost 1-3 of its petals (the objects are
  deleted; the flower keeps its label, it still is a flower).

The browning front follows a per-vertex attribute petal_r (distance from the
petal base over the petal length, written once per shared petal mesh) plus noise
in world position, so each flower browns differently.

    blender -b orchard.blend --python scripts/add_bloom_progress.py -- --out orchard_aged.blend --seed 42
"""
import argparse
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

import bpy
import numpy as np

ROOT_RE = re.compile(r"^Flower_C(\d+)_([KS])(\.\d+)?$")
PETAL_RE = re.compile(r"_Petal_\d+(\.\d+)?$")
ANTHER_RE = re.compile(r"_Anther(\.\d+)?$")
LEVELS = {"tinge": 0.72, "half": 0.42, "full": -0.5}  # petal_r where the brown front sits
BROWN = (0.30, 0.16, 0.06, 1.0)
ANTHER_BROWN = (0.09, 0.045, 0.02, 1.0)


def petal_attribute(mesh):
    if "petal_r" in mesh.attributes:
        return
    co = np.empty(len(mesh.vertices) * 3)
    mesh.vertices.foreach_get("co", co)
    d = np.linalg.norm(co.reshape(-1, 3), axis=1)
    r = d / max(d.max(), 1e-9)
    mesh.attributes.new("petal_r", "FLOAT", "POINT").data.foreach_set("value", r.astype(np.float32))


def _albedo_source(mat):
    nodes = mat.node_tree.nodes
    bsdf = next((n for n in nodes if n.type == "BSDF_PRINCIPLED"), None)
    if bsdf is None:
        return None, None
    sock = bsdf.inputs["Base Color"]
    return bsdf, (sock.links[0].from_socket if sock.is_linked else None)


def browned(mat, level, cache):
    key = (mat.name, level)
    if key in cache:
        return cache[key]
    new = mat.copy()
    new.name = f"{mat.name}_aged_{level}"
    nodes, links = new.node_tree.nodes, new.node_tree.links
    bsdf, src = _albedo_source(new)
    if bsdf is None:
        cache[key] = mat
        return mat
    # brown front: petal_r plus world-position noise, a soft edge
    attr = nodes.new("ShaderNodeAttribute")
    attr.attribute_type = "GEOMETRY"
    attr.attribute_name = "petal_r"
    geo = nodes.new("ShaderNodeNewGeometry")
    noise = nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 0.25  # scene units are mm: blotches of a few mm
    noise.inputs["Detail"].default_value = 4.0
    links.new(geo.outputs["Position"], noise.inputs["Vector"])
    centred = nodes.new("ShaderNodeMath")
    centred.operation = "MULTIPLY_ADD"
    centred.inputs[1].default_value = 0.6
    centred.inputs[2].default_value = -0.3
    links.new(noise.outputs["Fac"], centred.inputs[0])
    front = nodes.new("ShaderNodeMath")
    front.operation = "ADD"
    links.new(attr.outputs["Fac"], front.inputs[0])
    links.new(centred.outputs["Value"], front.inputs[1])
    ramp = nodes.new("ShaderNodeMapRange")
    ramp.interpolation_type = "SMOOTHSTEP"
    ramp.inputs["From Min"].default_value = LEVELS[level]
    ramp.inputs["From Max"].default_value = LEVELS[level] + 0.18
    ramp.inputs["To Max"].default_value = 0.92
    links.new(front.outputs["Value"], ramp.inputs["Value"])
    mix = nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    mix.blend_type = "MIX"
    mix.inputs["B"].default_value = BROWN
    links.new(ramp.outputs["Result"], mix.inputs["Factor"])
    if src is not None:
        links.new(src, mix.inputs["A"])
        # every consumer of the albedo (base colour, translucency) sees the brown
        for link in list(links):
            if link.from_socket == src and link.to_node != mix:
                to = link.to_socket
                links.remove(link)
                links.new(mix.outputs["Result"], to)
    else:
        mix.inputs["A"].default_value = bsdf.inputs["Base Color"].default_value
        links.new(mix.outputs["Result"], bsdf.inputs["Base Color"])
    cache[key] = new
    return new


def browned_anther(mat, cache):
    key = (mat.name, "anther")
    if key not in cache:
        new = mat.copy()
        new.name = f"{mat.name}_aged"
        bsdf, src = _albedo_source(new)
        if bsdf is not None:
            if src is not None:
                for link in list(src.links):
                    if link.to_socket == bsdf.inputs["Base Color"]:
                        new.node_tree.links.remove(link)
            bsdf.inputs["Base Color"].default_value = ANTHER_BROWN
        cache[key] = new
    return cache[key]


def relink(obj, fn):
    for slot in obj.material_slots:
        if slot.material is None:
            continue
        m = fn(slot.material)
        slot.link = "OBJECT"
        slot.material = m


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--progress", type=float, nargs=2, default=(0.0, 1.0), help="bloom progress per tree")
    ap.add_argument("--age-share", type=float, nargs=2, default=(0.04, 0.40),
                    help="share of open flowers ageing at progress 0 and 1")
    ap.add_argument("--fall-p", type=float, default=0.45, help="odds an ageing flower lost petals, at progress 1")
    a = ap.parse_args(argv)
    rng = random.Random(a.seed)

    trees = defaultdict(list)
    for o in bpy.data.objects:
        if ROOT_RE.match(o.name) and o.parent is not None and o.parent.name.startswith("AppleTree_"):
            trees[o.parent.name].append(o)
    cache = {}
    done_mesh = set()
    counts = defaultdict(int)
    for tree_name in sorted(trees):
        p = rng.uniform(*a.progress)
        share = a.age_share[0] + (a.age_share[1] - a.age_share[0]) * p
        n_tree = 0
        for root in sorted(trees[tree_name], key=lambda o: o.name):
            parts = [c for c in root.children_recursive if c.type == "MESH"]
            petals = [c for c in parts if PETAL_RE.search(c.name)]
            if not petals or any(s.material and s.material.name.startswith("FlowerPetal_heavy")
                                 for c in petals for s in c.material_slots):
                continue  # a bud
            king = ROOT_RE.match(root.name).group(2) == "K"
            if rng.random() > min(1.0, share * (2.0 if king else 1.0)):
                continue
            w = {"tinge": 1.0 - 0.6 * p, "half": 0.3 + 0.5 * p, "full": 0.05 + 0.5 * p}
            level = rng.choices(list(w), weights=list(w.values()))[0]
            for c in petals:
                if c.data.name not in done_mesh:
                    petal_attribute(c.data)
                    done_mesh.add(c.data.name)
                relink(c, lambda m: browned(m, level, cache))
            if rng.random() < 0.8:
                for c in parts:
                    if ANTHER_RE.search(c.name):
                        relink(c, lambda m: browned_anther(m, cache))
            lost = 0
            if rng.random() < a.fall_p * p and len(petals) > 3:
                lost = rng.randint(1, min(3, len(petals) - 2))
                for c in rng.sample(petals, lost):
                    bpy.data.objects.remove(c)
            root["bloom_age"] = level
            root["petals_lost"] = lost
            counts[level] += 1
            counts["lost_petals"] += lost
            counts["flowers_lost_petals"] += lost > 0
            n_tree += 1
        print(f"  {tree_name}: progress {p:.2f}, ageing share {share:.2f}, {n_tree} flowers aged")
    print(f"bloom progress: {sum(counts[k] for k in LEVELS)} flowers aged ("
          + ", ".join(f"{k} {counts[k]}" for k in LEVELS) + f"), {counts['flowers_lost_petals']} lost "
          f"{counts['lost_petals']} petals; {len(cache)} aged materials")
    bpy.ops.wm.save_as_mainfile(filepath=str(Path(a.out).resolve()), compress=False)


if __name__ == "__main__":
    main(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
