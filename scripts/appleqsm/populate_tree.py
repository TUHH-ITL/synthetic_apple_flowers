"""Put flower clusters on a scanned tree (build_tree_mesh.py) at spur sites.

Apple flowers come from mixed buds on spurs, short shoots on two-year and older
wood. In the skeleton that is wood between --radius mm thick: thinner is the
one-year shoot, thicker the leader and the scaffold bases, where there are no
spurs. Sites are drawn from those nodes above --min-height, at least --spacing
apart, and each spur points out of its branch and somewhat up. On each site the
pipeline's own create_realistic_cluster builds the corymb from the artist
flower library (optionally with the AI petals), so the flowers are exactly the
ones the synthetic orchards use; only the tree differs.

    blender -b results/appleqsm/tree1_mesh.blend --python scripts/appleqsm/populate_tree.py -- \\
        results/appleqsm/tree1_skeleton.npz --out results/appleqsm/tree1_flowers.blend --ai-petals
"""
import argparse
import math
import random
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("skeleton", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--clusters", type=int, default=70)
    ap.add_argument("--cluster-size", type=int, nargs=2, default=(4, 6))
    ap.add_argument("--variants", type=int, default=80)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--radius", type=float, nargs=2, default=(3.0, 15.0), help="mm, spur-bearing wood")
    ap.add_argument("--min-height", type=float, default=600.0, help="mm")
    ap.add_argument("--spacing", type=float, default=120.0, help="mm between clusters")
    ap.add_argument("--secondary-bud-weight", type=float, default=0.29)
    ap.add_argument("--ai-petals", action="store_true")
    ap.add_argument("--tuft-tip-share", type=float, default=0.6,
                    help="share of shoot tips that carry a leaf tuft (terminal buds break first)")
    ap.add_argument("--tuft-lateral", type=float, default=0.04,
                    help="share of one-year wood nodes that carry a lateral leaf tuft")
    a = ap.parse_args(argv)

    from src.artist_flower_library import ArtistFlowerLibrary
    from src.cluster_generator import create_flower_instance, create_realistic_cluster, set_secondary_bud_weight

    random.seed(a.seed)
    rng = random.Random(a.seed)
    tree = next(o for o in bpy.data.objects if o.type == "MESH")
    tree.name = "AppleTree_scan"  # the rosette script keys on the AppleTree prefix

    # skeleton in the mesh's frame (build_tree_mesh.py: mm, base at the origin)
    s = np.load(a.skeleton)
    pos = s["pos"] * 1000.0
    rad = s["radius"] * 1000.0
    parent = s["parent"]
    base = pos[parent < 0][0]
    pos = pos - np.array([base[0], base[1], pos[:, 2].min()])

    candidates = [i for i in range(len(pos))
                  if parent[i] >= 0 and a.radius[0] <= rad[i] <= a.radius[1] and pos[i, 2] >= a.min_height]
    rng.shuffle(candidates)
    sites = []
    for i in candidates:
        if all(np.linalg.norm(pos[i] - pos[j]) >= a.spacing for j in sites):
            sites.append(i)
        if len(sites) >= a.clusters:
            break
    print(f"{len(candidates)} spur-wood nodes, {len(sites)} cluster sites")

    library = ArtistFlowerLibrary(seed=a.seed, ai_petals=a.ai_petals)
    library.generate(num_variants=a.variants, verbose=False)
    set_secondary_bud_weight(a.secondary_bud_weight)

    flowers = 0
    for c_idx, i in enumerate(sites):
        axis = Vector(pos[i] - pos[parent[i]]).normalized()
        # out of the branch: the upward direction with the axis removed, turned
        # a random amount round the branch so spurs do not all point the same way
        up = Vector((0, 0, 1)) - axis * axis.z
        if up.length < 1e-3:
            up = axis.orthogonal()
        up.normalize()
        out = Matrix.Rotation(rng.uniform(-1.2, 1.2), 3, axis) @ up
        spur = (out * 0.75 + Vector((0, 0, 0.35))).normalized()
        site = {
            "position": Vector(pos[i]) + out * rad[i],
            "direction": spur,
            "branch_level": float(pos[i, 2] / pos[:, 2].max()),
        }
        size = rng.randint(*a.cluster_size)
        for flower in create_realistic_cluster(library, site, size):
            inst = create_flower_instance(flower["variant"], flower, parent_tree=tree)
            inst.name = f"Flower_C{c_idx:02d}_{'K' if flower['is_king_bloom'] else 'S'}"
            flowers += 1
    # Leaf-tuft anchors for add_leaf_rosettes.py --anchors: shoot tips and some
    # lateral buds on one-year wood (thinner than spur wood), pointing along
    # the shoot. Saved in world mm, the frame the tree mesh sits in.
    children = np.zeros(len(pos), int)
    for par in parent[parent >= 0]:
        children[par] += 1
    anchors = []
    for i in range(len(pos)):
        if parent[i] < 0 or pos[i, 2] < a.min_height * 0.5:
            continue
        tip = children[i] == 0
        if (tip and rng.random() < a.tuft_tip_share) or (
                not tip and rad[i] < a.radius[0] and rng.random() < a.tuft_lateral):
            d = pos[i] - pos[parent[i]]
            anchors.append(np.concatenate([pos[i], d / (np.linalg.norm(d) + 1e-9)]))
    np.save(a.out.with_suffix(".anchors.npy"), np.array(anchors))
    print(f"{len(anchors)} leaf-tuft anchors -> {a.out.with_suffix('.anchors.npy')}")
    # the library's template flowers stay hidden, as in the orchard
    variants = bpy.data.collections.get("FlowerVariants")
    if variants is not None:
        variants.hide_render = True
    print(f"{len(sites)} clusters, {flowers} flowers")
    bpy.ops.wm.save_as_mainfile(filepath=str(a.out.resolve()))


if __name__ == "__main__":
    main(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
