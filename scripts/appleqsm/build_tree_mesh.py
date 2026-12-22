"""Sweep a skeleton (scripts/appleqsm/skeletonize.py) into a bark-textured tree mesh.

Stand-alone preview of one scanned tree, unvaried (no mirror, turn or scale).
The construction is src/scan_trees.build_mesh, the same the orchard uses with
--scan-trees: branches follow the largest subtree, side branches start at their
parent node, centrelines are smoothed and resampled as Catmull-Rom splines,
shoots taper and end in a closed tip, and UVs run around the stem and along it
in units of its circumference.

    blender -b --python scripts/appleqsm/build_tree_mesh.py -- \\
        results/appleqsm/tree1_skeleton.npz --out results/appleqsm/tree1_mesh.blend
"""
import argparse
import sys
from pathlib import Path

import bpy
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("skeleton", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--name", default="ScannedTree")
    a = ap.parse_args(argv)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.scale_length = 0.001  # 1 BU = 1 mm, as the orchard

    from src.material_setup import create_bark_material
    from src.scan_trees import build_mesh

    s = np.load(a.skeleton)
    pos = s["pos"] * 1000.0
    base = pos[s["parent"] < 0][0]
    pos = pos - np.array([base[0], base[1], pos[:, 2].min()])
    obj = build_mesh(a.name, pos, s["radius"] * 1000.0, s["parent"])
    obj.data.materials.append(create_bark_material())
    bpy.ops.wm.save_as_mainfile(filepath=str(a.out.resolve()))
    print(f"{a.name}: {len(obj.data.vertices)} vertices, {len(obj.data.polygons)} faces, "
          f"height {obj.dimensions.z:.0f} mm -> {a.out}")


if __name__ == "__main__":
    main(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
