"""Generate a randomized apple tree orchard using Blender's Sapling addon.

Usage (random cluster counts from FLOWER_PARAMS range):
    blender --background --python scripts/generate_orchard.py

Usage (exact per-tree cluster counts):
    blender --background --python scripts/generate_orchard.py -- \
        --clusters 50,100,200,300 --output orchard_50_100_200_300.blend
"""

import argparse
import random
import sys
from pathlib import Path

import bpy

# bpy.data.filepath is empty when running with --background; fall back to __file__.
if bpy.data.filepath:
    project_root = Path(bpy.data.filepath).parent
else:
    project_root = Path(__file__).resolve().parent.parent

if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

import addon_utils
from mathutils import Euler, Vector
from src import FlowerLibrary, assign_materials_to_tree, place_flowers_on_tree

blender_dir = Path(bpy.app.binary_path).parent
blender_version = f"{bpy.app.version[0]}.{bpy.app.version[1]}"

sapling_paths = [
    # Blender 4.x extensions system
    Path.home()
    / ".config"
    / "blender"
    / blender_version
    / "extensions"
    / "user_default"
    / "sapling_tree_gen",
    # Traditional addon location
    blender_dir / blender_version / "scripts" / "addons" / "add_curve_sapling",
    # User scripts addon location
    Path.home()
    / ".config"
    / "blender"
    / blender_version
    / "scripts"
    / "addons"
    / "add_curve_sapling",
]

sapling_path = None
for path in sapling_paths:
    if path.exists():
        sapling_path = path
        break

if sapling_path and str(sapling_path.parent) not in sys.path:
    sys.path.insert(0, str(sapling_path.parent))

try:
    try:
        import sapling_tree_gen

        sapling_tree_gen.register()
        print("✓ Sapling Tree Gen addon registered")
    except ImportError:
        import add_curve_sapling

        add_curve_sapling.register()
        print("✓ Sapling addon registered")
except Exception as e:
    if hasattr(bpy.ops.curve, "tree_add"):
        print("✓ Sapling addon already available")
    else:
        print(f"⚠️  Sapling import/register failed: {e}")
        print(f"  Checked paths: {[str(p) for p in sapling_paths]}")
        print("  Trying standard addon enable...")
        addon_utils.enable(
            "sapling_tree_gen",
            default_set=True,
            persistent=True,
        )


TREE_PARAMS = {
    "scale": (2000.0, 3000.0),  # mm (1 BU = 1mm)
    "scaleV": (0.17, 0.2),
    "shape": "3",  # cylindrical: uniform branch length top to bottom
    "branchDist": 1.0,
    "levels": [3, 4],
    "branches_l0": (0, 0),
    "branches_l1": (25, 35),
    "branches_l2": (8, 12),
    "branches_l3": (3, 7),
    # 80-120° from trunk: 90° = horizontal, >90° = drooping
    "downAngle_l1": (80, 120),
    "downAngle_l2": (60, 90),
    "downAngle_l3": (50, 80),
    "downAngleV_l1": (10, 20),
    "downAngleV_l2": (10, 15),
    "downAngleV_l3": (10, 15),
    "rotate_l0": (130, 150),
    "rotate_l1": (130, 150),
    "rotate_l2": (130, 150),
    "rotate_l3": (70, 90),
    "curve_l0": (15, 30),
    "curve_l1": (20, 40),
    "curve_l2": (15, 30),
    "curve_l3": (10, 20),
    # curveV is the primary crookedness driver: random variation applied at each segment.
    "curveV_l0": (60, 100),
    "curveV_l1": (80, 140),
    "curveV_l2": (50, 150),
    "curveV_l3": (50, 150),
    # curveBack adds an S-shape by bending back at branch midpoint.
    "curveBack_l0": (-40, -20),
    "curveBack_l1": (-60, -30),
    "curveBack_l2": (-40, -20),
    "curveBack_l3": (-25, -10),
    "curveRes": (10, 16),
    "length_l0": (0.95, 1.0),
    "length_l1": (0.12, 0.18),
    "length_l2": (0.4, 0.6),
    "length_l3": (0.3, 0.5),
    "lengthV_l1": (0.06, 0.09),
    "lengthV_l2": (0.05, 0.1),
    "lengthV_l3": (0.05, 0.1),
    "ratio": (
        0.018,
        0.022,
    ),  # base radius ratio giving ~5-6cm trunk diameter at 1m
    "ratioPower": (1.0, 1.3),
    "scale0": (0.8, 1.0),
    "scaleV0": (0.05, 0.1),
    # l1 has minimal taper (blunt pruned ends); l2/l3 taper fully (natural tips).
    "taper_l1": (0.2, 0.4),
    "taper_l2": (1.0, 1.0),
    "taper_l3": (1.0, 1.0),
    "minRadius": (1, 2),
    "radiusTweak_l2": (0.5, 0.6),
    "radiusTweak_l3": (0.2, 0.3),
    # A real apple leaf is 50-100 mm long. The earlier 36-38 produced a 34 mm
    # blade -- about the size of a blossom, where it should be clearly larger --
    # and the canopy carried 4273 of them per tree. Growing the leaf without
    # thinning would quadruple the leaf area, so the count per branch drops by
    # the square of the size change, landing near 1100 leaves and holding the
    # projected canopy area roughly where it was. Measured against the two
    # hand-annotated sets, this took mask fragmentation from 18.8% to 15.6%
    # (real 16.7%) and median elongation to 1.23 (real 1.21 / 1.23).
    "leafScale": (72.0, 76.0),
    "leafScaleX": (0.6, 0.7),
    "leaves": (2, 3),
    "bend": (2, 4),
}

FLOWER_PARAMS = {
    "target_clusters": (100, 400),
    "cluster_size_min": 3,
    "cluster_size_max": 7,
}

PINK_LEVELS = ["white", "light", "medium", "heavy"]


def _parse_args() -> argparse.Namespace:
    """Parse optional args passed after '--' via blender --python."""
    try:
        sep = sys.argv.index("--")
        script_args = sys.argv[sep + 1 :]
    except ValueError:
        script_args = []

    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument(
        "--clusters",
        type=lambda s: [int(x) for x in s.split(",")],
        default=None,
        help="Exact cluster count per tree, e.g. 50,100,200,300",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Output .blend path (default: orchard.blend)",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--variants", type=int, default=35,
        help="Size of the flower library. Every placed flower is a straight "
             "copy of one of these, so this -- not the number of flowers on "
             "the tree -- is the training set's whole geometric vocabulary. At "
             "the old default of 35, one template appeared 49 times on a "
             "single tree and 13k annotated instances came from 31 shapes.",
    )
    parser.add_argument(
        "--artist-flowers",
        action="store_true",
        default=False,
        help="Assemble blossoms from the artist-delivered meshes instead of "
             "generating them procedurally. Everything downstream -- naming, "
             "part structure, the pedicel exclusion in generate_dataset -- is "
             "identical either way, so the two orchards differ only in the "
             "flower geometry and can be compared directly.",
    )
    parser.add_argument(
        "--artist-library",
        default=None,
        help="Path to the artist .blend (defaults to the 2026-09-18 delivery).",
    )
    parser.add_argument(
        "--pink-level",
        choices=["white", "light", "medium", "heavy"],
        default=None,
        help="Fix petal pink level for all trees (default: random per tree)",
    )
    parser.add_argument(
        "--rows", type=int, default=None,
        help="Override orchard row count (default: from ORCHARD_LAYOUT)",
    )
    parser.add_argument(
        "--cols", type=int, default=None,
        help="Override trees-per-row count (default: from ORCHARD_LAYOUT)",
    )
    parser.add_argument(
        "--leaves", type=int, nargs=2, default=None, metavar=("MIN", "MAX"),
        help="Leaves per branch, overriding TREE_PARAMS['leaves']. The two "
             "camera domains were shot at different points in the season and "
             "need different canopies. Apple blossom opens before the leaves "
             "expand, and the Basler mapping frames are at full bloom: their "
             "tiles are not green at all, with mean red 131.6 against mean "
             "green 130.4, and 7.2% of pixels green-dominant. Our renders of "
             "that domain sit at 153.6 / 161.8 and 38.6%, a canopy a month too "
             "far along. The ZED pruning frames do carry foliage -- 112.6 / "
             "130.4, 30.5% -- and our ZED renders match them at 28.1%, so the "
             "count stays as it is there and comes down for Basler.",
    )
    parser.add_argument(
        "--secondary-bud-weight", type=float, default=None,
        help="Odds that a flower beside the king bloom is a bud (default 0.50). "
             "This is what sets the orchard's bud share; 0.29 brings rendered "
             "instances from about 38 %% buds to about 20 %%.",
    )
    parser.add_argument(
        "--tree-dr", action="store_true",
        help="Randomise tree geometry per tree towards thicker, gnarlier wood with more spurs (TREE_DR).",
    )
    parser.add_argument(
        "--tree-shape-offset", type=int, default=0,
        help="Add this to every tree's index when seeding its shape (chunked orchards).",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        default=False,
        help="Print detailed per-tree and placement info",
    )
    args, _ = parser.parse_known_args(script_args)
    return args


# A tree's shape is seeded by its index alone. An orchard generated in chunks
# (scripts/export_isaac_orchard.py) offsets the index per chunk, so chunk k
# grows the trees a whole orchard would have at those positions.
TREE_SHAPE_OFFSET = 0

# --tree-dr: each tree draws a gnarl factor g in [0, 1] and is pushed from the
# pruned-spindle defaults towards an older, rougher tree: thicker trunk and
# scaffolds, thicker twigs, a fourth branch level with more and shorter spurs,
# and more crooked wood. The error analysis found most synthetic-only false
# detections on bark, branch forks and twigs against the sky, and the default
# trees are thin and smooth next to the real Elstar spindles.
TREE_DR = False

ORCHARD_LAYOUT = {
    "rows": 2,
    "trees_per_row": 2,
    "row_spacing": 3500.0,  # 3.5 m
    "tree_spacing": 1000.0,  # 1 m
    "position_jitter": 100.0,
    "rotation_jitter": 15.0,
}


def clear_scene():
    """Remove all objects from the scene."""
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete()


def random_in_range(range_tuple):
    """Return a random float from a (min, max) tuple."""
    return random.uniform(range_tuple[0], range_tuple[1])


def random_tree_params(seed_base):
    """Return randomized Sapling parameters for a pruned apple tree.

    Sapling requires all array parameters to have exactly 4 elements regardless
    of the levels count; unused levels are padded with neutral defaults.
    """
    random.seed(seed_base)

    g = random.random() if TREE_DR else 0.0
    levels = 4 if g > 0.4 else random.choice(TREE_PARAMS["levels"])

    branches = [
        0,
        random.randint(*TREE_PARAMS["branches_l1"]),
        random.randint(*TREE_PARAMS["branches_l2"]) if levels >= 3 else 0,
        random.randint(TREE_PARAMS["branches_l3"][0], TREE_PARAMS["branches_l3"][1] + round(7 * g))
        if levels >= 4 else 0,
    ]

    down_angle = [
        0,
        random_in_range(TREE_PARAMS["downAngle_l1"]),
        random_in_range(TREE_PARAMS["downAngle_l2"]) if levels >= 3 else 45,
        random_in_range(TREE_PARAMS["downAngle_l3"]) if levels >= 4 else 45,
    ]

    down_angle_v = [
        0,
        random_in_range(TREE_PARAMS["downAngleV_l1"]),
        random_in_range(TREE_PARAMS["downAngleV_l2"]) if levels >= 3 else 10,
        random_in_range(TREE_PARAMS["downAngleV_l3"]) if levels >= 4 else 10,
    ]

    rotate = [
        random_in_range(TREE_PARAMS["rotate_l0"]),
        random_in_range(TREE_PARAMS["rotate_l1"]),
        random_in_range(TREE_PARAMS["rotate_l2"]) if levels >= 3 else 140,
        random_in_range(TREE_PARAMS["rotate_l3"]) if levels >= 4 else 77,
    ]

    curve = [
        random_in_range(TREE_PARAMS["curve_l0"]),
        random_in_range(TREE_PARAMS["curve_l1"]),
        random_in_range(TREE_PARAMS["curve_l2"]) if levels >= 3 else 0,
        random_in_range(TREE_PARAMS["curve_l3"]) if levels >= 4 else 0,
    ]

    curve_v = [
        random_in_range(TREE_PARAMS["curveV_l0"]),
        random_in_range(TREE_PARAMS["curveV_l1"]),
        random_in_range(TREE_PARAMS["curveV_l2"]) if levels >= 3 else 0,
        random_in_range(TREE_PARAMS["curveV_l3"]) if levels >= 4 else 0,
    ]

    curve_back = [
        random_in_range(TREE_PARAMS["curveBack_l0"]),
        random_in_range(TREE_PARAMS["curveBack_l1"]),
        random_in_range(TREE_PARAMS["curveBack_l2"]) if levels >= 3 else 0,
        random_in_range(TREE_PARAMS["curveBack_l3"]) if levels >= 4 else 0,
    ]

    length = [
        random_in_range(TREE_PARAMS["length_l0"]),
        random_in_range(TREE_PARAMS["length_l1"]),
        random_in_range(TREE_PARAMS["length_l2"]) if levels >= 3 else 0.3,
        random_in_range(TREE_PARAMS["length_l3"]) if levels >= 4 else 0.3,
    ]

    length_v = [
        0,
        random_in_range(TREE_PARAMS["lengthV_l1"]),
        random_in_range(TREE_PARAMS["lengthV_l2"]) if levels >= 3 else 0,
        random_in_range(TREE_PARAMS["lengthV_l3"]) if levels >= 4 else 0,
    ]

    params = {
        "bevel": True,
        "prune": False,
        "showLeaves": True,
        "leafShape": "rect",
        "scale": random_in_range(TREE_PARAMS["scale"]),
        "scaleV": random_in_range(TREE_PARAMS["scaleV"]),
        "shape": TREE_PARAMS["shape"],
        "branchDist": TREE_PARAMS["branchDist"],
        "levels": levels,
        "branches": branches,
        "downAngle": down_angle,
        "downAngleV": down_angle_v,
        "rotate": rotate,
        "curve": curve,
        "curveV": curve_v,
        "curveBack": curve_back,
        "curveRes": [
            random.randint(*TREE_PARAMS["curveRes"]),
            random.randint(*TREE_PARAMS["curveRes"]),
            random.randint(*TREE_PARAMS["curveRes"]),
            random.randint(*TREE_PARAMS["curveRes"]),
        ],
        "length": length,
        "lengthV": length_v,
        "ratio": random_in_range(TREE_PARAMS["ratio"]),
        "ratioPower": random_in_range(TREE_PARAMS["ratioPower"]),
        "scale0": random_in_range(TREE_PARAMS["scale0"]),
        "scaleV0": random_in_range(TREE_PARAMS["scaleV0"]),
        "taper": [
            1.0,
            random_in_range(TREE_PARAMS["taper_l1"]),
            random_in_range(TREE_PARAMS["taper_l2"]),
            random_in_range(TREE_PARAMS["taper_l3"]),
        ],
        "radiusTweak": [
            1.0,
            1.0,
            random_in_range(TREE_PARAMS["radiusTweak_l2"]),
            random_in_range(TREE_PARAMS["radiusTweak_l3"]),
        ],
        "closeTip": True,
        "minRadius": random_in_range(TREE_PARAMS["minRadius"]),
        "baseSize": 0.2,  # branches start at 20% height (~50cm for a 2.5m tree)
        "leafScale": random_in_range(TREE_PARAMS["leafScale"]),
        "leafScaleX": random_in_range(TREE_PARAMS["leafScaleX"]),
        "leafScaleT": 0.2,
        "leafScaleV": random_in_range((0.15, 0.25)),
        "leaves": random.randint(*TREE_PARAMS["leaves"]),
        "bend": random_in_range(TREE_PARAMS["bend"]),
        "seed": seed_base,
    }
    if g:
        params["ratio"] *= 1 + 0.6 * g
        params["ratioPower"] -= 0.3 * g
        params["radiusTweak"][2] += (1.0 - params["radiusTweak"][2]) * g
        params["radiusTweak"][3] += (0.6 - params["radiusTweak"][3]) * g
        params["curveV"] = [v * (1 + 0.8 * g) for v in params["curveV"][:3]] + params["curveV"][3:]
        params["length"][3] *= 1 - 0.4 * g
        params["minRadius"] += 1.5 * g
        print(f"  Tree DR: gnarl {g:.2f}")
    return params


def get_tree_position(row, col):
    """Return a jittered world position for a tree at the given grid coordinates."""
    x = col * ORCHARD_LAYOUT["tree_spacing"]
    y = row * ORCHARD_LAYOUT["row_spacing"]

    x += random.uniform(
        -ORCHARD_LAYOUT["position_jitter"],
        ORCHARD_LAYOUT["position_jitter"],
    )
    y += random.uniform(
        -ORCHARD_LAYOUT["position_jitter"],
        ORCHARD_LAYOUT["position_jitter"],
    )

    return Vector((x, y, 0.0))


def get_tree_rotation():
    """Return a randomized Z-axis rotation as an Euler."""
    z_rotation = random.uniform(
        -ORCHARD_LAYOUT["rotation_jitter"],
        ORCHARD_LAYOUT["rotation_jitter"],
    )
    return Euler((0, 0, z_rotation * 3.14159 / 180.0), "XYZ")


def generate_single_tree(
    tree_id: int,
    position: "Vector",
    library: "FlowerLibrary",
    target_clusters: int | None = None,
    *,
    pink_level: str | None = None,
    verbose: bool = False,
):
    """Generate, convert, and place flowers on a single tree.

    Returns:
        tuple: (tree_object, flower_objects, pink_level)
    """
    n_trees = ORCHARD_LAYOUT["rows"] * ORCHARD_LAYOUT["trees_per_row"]
    if verbose:
        print(f"\n{'=' * 70}")
        print(f"GENERATING TREE {tree_id + 1}/{n_trees}")
        print(f"{'=' * 70}")

    tree_params = random_tree_params(seed_base=1000 + (TREE_SHAPE_OFFSET + tree_id) * 100)

    if verbose:
        px, py, pz = position.x, position.y, position.z
        print(f"  Position: ({px:.0f}, {py:.0f}, {pz:.0f}) mm")
        scale = tree_params["scale"]
        print(f"  Height: {scale:.0f} mm ({scale / 1000:.1f} m)")
        print(
            f"  Levels: {tree_params['levels']}, Branches: {tree_params['branches']}"
        )
        leaves = tree_params["leaves"]
        leaf_scale = tree_params["leafScale"]
        print(f"  Leaves: {leaves} per branch, scale: {leaf_scale:.1f}")

    bpy.ops.object.select_all(action="DESELECT")
    bpy.ops.curve.tree_add(**tree_params)

    tree = bpy.context.active_object

    if not tree or tree.type != "CURVE":
        curves = sorted(
            [obj for obj in bpy.data.objects if obj.type == "CURVE"],
            key=lambda x: x.name,
        )
        tree = curves[-1] if curves else None

    if not tree:
        raise RuntimeError(f"Failed to create tree {tree_id}")

    tree.name = f"AppleTree_{tree_id:02d}"

    bpy.ops.object.select_all(action="DESELECT")
    tree.select_set(True)
    bpy.context.view_layer.objects.active = tree
    bpy.ops.object.convert(target="MESH")

    # Position and rotate AFTER mesh conversion so transforms apply correctly.
    tree.location = position
    tree.rotation_euler = get_tree_rotation()

    if verbose:
        px, py, pz = position.x, position.y, position.z
        loc = f"({px:.0f}, {py:.0f}, {pz:.0f})"
        print(f"  ✓ Tree created: {tree.name} at {loc}")

    if target_clusters is None:
        target_clusters = random.randint(*FLOWER_PARAMS["target_clusters"])
    cluster_size_min = FLOWER_PARAMS["cluster_size_min"]
    cluster_size_max = FLOWER_PARAMS["cluster_size_max"]

    if verbose:
        print(
            f"  Flower clusters: {target_clusters}, size: {cluster_size_min}-{cluster_size_max}"
        )

    flowers = place_flowers_on_tree(
        tree,
        library,
        target_clusters=target_clusters,
        cluster_size_range=(cluster_size_min, cluster_size_max),
        verbose=verbose,
    )

    if pink_level is None:
        pink_level = random.choice(PINK_LEVELS)
    if verbose:
        print(f"  Pink level: {pink_level}")

    return tree, flowers, pink_level


def _print_orchard_header() -> None:
    print("\n" + "=" * 70)
    print("APPLE ORCHARD GENERATION")
    print("=" * 70)
    rows = ORCHARD_LAYOUT["rows"]
    tpr = ORCHARD_LAYOUT["trees_per_row"]
    print(f"Layout: {rows} rows x {tpr} trees")
    print(f"Tree spacing: {ORCHARD_LAYOUT['tree_spacing'] / 1000:.1f}m")
    print(f"Row spacing: {ORCHARD_LAYOUT['row_spacing'] / 1000:.1f}m")
    print("=" * 70)


def _print_orchard_stats(all_trees: list, all_flowers: list) -> None:
    print("\n" + "=" * 70)
    print("ORCHARD STATISTICS")
    print("=" * 70)
    total_flowers = len(all_flowers)
    total_verts = sum(len(t.data.vertices) for t, _ in all_trees)
    total_faces = sum(len(t.data.polygons) for t, _ in all_trees)
    pink_counts: dict[str, int] = {}
    for _, pl in all_trees:
        pink_counts[pl] = pink_counts.get(pl, 0) + 1
    print(f"\nTrees: {len(all_trees)}")
    print("  Pink distribution:")
    for level in PINK_LEVELS:
        print(f"    - {level:8s}: {pink_counts.get(level, 0):2d} trees")
    print(f"\nFlowers: {total_flowers}")
    print(f"  Avg per tree: {total_flowers / len(all_trees):.1f}")
    verts_str = f"{total_verts:,}"
    faces_str = f"{total_faces:,}"
    print(f"\nGeometry: {verts_str} vertices, {faces_str} faces")
    print("=" * 70)


def generate_orchard(
    clusters_per_tree: list[int] | None = None,
    *,
    pink_level: str | None = None,
    verbose: bool = False,
    num_variants: int = 35,
    artist_flowers: bool = False,
    artist_library: str | None = None,
    seed: int = 42,
):
    """Generate the full orchard and return all tree and flower objects.

    Args:
        clusters_per_tree: Exact flower-cluster count for each tree in row-major
            order.  If None, each tree draws randomly from FLOWER_PARAMS range.
        pink_level: Fix petal color for all trees. None = random per tree.
        verbose: Print detailed per-tree and placement info.
    """
    n_trees = ORCHARD_LAYOUT["rows"] * ORCHARD_LAYOUT["trees_per_row"]

    if verbose:
        _print_orchard_header()

    print(f"Generating orchard: {n_trees} trees")
    print("[1/3] Clearing scene")
    clear_scene()

    if verbose:
        print("[2/3] Generating flower library...")
    else:
        print("[2/3] Generating flower library...", end="", flush=True)
    if artist_flowers:
        from src.artist_flower_library import ArtistFlowerLibrary

        library = ArtistFlowerLibrary(library_path=artist_library, seed=seed)
    else:
        library = FlowerLibrary()
    library.generate(num_variants=num_variants, verbose=verbose)
    if not verbose:
        total_v = sum(len(v) for v in library.variants_by_stage.values())
        print(f" {total_v} variants")
    else:
        print("  ✓ Library generated:")
        for stage, variants in library.variants_by_stage.items():
            print(f"    - {stage:15s}: {len(variants):2d} variants")

    print(f"[3/3] Generating {n_trees} trees")

    all_trees: list = []
    all_flowers: list = []
    tree_id = 0

    for row in range(ORCHARD_LAYOUT["rows"]):
        for col in range(ORCHARD_LAYOUT["trees_per_row"]):
            position = get_tree_position(row, col)
            n_clusters = (
                clusters_per_tree[tree_id]
                if clusters_per_tree is not None
                else None
            )
            tree, flowers, pink_level = generate_single_tree(
                tree_id,
                position,
                library,
                target_clusters=n_clusters,
                pink_level=pink_level,
                verbose=verbose,
            )

            if verbose:
                print(f"  Applying materials (pink level: {pink_level})...")
            assign_materials_to_tree(
                tree, flowers, petal_pink_level=pink_level,
            )

            cluster_str = f"{n_clusters} clusters → " if n_clusters else ""
            print(
                f"  Tree {tree_id + 1}/{n_trees}: "
                f"{cluster_str}{len(flowers)} flowers [pink={pink_level}]",
            )

            all_trees.append((tree, pink_level))
            all_flowers.extend(flowers)
            tree_id += 1

    if verbose:
        _print_orchard_stats(all_trees, all_flowers)

    return all_trees, all_flowers


if __name__ == "__main__":
    _args = _parse_args()
    random.seed(_args.seed)

    TREE_SHAPE_OFFSET = _args.tree_shape_offset
    TREE_DR = _args.tree_dr
    if _args.rows is not None:
        ORCHARD_LAYOUT["rows"] = _args.rows
    if _args.cols is not None:
        ORCHARD_LAYOUT["trees_per_row"] = _args.cols
    if _args.leaves is not None:
        # Overridden here rather than inside random_tree_params, which is
        # importable and must not depend on an argument parser having run.
        TREE_PARAMS["leaves"] = tuple(_args.leaves)
    if _args.secondary_bud_weight is not None:
        from src.cluster_generator import set_secondary_bud_weight

        set_secondary_bud_weight(_args.secondary_bud_weight)
        print(f"Secondary flower bud weight: {_args.secondary_bud_weight:.2f}")

    trees, flowers = generate_orchard(
        clusters_per_tree=_args.clusters,
        pink_level=_args.pink_level,
        verbose=_args.verbose,
        num_variants=_args.variants,
        artist_flowers=_args.artist_flowers,
        artist_library=_args.artist_library,
        seed=_args.seed,
    )

    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type == "VIEW_3D":
                for space in area.spaces:
                    if space.type == "VIEW_3D":
                        space.clip_end = 20000
                        space.shading.type = "MATERIAL"

    # Uncompressed for compatibility with Blender 4.2.1.
    output_file = (
        Path(_args.output) if _args.output else project_root / "orchard.blend"
    )
    bpy.ops.wm.save_as_mainfile(filepath=str(output_file), compress=False)
    print(f"Saved: {output_file.name}")
