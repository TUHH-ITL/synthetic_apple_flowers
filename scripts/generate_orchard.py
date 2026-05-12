"""Generate a randomized apple tree orchard using Blender's Sapling addon."""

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
    Path.home() / ".config" / "blender" / blender_version / "extensions" / "user_default" / "sapling_tree_gen",
    # Traditional addon location
    blender_dir / blender_version / "scripts" / "addons" / "add_curve_sapling",
    # User scripts addon location
    Path.home() / ".config" / "blender" / blender_version / "scripts" / "addons" / "add_curve_sapling",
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
        addon_utils.enable("sapling_tree_gen", default_set=True, persistent=True)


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
    "ratio": (0.018, 0.022),  # base radius ratio giving ~5-6cm trunk diameter at 1m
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
    "leafScale": (36.0, 38.0),
    "leafScaleX": (0.6, 0.7),
    "leaves": (8, 12),
    "bend": (2, 4),
}

FLOWER_PARAMS = {
    "target_clusters": (15, 100),  # reduced upper bound to limit memory usage
    "cluster_size_min": 3,
    "cluster_size_max": 7,
}

PINK_LEVELS = ["white", "light", "medium", "heavy"]

ORCHARD_LAYOUT = {
    "rows": 2,
    "trees_per_row": 2,
    "row_spacing": 4000.0,   # 4m between rows (robot navigation clearance)
    "tree_spacing": 1000.0,  # 1m between trees in a row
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

    levels = random.choice(TREE_PARAMS["levels"])

    branches = [
        0,
        random.randint(*TREE_PARAMS["branches_l1"]),
        random.randint(*TREE_PARAMS["branches_l2"]) if levels >= 3 else 0,
        random.randint(*TREE_PARAMS["branches_l3"]) if levels >= 4 else 0,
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

    return {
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


def get_tree_position(row, col):
    """Return a jittered world position for a tree at the given grid coordinates."""
    x = col * ORCHARD_LAYOUT["tree_spacing"]
    y = row * ORCHARD_LAYOUT["row_spacing"]

    x += random.uniform(-ORCHARD_LAYOUT["position_jitter"], ORCHARD_LAYOUT["position_jitter"])
    y += random.uniform(-ORCHARD_LAYOUT["position_jitter"], ORCHARD_LAYOUT["position_jitter"])

    return Vector((x, y, 0.0))


def get_tree_rotation():
    """Return a randomized Z-axis rotation as an Euler."""
    z_rotation = random.uniform(
        -ORCHARD_LAYOUT["rotation_jitter"],
        ORCHARD_LAYOUT["rotation_jitter"],
    )
    return Euler((0, 0, z_rotation * 3.14159 / 180.0), "XYZ")


def generate_single_tree(tree_id, position, library):
    """Generate, convert, and place flowers on a single tree.

    Returns:
        tuple: (tree_object, flower_objects, pink_level)
    """
    print(f"\n{'=' * 70}")
    print(f"GENERATING TREE {tree_id + 1}/{ORCHARD_LAYOUT['rows'] * ORCHARD_LAYOUT['trees_per_row']}")
    print(f"{'=' * 70}")

    tree_params = random_tree_params(seed_base=1000 + tree_id * 100)

    print(f"  Position: ({position.x:.0f}, {position.y:.0f}, {position.z:.0f}) mm")
    print(f"  Height: {tree_params['scale']:.0f} mm ({tree_params['scale'] / 1000:.1f} m)")
    print(f"  Levels: {tree_params['levels']}, Branches: {tree_params['branches']}")
    print(f"  Leaves: {tree_params['leaves']} per branch, scale: {tree_params['leafScale']:.1f}")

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

    print(f"  ✓ Tree created: {tree.name} at ({position.x:.0f}, {position.y:.0f}, {position.z:.0f})")

    target_clusters = random.randint(*FLOWER_PARAMS["target_clusters"])
    cluster_size_min = FLOWER_PARAMS["cluster_size_min"]
    cluster_size_max = FLOWER_PARAMS["cluster_size_max"]

    print(f"  Flower clusters: {target_clusters}, size: {cluster_size_min}-{cluster_size_max}")

    flowers = place_flowers_on_tree(
        tree,
        library,
        target_clusters=target_clusters,
        cluster_size_range=(cluster_size_min, cluster_size_max),
    )

    pink_level = random.choice(PINK_LEVELS)
    print(f"  Pink level: {pink_level}")

    return tree, flowers, pink_level


def generate_orchard():
    """Generate the full orchard and return all tree and flower objects."""
    print("\n" + "=" * 70)
    print("APPLE ORCHARD GENERATION")
    print("=" * 70)
    print(f"Layout: {ORCHARD_LAYOUT['rows']} rows × {ORCHARD_LAYOUT['trees_per_row']} trees")
    print(f"Tree spacing: {ORCHARD_LAYOUT['tree_spacing'] / 1000:.1f}m")
    print(f"Row spacing: {ORCHARD_LAYOUT['row_spacing'] / 1000:.1f}m")
    print("=" * 70)

    print("\n[1/4] Clearing scene...")
    clear_scene()

    print("\n[2/4] Generating flower library...")
    library = FlowerLibrary()
    library.generate(num_variants=35)

    print("  ✓ Library generated:")
    for stage, variants in library.variants_by_stage.items():
        print(f"    - {stage:15s}: {len(variants):2d} variants")

    print(f"\n[3/4] Generating {ORCHARD_LAYOUT['rows'] * ORCHARD_LAYOUT['trees_per_row']} trees...")

    all_trees = []
    all_flowers = []
    tree_id = 0

    for row in range(ORCHARD_LAYOUT["rows"]):
        for col in range(ORCHARD_LAYOUT["trees_per_row"]):
            position = get_tree_position(row, col)

            tree, flowers, pink_level = generate_single_tree(tree_id, position, library)

            print(f"  Applying materials (pink level: {pink_level})...")
            assign_materials_to_tree(tree, flowers, petal_pink_level=pink_level)

            all_trees.append((tree, pink_level))
            all_flowers.extend(flowers)

            tree_id += 1

    print("\n[4/4] Orchard generation complete!")
    print("\n" + "=" * 70)
    print("ORCHARD STATISTICS")
    print("=" * 70)

    total_flowers = len(all_flowers)
    total_vertices = sum(len(tree.data.vertices) for tree, _ in all_trees)
    total_faces = sum(len(tree.data.polygons) for tree, _ in all_trees)

    pink_counts = {}
    for _, pink_level in all_trees:
        pink_counts[pink_level] = pink_counts.get(pink_level, 0) + 1

    print(f"\nTrees: {len(all_trees)}")
    print("  Pink distribution:")
    for level in PINK_LEVELS:
        count = pink_counts.get(level, 0)
        print(f"    - {level:8s}: {count:2d} trees")

    print(f"\nFlowers: {total_flowers}")
    print(f"  Avg per tree: {total_flowers / len(all_trees):.1f}")

    print("\nGeometry:")
    print(f"  Total vertices: {total_vertices:,}")
    print(f"  Total faces: {total_faces:,}")

    print("\n" + "=" * 70)

    return all_trees, all_flowers


if __name__ == "__main__":
    random.seed(42)

    trees, flowers = generate_orchard()

    print("\n✓ Orchard generation complete!")
    print(f"  Generated {len(trees)} trees with {len(flowers)} flowers")

    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type == "VIEW_3D":
                for space in area.spaces:
                    if space.type == "VIEW_3D":
                        space.clip_end = 20000
                        space.shading.type = "MATERIAL"
    print("  ✓ Viewport: clip_end=20000, shading=Material Preview")

    # Uncompressed for compatibility with Blender 4.2.1.
    output_file = project_root / "two_by_two_orchard.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(output_file), compress=False)
    print(f'Info: Saved as "{output_file.name}"')
    print(f"\n✓ Saved to: {output_file}")
