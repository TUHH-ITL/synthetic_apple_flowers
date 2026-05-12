"""Generate a demonstration apple tree orchard with specific variations.

Creates 1 row of 4 trees with specific flower counts and colors:
- Tree 1: Many flowers (~1000), white
- Tree 2: Medium flowers (~300), heavy pink
- Tree 3: Medium flowers (~500), light pink
- Tree 4: Few flowers (~50), medium pink
"""

import random
import sys
from pathlib import Path

import addon_utils
import bpy
from mathutils import Euler, Vector

# Add package to Python path.
# bpy.data.filepath is empty when running with --background, so fall back to __file__.
if bpy.data.filepath:
    project_root = Path(bpy.data.filepath).parent
else:
    project_root = Path(__file__).resolve().parent.parent

if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src import FlowerLibrary, assign_materials_to_tree, place_flowers_on_tree

# Add Sapling addon path.
sapling_path = (
    Path.home()
    / "blender"
    / "blender-4.2.1-linux-x64"
    / "4.2"
    / "scripts"
    / "addons"
    / "add_curve_sapling"
)
if str(sapling_path) not in sys.path:
    sys.path.insert(0, str(sapling_path.parent))

try:
    import add_curve_sapling

    try:
        add_curve_sapling.register()
        print("Sapling addon registered")
    except Exception as reg_error:
        if hasattr(bpy.ops.curve, "tree_add"):
            print("Sapling addon already registered")
        else:
            raise reg_error
except Exception as e:
    print(f"Sapling import/register failed: {e}")
    print("  Trying standard addon enable...")
    addon_utils.enable("add_curve_sapling", default_set=True, persistent=True)


DEMO_TREES = [
    {"flower_clusters": 150, "cluster_size": (5, 7), "pink_level": "white"},
    {"flower_clusters": 50,  "cluster_size": (4, 6), "pink_level": "heavy"},
    {"flower_clusters": 80,  "cluster_size": (4, 7), "pink_level": "light"},
    {"flower_clusters": 10,  "cluster_size": (3, 5), "pink_level": "medium"},
]

TREE_PARAMS = {
    "scale": (2000.0, 3000.0),
    "scaleV": (0.15, 0.25),
    "levels": [3, 4],
    "branches_l0": (0, 0),
    "branches_l1": (25, 35),
    "branches_l2": (8, 12),
    "branches_l3": (3, 7),
    "downAngle_l1": (50, 70),
    "downAngle_l2": (40, 50),
    "downAngle_l3": (40, 50),
    "rotate_l0": (130, 150),
    "rotate_l1": (130, 150),
    "rotate_l2": (130, 150),
    "rotate_l3": (70, 90),
    "leafScale": (35.0, 40.6),
    "leafScaleX": (0.85, 0.95),
    "leaves": (18, 22),
    "bend": (0.2, 0.4),
}

ORCHARD_LAYOUT = {
    "rows": 1,
    "trees_per_row": 4,
    "row_spacing": 4000.0,
    "tree_spacing": 1000.0,
    "position_jitter": 50.0,
    "rotation_jitter": 10.0,
}


def clear_scene():
    """Remove all objects from the scene."""
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete()


def random_in_range(range_tuple):
    """Get random value from a (min, max) tuple."""
    return random.uniform(range_tuple[0], range_tuple[1])


def random_tree_params(seed_base):
    """Generate randomized Sapling tree parameters.

    Args:
        seed_base: Base seed for reproducibility

    Returns:
        dict: Sapling tree generation parameters
    """
    random.seed(seed_base)

    levels = random.choice(TREE_PARAMS["levels"])

    # Sapling requires arrays of exactly 4 items regardless of levels.
    branches = [
        0,
        random.randint(*TREE_PARAMS["branches_l1"]),
        random.randint(*TREE_PARAMS["branches_l2"]) if levels >= 3 else 0,
        random.randint(*TREE_PARAMS["branches_l3"]) if levels >= 4 else 0,
    ]

    downAngle = [
        0,
        random_in_range(TREE_PARAMS["downAngle_l1"]),
        random_in_range(TREE_PARAMS["downAngle_l2"]) if levels >= 3 else 45,
        random_in_range(TREE_PARAMS["downAngle_l3"]) if levels >= 4 else 45,
    ]

    rotate = [
        random_in_range(TREE_PARAMS["rotate_l0"]),
        random_in_range(TREE_PARAMS["rotate_l1"]),
        random_in_range(TREE_PARAMS["rotate_l2"]) if levels >= 3 else 140,
        random_in_range(TREE_PARAMS["rotate_l3"]) if levels >= 4 else 77,
    ]

    return {
        "bevel": True,
        "prune": False,
        "showLeaves": True,
        "leafShape": "rect",
        "scale": random_in_range(TREE_PARAMS["scale"]),
        "scaleV": random_in_range(TREE_PARAMS["scaleV"]),
        "levels": levels,
        "branches": branches,
        "downAngle": downAngle,
        "rotate": rotate,
        "baseSize": 0.10,
        "leafScale": random_in_range(TREE_PARAMS["leafScale"]),
        "leafScaleX": random_in_range(TREE_PARAMS["leafScaleX"]),
        "leafScaleT": 0.2,
        "leafScaleV": random_in_range((0.15, 0.25)),
        "leaves": random.randint(*TREE_PARAMS["leaves"]),
        "bend": random_in_range(TREE_PARAMS["bend"]),
        "seed": seed_base,
    }


def get_tree_position(row, col):
    """Calculate tree position in orchard grid with randomization.

    Args:
        row: Row index
        col: Column index

    Returns:
        Vector: (x, y, z) position in millimeters
    """
    x = col * ORCHARD_LAYOUT["tree_spacing"]
    y = row * ORCHARD_LAYOUT["row_spacing"]

    x += random.uniform(-ORCHARD_LAYOUT["position_jitter"], ORCHARD_LAYOUT["position_jitter"])
    y += random.uniform(-ORCHARD_LAYOUT["position_jitter"], ORCHARD_LAYOUT["position_jitter"])

    return Vector((x, y, 0.0))


def get_tree_rotation():
    """Return a randomized Z-axis tree rotation."""
    z_rotation = random.uniform(
        -ORCHARD_LAYOUT["rotation_jitter"],
        ORCHARD_LAYOUT["rotation_jitter"],
    )
    return Euler((0, 0, z_rotation * 3.14159 / 180.0), "XYZ")


def generate_single_tree(tree_id, position, library, demo_config):
    """Generate a single tree with specific demonstration parameters.

    Args:
        tree_id: Unique tree identifier
        position: Vector position for the tree
        library: Flower library to use
        demo_config: Dict with flower_clusters, cluster_size, pink_level

    Returns:
        tuple: (tree_object, flower_objects, pink_level)
    """
    print(f"\n{'=' * 70}")
    print(f"GENERATING TREE {tree_id + 1}/4")
    print(f"{'=' * 70}")

    tree_params = random_tree_params(seed_base=2000 + tree_id * 100)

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

    tree.location = position
    tree.rotation_euler = get_tree_rotation()

    print(f"  Tree created: {tree.name} at ({position.x:.0f}, {position.y:.0f}, {position.z:.0f})")

    target_clusters = demo_config["flower_clusters"]
    cluster_size_min, cluster_size_max = demo_config["cluster_size"]
    pink_level = demo_config["pink_level"]

    print(f"  Flower clusters: {target_clusters}, size: {cluster_size_min}-{cluster_size_max}")
    print(f"  Pink level: {pink_level}")

    flowers = place_flowers_on_tree(
        tree,
        library,
        target_clusters=target_clusters,
        cluster_size_range=(cluster_size_min, cluster_size_max),
    )

    return tree, flowers, pink_level


def generate_demo_orchard():
    """Generate demonstration orchard with 1 row of 4 trees."""
    print("\n" + "=" * 70)
    print("DEMONSTRATION APPLE ORCHARD GENERATION")
    print("=" * 70)
    print(f"Layout: {ORCHARD_LAYOUT['rows']} row x {ORCHARD_LAYOUT['trees_per_row']} trees")
    print(f"Tree spacing: {ORCHARD_LAYOUT['tree_spacing'] / 1000:.1f}m")
    print("=" * 70)

    print("\n[1/4] Clearing scene...")
    clear_scene()

    print("\n[2/4] Generating flower library...")
    library = FlowerLibrary()
    library.generate(num_variants=35)

    print("  Library generated:")
    for stage, variants in library.variants_by_stage.items():
        print(f"    - {stage:15s}: {len(variants):2d} variants")

    print(f"\n[3/4] Generating {len(DEMO_TREES)} trees...")

    all_trees = []
    all_flowers = []

    for tree_id in range(len(DEMO_TREES)):
        position = get_tree_position(row=0, col=tree_id)
        demo_config = DEMO_TREES[tree_id]

        tree, flowers, pink_level = generate_single_tree(
            tree_id, position, library, demo_config,
        )

        print(f"  Applying materials (pink level: {pink_level})...")
        assign_materials_to_tree(tree, flowers, petal_pink_level=pink_level)

        all_trees.append((tree, pink_level))
        all_flowers.extend(flowers)

    print("\n[4/4] Demo orchard generation complete!")
    print("\n" + "=" * 70)
    print("DEMO ORCHARD STATISTICS")
    print("=" * 70)

    total_flowers = len(all_flowers)
    total_vertices = sum(len(tree.data.vertices) for tree, _ in all_trees)
    total_faces = sum(len(tree.data.polygons) for tree, _ in all_trees)

    print(f"\nTrees: {len(all_trees)}")
    for i, (tree, pink_level) in enumerate(all_trees):
        config = DEMO_TREES[i]
        print(f"  Tree {i + 1}: {config['flower_clusters']} clusters, {pink_level} pink")

    print(f"\nFlowers: {total_flowers}")
    print(f"  Avg per tree: {total_flowers / len(all_trees):.1f}")

    print("\nGeometry:")
    print(f"  Total vertices: {total_vertices:,}")
    print(f"  Total faces: {total_faces:,}")

    print("\n" + "=" * 70)

    return all_trees, all_flowers


if __name__ == "__main__":
    random.seed(42)

    trees, flowers = generate_demo_orchard()

    print("\nDemo orchard generation complete!")
    print(f"  Generated {len(trees)} trees with {len(flowers)} flowers")

    output_file = project_root / "demo_orchard.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(output_file), compress=False)
    print(f'Info: Saved as "{output_file.name}"')
    print(f"\nSaved to: {output_file}")
