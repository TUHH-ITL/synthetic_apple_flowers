"""Generate a realistic apple tree orchard with domain randomization

Creates 3 rows of 5 trees (15 total) with realistic variations in:
- Tree structure (size, branching, shape)
- Flower clusters (count, size, distribution)
- Bloom progression (mixed stages per tree, but king bloom leads)
- Petal color (one pink level per tree - species specific)
- Spatial layout with realistic spacing
"""

import random
import sys
from pathlib import Path

import bpy

# Add package to Python path BEFORE importing from src
# When running with --background, bpy.data.filepath is empty, so use __file__ instead
if bpy.data.filepath:
    project_root = Path(bpy.data.filepath).parent
else:
    project_root = Path(__file__).resolve().parent.parent

if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

# Enable Sapling addon (required for tree generation)
import addon_utils
from mathutils import Euler, Vector
from src import FlowerLibrary, assign_materials_to_tree, place_flowers_on_tree

# Add Sapling addon path - check multiple locations
blender_dir = Path(bpy.app.binary_path).parent
blender_version = f"{bpy.app.version[0]}.{bpy.app.version[1]}"

# Possible addon locations
sapling_paths = [
    # User extensions (Blender 4.x extensions system)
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

# Try to import and register Sapling manually
try:
    # Try the new extension name first (sapling_tree_gen)
    try:
        import sapling_tree_gen

        sapling_tree_gen.register()
        print("✓ Sapling Tree Gen addon registered")
    except ImportError:
        # Fall back to old addon name
        import add_curve_sapling

        add_curve_sapling.register()
        print("✓ Sapling addon registered")
except Exception as e:
    # May already be registered, check if operator is available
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


# ============================================================================
# DOMAIN RANDOMIZATION PARAMETERS
# ============================================================================

# Tree structure randomization ranges
TREE_PARAMS = {
    "scale": (2000.0, 3000.0),  # Tree height: 2.0-3.0m (1 BU = 1mm)
    "scaleV": (0.17, 0.2),  # Height variation between trees
    # Tree shape: '3' = Cylindrical (uniform branch length top to bottom)
    # This ensures primary branches are roughly same length throughout tree height
    "shape": "3",  # Cylindrical shape for uniform branch distribution
    "branchDist": 1.0,  # Uniform branch spacing (1.0 = even distribution)
    "levels": [3, 4],  # Branch hierarchy levels
    "branches_l0": (0, 0),  # Trunk
    "branches_l1": (25, 35),  # Primary branches
    "branches_l2": (8, 12),  # Secondary branches
    "branches_l3": (3, 7),  # Tertiary branches
    # Branch angles: 80-120° from trunk (90° = horizontal, >90° = drooping)
    "downAngle_l1": (
        80,
        120,
    ),  # Primary branches extend nearly horizontal to slightly down
    "downAngle_l2": (60, 90),  # Secondary branch angle
    "downAngle_l3": (50, 80),  # Tertiary branch angle
    "downAngleV_l1": (10, 20),  # Variation in primary branch angle
    "downAngleV_l2": (10, 15),  # Variation in secondary branch angle
    "downAngleV_l3": (10, 15),  # Variation in tertiary branch angle
    "rotate_l0": (130, 150),  # Trunk rotation
    "rotate_l1": (130, 150),  # Primary rotation
    "rotate_l2": (130, 150),  # Secondary rotation
    "rotate_l3": (70, 90),  # Tertiary rotation
    # Branch curvature for crooked/curvy appearance (pruned apple trees)
    # High curveV + high curveRes = multiple random direction changes (true crookedness)
    "curve_l0": (15, 30),  # Trunk base curvature (degrees)
    "curve_l1": (20, 40),  # Primary branch base curvature
    "curve_l2": (15, 30),  # Secondary branch base curvature
    "curve_l3": (10, 20),  # Tertiary branch base curvature
    # curveV is KEY for crookedness - random variation applied at EACH segment
    # High values = multiple ups and downs along each branch
    "curveV_l0": (60, 100),  # Trunk - high variation for multiple bends
    "curveV_l1": (80, 140),  # Primary branches - very crooked
    "curveV_l2": (50, 150),  # Secondary branches
    "curveV_l3": (50, 150),  # Tertiary branches
    # Back curvature adds additional direction change at branch midpoint
    "curveBack_l0": (-40, -20),  # Trunk bends back
    "curveBack_l1": (-60, -30),  # Primary branches bend back
    "curveBack_l2": (-40, -20),  # Secondary branches
    "curveBack_l3": (-25, -10),  # Tertiary branches
    # HIGH curve resolution = more segments = more places for direction changes
    "curveRes": (10, 16),  # Many segments for multiple bends per branch
    # Branch length - shorter for pruned trees
    "length_l0": (0.95, 1.0),  # Trunk length as fraction of scale
    "length_l1": (0.12, 0.18),  # Primary branches (heavily pruned)
    "length_l2": (0.4, 0.6),  # Secondary branches
    "length_l3": (0.3, 0.5),  # Tertiary branches
    "lengthV_l1": (0.06, 0.09),  # Length variation
    "lengthV_l2": (0.05, 0.1),
    "lengthV_l3": (0.05, 0.1),
    # Branch thickness - thicker for pruned apple trees
    # Trunk diameter ~5-6cm at 1m height (ratio controls base radius)
    "ratio": (0.018, 0.022),  # Base radius ratio (for ~5-6cm trunk at 1m)
    "ratioPower": (1.0, 1.3),  # How thickness decreases along branch
    "scale0": (0.8, 1.0),  # Trunk radius scale
    "scaleV0": (0.05, 0.1),  # Trunk radius variation
    # Pruned branch tips - per-level taper control
    # taper: 0 = no taper (stays thick), 1 = full taper (to point)
    # Primary branches (l1) don't taper much = blunt/cut ends
    # Secondary/tertiary taper fully = natural pointed tips
    "taper_l1": (0.2, 0.4),  # Primary branches: minimal taper (blunt cut ends)
    "taper_l2": (1.0, 1.0),  # Secondary: full taper (more pointed)
    "taper_l3": (1.0, 1.0),  # Tertiary: full taper (pointed tips)
    "minRadius": (1, 2),  # Smaller floor for thinner tips (1-2mm)
    # radiusTweak: multiplier for branch radius per level (< 1.0 = thinner)
    "radiusTweak_l2": (0.5, 0.6),  # Secondary branches slightly thinner
    "radiusTweak_l3": (0.2, 0.3),  # Tertiary branches much thinner
    # Leaf parameters
    "leafScale": (33.0, 38.0),  # Leaf size variation
    "leafScaleX": (0.6, 0.7),  # Leaf width variation
    "leaves": (8, 12),  # Leaf count per branch
    "bend": (2, 4),  # Leaf bend amount
}

# Flower cluster randomization
FLOWER_PARAMS = {
    "target_clusters": (
        10,
        50,
    ),  # Number of clusters per tree (reduced for memory)
    "cluster_size_min": 3,  # Minimum flowers per cluster
    "cluster_size_max": 7,  # Maximum flowers per cluster
}

# Petal pink levels (one per tree - species specific)
PINK_LEVELS = ["white", "light", "medium", "heavy"]

# Orchard layout (in millimeters, since 1 BU = 1mm)
ORCHARD_LAYOUT = {
    "rows": 2,
    "trees_per_row": 5,
    "row_spacing": 4000.0,  # 4m between rows (for robot navigation)
    "tree_spacing": 1000.0,  # 1m between trees in a row
    "position_jitter": 100.0,  # Random position offset (±100mm)
    "rotation_jitter": 15.0,  # Random rotation (±15 degrees)
}


# ============================================================================
# HELPER FUNCTIONS
# ============================================================================


def clear_scene():
    """Remove all objects from the scene."""
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete()


def random_in_range(range_tuple):
    """Get random value from a range tuple (min, max)."""
    return random.uniform(range_tuple[0], range_tuple[1])


def random_tree_params(seed_base):
    """Generate randomized tree parameters for domain randomization.

    Realistic pruned apple tree characteristics:
    - Thicker, shorter branches (pruned)
    - Crooked/curvy trunk and branches
    - Branch angles 80-120° from trunk (90° = horizontal)
    - Trunk diameter ~5-6cm at 1m height

    Args:
        seed_base: Base seed for this tree (for reproducibility)

    Returns:
        dict: Sapling tree generation parameters
    """
    # Use seed for reproducibility
    random.seed(seed_base)

    # Randomly choose number of branch levels
    levels = random.choice(TREE_PARAMS["levels"])

    # Sapling addon requires arrays of exactly 4 items, regardless of levels parameter
    # For fewer levels, we pad with zeros/default values

    # Build branches array (always 4 items)
    branches = [
        0,  # Level 0 (trunk)
        random.randint(*TREE_PARAMS["branches_l1"]),
        random.randint(*TREE_PARAMS["branches_l2"]) if levels >= 3 else 0,
        random.randint(*TREE_PARAMS["branches_l3"]) if levels >= 4 else 0,
    ]

    # Build angles (always 4 items) - 80-120° for primary branches
    down_angle = [
        0,
        random_in_range(TREE_PARAMS["downAngle_l1"]),
        random_in_range(TREE_PARAMS["downAngle_l2"]) if levels >= 3 else 45,
        random_in_range(TREE_PARAMS["downAngle_l3"]) if levels >= 4 else 45,
    ]

    # Angle variation (always 4 items)
    down_angle_v = [
        0,
        random_in_range(TREE_PARAMS["downAngleV_l1"]),
        random_in_range(TREE_PARAMS["downAngleV_l2"]) if levels >= 3 else 10,
        random_in_range(TREE_PARAMS["downAngleV_l3"]) if levels >= 4 else 10,
    ]

    # Build rotation (always 4 items)
    rotate = [
        random_in_range(TREE_PARAMS["rotate_l0"]),
        random_in_range(TREE_PARAMS["rotate_l1"]),
        random_in_range(TREE_PARAMS["rotate_l2"]) if levels >= 3 else 140,
        random_in_range(TREE_PARAMS["rotate_l3"]) if levels >= 4 else 77,
    ]

    # Curvature for crooked/curvy branches (always 4 items)
    curve = [
        random_in_range(TREE_PARAMS["curve_l0"]),
        random_in_range(TREE_PARAMS["curve_l1"]),
        random_in_range(TREE_PARAMS["curve_l2"]) if levels >= 3 else 0,
        random_in_range(TREE_PARAMS["curve_l3"]) if levels >= 4 else 0,
    ]

    # Curvature variation (always 4 items)
    curve_v = [
        random_in_range(TREE_PARAMS["curveV_l0"]),
        random_in_range(TREE_PARAMS["curveV_l1"]),
        random_in_range(TREE_PARAMS["curveV_l2"]) if levels >= 3 else 0,
        random_in_range(TREE_PARAMS["curveV_l3"]) if levels >= 4 else 0,
    ]

    # Back curvature for S-shaped crookedness (bends back in opposite direction)
    curve_back = [
        random_in_range(TREE_PARAMS["curveBack_l0"]),
        random_in_range(TREE_PARAMS["curveBack_l1"]),
        random_in_range(TREE_PARAMS["curveBack_l2"]) if levels >= 3 else 0,
        random_in_range(TREE_PARAMS["curveBack_l3"]) if levels >= 4 else 0,
    ]

    # Branch length - shorter for pruned trees (always 4 items)
    length = [
        random_in_range(TREE_PARAMS["length_l0"]),
        random_in_range(TREE_PARAMS["length_l1"]),
        random_in_range(TREE_PARAMS["length_l2"]) if levels >= 3 else 0.3,
        random_in_range(TREE_PARAMS["length_l3"]) if levels >= 4 else 0.3,
    ]

    # Length variation (always 4 items)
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
        # Cylindrical shape = uniform branch length (same at top and bottom)
        "shape": TREE_PARAMS["shape"],
        "branchDist": TREE_PARAMS["branchDist"],
        "levels": levels,
        "branches": branches,
        "downAngle": down_angle,
        "downAngleV": down_angle_v,
        "rotate": rotate,
        # Curvature for crooked/curvy appearance
        "curve": curve,
        "curveV": curve_v,
        # Back curvature for S-shaped, back-and-forth crookedness
        "curveBack": curve_back,
        # Curve resolution - array of 4 values (one per branch level)
        "curveRes": [
            random.randint(*TREE_PARAMS["curveRes"]),
            random.randint(*TREE_PARAMS["curveRes"]),
            random.randint(*TREE_PARAMS["curveRes"]),
            random.randint(*TREE_PARAMS["curveRes"]),
        ],
        # Branch length - shorter for pruned trees
        "length": length,
        "lengthV": length_v,
        # Branch thickness - thicker for pruned apple trees
        "ratio": random_in_range(TREE_PARAMS["ratio"]),
        "ratioPower": random_in_range(TREE_PARAMS["ratioPower"]),
        "scale0": random_in_range(TREE_PARAMS["scale0"]),
        "scaleV0": random_in_range(TREE_PARAMS["scaleV0"]),
        # Per-level taper: primary branches don't taper (blunt), others taper fully
        "taper": [
            1.0,  # Trunk - full taper
            random_in_range(TREE_PARAMS["taper_l1"]),  # Primary: minimal taper
            random_in_range(TREE_PARAMS["taper_l2"]),  # Secondary: full taper
            random_in_range(TREE_PARAMS["taper_l3"]),  # Tertiary: full taper
        ],
        # radiusTweak: multiply radius per level (< 1.0 = thinner branches)
        "radiusTweak": [
            1.0,  # Trunk - normal
            1.0,  # Primary - normal
            random_in_range(
                TREE_PARAMS["radiusTweak_l2"],
            ),  # Secondary: thinner
            random_in_range(
                TREE_PARAMS["radiusTweak_l3"],
            ),  # Tertiary: much thinner
        ],
        "closeTip": True,  # Allow tapering (taper array controls per-level)
        "minRadius": random_in_range(TREE_PARAMS["minRadius"]),
        "baseSize": 0.2,  # Branches start at 20% of tree height (~50cm for 2.5m tree)
        # Leaf parameters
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
        row: Row index (0-2)
        col: Column index (0-4)

    Returns:
        Vector: (x, y, z) position in millimeters
    """
    # Base grid position
    x = col * ORCHARD_LAYOUT["tree_spacing"]
    y = row * ORCHARD_LAYOUT["row_spacing"]
    z = 0.0

    # Add random jitter
    x += random.uniform(
        -ORCHARD_LAYOUT["position_jitter"],
        ORCHARD_LAYOUT["position_jitter"],
    )
    y += random.uniform(
        -ORCHARD_LAYOUT["position_jitter"],
        ORCHARD_LAYOUT["position_jitter"],
    )

    return Vector((x, y, z))


def get_tree_rotation():
    """Get randomized tree rotation.

    Returns:
        Euler: Rotation angles
    """
    z_rotation = random.uniform(
        -ORCHARD_LAYOUT["rotation_jitter"],
        ORCHARD_LAYOUT["rotation_jitter"],
    )
    return Euler((0, 0, z_rotation * 3.14159 / 180.0), "XYZ")


def generate_single_tree(tree_id, position, library):
    """Generate a single tree with randomized parameters.

    Args:
        tree_id: Unique tree identifier (0-14)
        position: Vector position for the tree
        library: Flower library to use

    Returns:
        tuple: (tree_object, flower_objects, pink_level)
    """
    print(f"\n{'=' * 70}")
    print(f"GENERATING TREE {tree_id + 1}/15")
    print(f"{'=' * 70}")

    # Generate random tree parameters
    tree_params = random_tree_params(seed_base=1000 + tree_id * 100)

    print(
        f"  Position: ({position.x:.0f}, {position.y:.0f}, {position.z:.0f}) mm",
    )
    print(
        f"  Height: {tree_params['scale']:.0f} mm ({tree_params['scale'] / 1000:.1f} m)",
    )
    print(
        f"  Levels: {tree_params['levels']}, Branches: {tree_params['branches']}",
    )
    print(
        f"  Leaves: {tree_params['leaves']} per branch, scale: {tree_params['leafScale']:.1f}",
    )

    # Deselect all before creating tree
    bpy.ops.object.select_all(action="DESELECT")

    # Create tree using Sapling addon
    bpy.ops.curve.tree_add(**tree_params)

    # Get the created tree - it should be the active object
    tree = bpy.context.active_object

    if not tree or tree.type != "CURVE":
        # Fallback: find the most recently created CURVE object
        curves = sorted(
            [obj for obj in bpy.data.objects if obj.type == "CURVE"],
            key=lambda x: x.name,
        )
        tree = curves[-1] if curves else None

    if not tree:
        raise RuntimeError(f"Failed to create tree {tree_id}")

    # Name the tree
    tree.name = f"AppleTree_{tree_id:02d}"

    # Convert to mesh first
    bpy.ops.object.select_all(action="DESELECT")
    tree.select_set(True)
    bpy.context.view_layer.objects.active = tree
    bpy.ops.object.convert(target="MESH")

    # Position and rotate the tree AFTER conversion
    tree.location = position
    tree.rotation_euler = get_tree_rotation()

    print(
        f"  ✓ Tree created: {tree.name} at ({position.x:.0f}, {position.y:.0f}, {position.z:.0f})",
    )

    # Randomize flower cluster parameters
    target_clusters = random.randint(*FLOWER_PARAMS["target_clusters"])
    cluster_size_min = FLOWER_PARAMS["cluster_size_min"]
    cluster_size_max = FLOWER_PARAMS["cluster_size_max"]

    print(
        f"  Flower clusters: {target_clusters}, size: {cluster_size_min}-{cluster_size_max}",
    )

    # Place flowers
    flowers = place_flowers_on_tree(
        tree,
        library,
        target_clusters=target_clusters,
        cluster_size_range=(cluster_size_min, cluster_size_max),
    )

    # Select random pink level for this tree (species-specific)
    pink_level = random.choice(PINK_LEVELS)
    print(f"  Pink level: {pink_level}")

    return tree, flowers, pink_level


def generate_orchard():
    """Generate complete orchard with 3 rows of 5 trees"""
    print("\n" + "=" * 70)
    print("APPLE ORCHARD GENERATION")
    print("=" * 70)
    print(
        f"Layout: {ORCHARD_LAYOUT['rows']} rows × {ORCHARD_LAYOUT['trees_per_row']} trees",
    )
    print(f"Tree spacing: {ORCHARD_LAYOUT['tree_spacing'] / 1000:.1f}m")
    print(f"Row spacing: {ORCHARD_LAYOUT['row_spacing'] / 1000:.1f}m")
    print("=" * 70)

    # Step 1: Clear scene
    print("\n[1/4] Clearing scene...")
    clear_scene()

    # Step 2: Generate flower library
    print("\n[2/4] Generating flower library...")
    library = FlowerLibrary()
    library.generate(num_variants=35)

    print("  ✓ Library generated:")
    for stage, variants in library.variants_by_stage.items():
        print(f"    - {stage:15s}: {len(variants):2d} variants")

    # Step 3: Generate all trees
    print(
        f"\n[3/4] Generating {ORCHARD_LAYOUT['rows'] * ORCHARD_LAYOUT['trees_per_row']} trees...",
    )

    all_trees = []
    all_flowers = []
    tree_id = 0

    for row in range(ORCHARD_LAYOUT["rows"]):
        for col in range(ORCHARD_LAYOUT["trees_per_row"]):
            # Calculate position
            position = get_tree_position(row, col)

            # Generate tree
            tree, flowers, pink_level = generate_single_tree(
                tree_id,
                position,
                library,
            )

            # Apply materials with this tree's pink level
            print(f"  Applying materials (pink level: {pink_level})...")
            assign_materials_to_tree(
                tree,
                flowers,
                petal_pink_level=pink_level,
            )

            all_trees.append((tree, pink_level))
            all_flowers.extend(flowers)

            tree_id += 1

    # Step 4: Summary
    print("\n[4/4] Orchard generation complete!")
    print("\n" + "=" * 70)
    print("ORCHARD STATISTICS")
    print("=" * 70)

    total_flowers = len(all_flowers)
    total_vertices = sum(len(tree.data.vertices) for tree, _ in all_trees)
    total_faces = sum(len(tree.data.polygons) for tree, _ in all_trees)

    # Count pink levels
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


# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    # Set random seed for base reproducibility (change this for different orchards)
    random.seed(42)

    # Generate orchard
    trees, flowers = generate_orchard()

    print("\n✓ Orchard generation complete!")
    print(f"  Generated {len(trees)} trees with {len(flowers)} flowers")

    # Configure viewport settings before saving
    # Set clip end to 20000 BUs and shading to Material Preview
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type == "VIEW_3D":
                for space in area.spaces:
                    if space.type == "VIEW_3D":
                        space.clip_end = 20000
                        space.shading.type = "MATERIAL"
    print("  ✓ Viewport: clip_end=20000, shading=Material Preview")

    # Save to file uncompressed for compatibility with Blender 4.2.1
    output_file = project_root / "orchard.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(output_file), compress=False)
    print(f'Info: Saved as "{output_file.name}"')
    print(f"\n✓ Saved to: {output_file}")
