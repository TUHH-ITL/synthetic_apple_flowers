"""
test_single_tree.py

Quick Test Script - Generate a single tree to validate the system
Run this first before attempting full dataset generation
"""

import sys
from pathlib import Path

import bpy

# Add package to Python path
project_root = Path(bpy.data.filepath).parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

# Import from src package
from src import AccurateFlowerLibrary, place_accurate_flowers_on_tree


def clear_scene():
    """Remove all objects from the scene"""
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete()
    print("  Scene cleared")


def test_single_tree():
    """
    Generate a single test tree with flowers

    This validates:
    - Flower library generation
    - Tree structure creation
    - Branch analysis
    - Flower placement
    - Cluster logic
    """

    print("\n" + "=" * 60)
    print("BLOOMING APPLE TREE - SINGLE TREE TEST")
    print("=" * 60)

    # Step 1: Clear scene
    print("\n[1/4] Clearing scene...")
    clear_scene()

    # Step 2: Generate flower library
    print("\n[2/4] Generating flower library...")
    print("  Creating 30 botanically accurate flower variants...")

    library = AccurateFlowerLibrary()
    library.generate(num_variants=30)

    print("  ✓ Library generated:")
    for stage, variants in library.variants_by_stage.items():
        print(f"    - {stage:15s}: {len(variants):2d} variants")

    # Step 3: Generate tree
    print("\n[3/4] Generating tree structure...")
    print("  Using Blender Sapling Tree Gen addon...")

    bpy.ops.curve.tree_add(
        # Tree appearance
        bevel=True,
        prune=False,
        showLeaves=False,  # We'll add flowers instead
        # Size (2.5 meters = 2500mm, since flowers use 1 BU = 1mm)
        scale=2500.0,
        scaleV=0.2,  # 20% height variation
        # Branch structure
        levels=3,  # 3 generations of branches
        branches=[0, 30, 10, 5],  # Branches per level
        # Randomization
        seed=42,  # Fixed seed for reproducibility
        # Branch angles (makes it look more natural)
        downAngle=[0, 60, 45, 45],
        rotate=[140, 140, 140, 77],
    )

    # Get the created tree (handle case where active_object is None)
    tree = bpy.context.active_object
    if tree is None:
        # Fallback: get from selected objects
        if bpy.context.selected_objects:
            tree = bpy.context.selected_objects[0]
        else:
            # Last resort: find the most recently created curve
            curves = [obj for obj in bpy.data.objects if obj.type == 'CURVE']
            if curves:
                tree = curves[-1]
            else:
                raise RuntimeError("Failed to create tree - no curve object found")

    tree.name = "TestAppleTree"
    print(f"  ✓ Tree curve created: {tree.name}")

    # Convert to mesh for flower placement
    print("  Converting to mesh...")

    # Ensure tree is selected and active for conversion
    bpy.ops.object.select_all(action='DESELECT')
    tree.select_set(True)
    bpy.context.view_layer.objects.active = tree

    bpy.ops.object.convert(target="MESH")
    print("  ✓ Converted to mesh")

    # Step 4: Place flowers
    print("\n[4/4] Placing flowers on tree...")
    print("  Analyzing branches...")
    print("  Creating clusters (4-6 flowers each)...")
    print("  Instancing from library...")

    flowers = place_accurate_flowers_on_tree(
        tree,
        library,
        target_clusters=12,  # ~12 clusters × 5 flowers = ~60 total
        cluster_size_range=(4, 6),
    )

    # Analyze results
    num_flowers = len(flowers)
    num_king_blooms = sum(1 for f in flowers if "K" in f.name)
    num_secondary = num_flowers - num_king_blooms

    # Count by stage (approximate from variant)
    stage_counts = {"pink_bud": 0, "early_bloom": 0, "full_bloom": 0}
    for flower in flowers:
        for stage in stage_counts.keys():
            if stage in flower.name.lower():
                stage_counts[stage] += 1
                break

    print("\n  ✓ Flower placement complete!")

    # Results summary
    print("\n" + "=" * 60)
    print("TEST COMPLETE!")
    print("=" * 60)
    print("\nResults:")
    print(f"  Tree: {tree.name}")
    print(f"  Total flowers: {num_flowers}")
    print(f"  King blooms: {num_king_blooms}")
    print(f"  Secondary flowers: {num_secondary}")
    print(f"  Estimated clusters: ~{num_king_blooms}")
    print(f"  Avg flowers/cluster: {num_flowers / max(num_king_blooms, 1):.1f}")

    print("\nFlower stages (estimated):")
    for stage, count in stage_counts.items():
        percentage = (count / num_flowers * 100) if num_flowers > 0 else 0
        print(f"  {stage:15s}: {count:3d} ({percentage:5.1f}%)")

    print("\n" + "-" * 60)
    print("Next steps:")
    print("  1. Check 3D viewport - flowers should be on branches")
    print("  2. Verify clusters of 4-6 flowers visible")
    print("  3. Check king blooms are larger in clusters")
    print("  4. If all looks good, run generate_dataset.py")
    print("-" * 60 + "\n")

    return tree, flowers


def inspect_tree(tree, flowers):
    """
    Optional: Print detailed information about the generated tree
    Call this after test_single_tree() if you want more details
    """

    print("\n" + "=" * 60)
    print("DETAILED INSPECTION")
    print("=" * 60)

    # Tree info
    mesh = tree.data
    print(f"\nTree mesh: {tree.name}")
    print(f"  Vertices: {len(mesh.vertices)}")
    print(f"  Edges: {len(mesh.edges)}")
    print(f"  Faces: {len(mesh.polygons)}")

    # Bounding box
    bbox = tree.bound_box
    min_z = min(v[2] for v in bbox)
    max_z = max(v[2] for v in bbox)
    print(f"  Height: {max_z - min_z:.2f} Blender units")

    # Flower info
    print(f"\nFlowers: {len(flowers)} instances")

    # Find unique clusters
    cluster_ids = set()
    for flower in flowers:
        if "_C" in flower.name:
            cluster_id = flower.name.split("_C")[1].split("_")[0]
            cluster_ids.add(cluster_id)

    print(f"  Unique clusters: {len(cluster_ids)}")

    # Sample some flower positions
    print("\nSample flower positions (first 5):")
    for i, flower in enumerate(flowers[:5]):
        pos = flower.location
        print(f"  {flower.name:20s}: ({pos.x:6.3f}, {pos.y:6.3f}, {pos.z:6.3f})")


def run_test_with_inspection():
    """
    Run test and show detailed inspection
    Use this if you want more information
    """
    tree, flowers = test_single_tree()
    inspect_tree(tree, flowers)
    return tree, flowers


# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    # Run the test
    tree, flowers = test_single_tree()

    # Uncomment for detailed inspection:
    # tree, flowers = run_test_with_inspection()
