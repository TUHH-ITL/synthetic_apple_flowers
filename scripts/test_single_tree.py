"""
test_tree_custom_sapling_leaves.py

Generate tree with CUSTOMIZED Sapling leaves to match apple tree appearance
Demonstrates control over leaf shape, size, texture, and distribution
"""

import sys
from pathlib import Path

import bpy

# Add package to Python path
project_root = Path(bpy.data.filepath).parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src import AccurateFlowerLibrary, place_accurate_flowers_on_tree


def clear_scene():
    """Remove all objects from the scene"""
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete()
    print("  Scene cleared")


def create_apple_leaf_material():
    """
    Create a realistic apple leaf material with texture
    """
    mat_name = "AppleLeafMaterial"

    # Check if material already exists
    if mat_name in bpy.data.materials:
        return bpy.data.materials[mat_name]

    mat = bpy.data.materials.new(mat_name)
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    nodes.clear()

    # Create shader nodes
    node_output = nodes.new("ShaderNodeOutputMaterial")
    node_bsdf = nodes.new("ShaderNodeBsdfPrincipled")

    # Apple leaf green color
    # Young spring leaves: lighter green (0.3, 0.6, 0.2)
    # Mature leaves: darker green (0.15, 0.4, 0.1)
    node_bsdf.inputs["Base Color"].default_value = (0.2, 0.5, 0.15, 1.0)
    node_bsdf.inputs["Roughness"].default_value = 0.7  # Matte surface

    # Subsurface scattering (try both old and new parameter names)
    try:
        node_bsdf.inputs["Subsurface Weight"].default_value = 0.1
    except KeyError:
        try:
            node_bsdf.inputs["Subsurface"].default_value = 0.1
        except KeyError:
            pass  # Skip if not available

    # Subsurface color (optional, may not be in all versions)
    try:
        node_bsdf.inputs["Subsurface Color"].default_value = (0.4, 0.7, 0.3, 1.0)
    except KeyError:
        pass  # Not critical

    # Specular
    try:
        node_bsdf.inputs["Specular IOR Level"].default_value = 0.2
    except KeyError:
        try:
            node_bsdf.inputs["Specular"].default_value = 0.2
        except KeyError:
            pass

    # Link nodes
    mat.node_tree.links.new(node_bsdf.outputs["BSDF"], node_output.inputs["Surface"])

    print("  ✓ Created apple leaf material")
    return mat


def test_tree_with_custom_sapling_leaves():
    """
    Generate tree with customized Sapling leaves for apple tree appearance
    """

    print("\n" + "=" * 60)
    print("BLOOMING APPLE TREE - CUSTOMIZED SAPLING LEAVES")
    print("=" * 60)

    # Step 1: Clear scene
    print("\n[1/5] Clearing scene...")
    clear_scene()

    # Step 2: Generate flower library
    print("\n[2/5] Generating flower library...")
    library = AccurateFlowerLibrary()
    library.generate(num_variants=30)

    print("  ✓ Library generated:")
    for stage, variants in library.variants_by_stage.items():
        print(f"    - {stage:15s}: {len(variants):2d} variants")

    # Step 3: Generate tree with CUSTOMIZED leaves
    print("\n[3/5] Generating tree with customized Sapling leaves...")

    bpy.ops.curve.tree_add(
        # Tree structure
        bevel=True,
        prune=False,
        showLeaves=True,
        # === CUSTOMIZED LEAF PARAMETERS FOR APPLE TREE ===
        # Shape
        leafShape="rect",  # we get the ovate look from the texture
        # Size (apple leaves are 5-12cm, we scale appropriately)
        leafScale=60.0,  # Overall scale relative to tree
        leafScaleX=0.6,  # Make slightly wider (ovate shape)
        leafScaleT=0.2,  # Moderate taper toward tip
        leafScaleV=0.2,  # 30% size variation between leaves
        # Distribution
        leaves=20,  # More leaves for fuller appearance
        # Leaf orientation/bending
        bend=0.3,  # Slight natural bend
        # Tree parameters
        scale=2500.0,  # 2.5m tree (1 BU = 1mm)
        scaleV=0.2,
        levels=4,
        branches=[0, 30, 10, 5],
        seed=42,
        downAngle=[0, 60, 45, 45],
        rotate=[140, 140, 140, 77],
    )

    tree = bpy.context.active_object
    if tree is None:
        if bpy.context.selected_objects:
            tree = bpy.context.selected_objects[0]
        else:
            curves = [obj for obj in bpy.data.objects if obj.type == "CURVE"]
            tree = curves[-1] if curves else None

    if not tree:
        raise RuntimeError("Failed to create tree")

    tree.name = "AppleTree_CustomLeaves"
    print(f"  ✓ Tree created: {tree.name}")

    # Step 4: Apply custom material to leaves
    print("\n[4/5] Applying custom apple leaf material...")

    # Convert to mesh first
    bpy.ops.object.select_all(action="DESELECT")
    tree.select_set(True)
    bpy.context.view_layer.objects.active = tree
    bpy.ops.object.convert(target="MESH")

    # Create and apply material
    leaf_material = create_apple_leaf_material()

    # Apply material to tree (leaves and branches will both get it)
    # In a more advanced setup, you could separate leaf faces and apply different materials
    if tree.data.materials:
        # Replace first material
        tree.data.materials[0] = leaf_material
    else:
        # Add material
        tree.data.materials.append(leaf_material)

    print("  ✓ Material applied")

    # Step 5: Place flowers
    print("\n[5/5] Placing flowers on tree...")

    flowers = place_accurate_flowers_on_tree(
        tree,
        library,
        target_clusters=12,
        cluster_size_range=(4, 6),
    )

    # Results
    num_flowers = len(flowers)
    num_king_blooms = sum(1 for f in flowers if "K" in f.name)
    mesh = tree.data

    print("\n" + "=" * 60)
    print("GENERATION COMPLETE!")
    print("=" * 60)
    print("\nTree Statistics:")
    print(f"  Name: {tree.name}")
    print(f"  Vertices: {len(mesh.vertices):,}")
    print(f"  Faces: {len(mesh.polygons):,}")

    print("\nFlower Statistics:")
    print(f"  Total flowers: {num_flowers}")
    print(f"  Clusters: {num_king_blooms}")
    print(f"  Avg flowers/cluster: {num_flowers / max(num_king_blooms, 1):.1f}")

    print("-" * 60 + "\n")

    return tree, flowers


# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    # Generate single tree with custom leaves
    tree, flowers = test_tree_with_custom_sapling_leaves()
