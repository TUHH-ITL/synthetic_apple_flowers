"""
Complete Integration: Accurate Flower Generator + Tree Placement System

Combines:
1. Your botanically accurate flower generator
2. Realistic cluster placement (4-6 flowers)
3. Tree generation workflow
"""

import math
import random

import bpy
from mathutils import Euler, Vector

# Import the accurate flower generator
from .flower_generator import generate_accurate_library

# ============================================================================
# ENHANCED LIBRARY MANAGEMENT
# ============================================================================


class AccurateFlowerLibrary:
    """
    Wrapper for your accurate flower library with enhanced features
    """

    def __init__(self):
        self.variants = []
        self.variants_by_stage = {"pink_bud": [], "early_bloom": [], "full_bloom": []}

    def generate(self, num_variants=50):
        """
        Generate library using your accurate flower code

        Recommended distribution for OSKAR detection:
        - pink_bud: 10 (20%) - closed buds
        - early_bloom: 20 (40%) - target for thinning detection
        - full_bloom: 20 (40%) - fully open
        """

        print(f"\n{'=' * 60}")
        print("GENERATING BOTANICALLY ACCURATE FLOWER LIBRARY")
        print(f"{'=' * 60}")

        # Use your existing function
        self.variants = generate_accurate_library(num_variants=num_variants)

        # Organize by stage for easy access
        for variant in self.variants:
            stage = variant["params"]["stage"]
            if stage in self.variants_by_stage:
                self.variants_by_stage[stage].append(variant)

        print(f"\nGenerated {len(self.variants)} accurate flowers:")
        for stage, variants in self.variants_by_stage.items():
            print(f"  {stage:15s}: {len(variants):3d} variants")

        return self.variants

    def get_random_variant(self, stage_preference=None):
        """
        Get random variant, optionally filtered by stage

        Args:
            stage_preference: 'pink_bud', 'early_bloom', 'full_bloom', or None
        """

        if stage_preference and stage_preference in self.variants_by_stage:
            candidates = self.variants_by_stage[stage_preference]
            if candidates:
                return random.choice(candidates)

        # Fallback to any variant
        return random.choice(self.variants)

    def get_king_bloom_variant(self, min_stage="pink_bud"):
        """
        King blooms must be at least as developed as min_stage

        Biology: King bloom opens first, so it's always >= other flowers in cluster

        Args:
            min_stage: Minimum development stage for king bloom

        Returns:
            Variant that is at least min_stage
        """
        stage_order = ["pink_bud", "early_bloom", "full_bloom"]
        min_stage_idx = stage_order.index(min_stage)

        # King can be any stage >= min_stage
        valid_stages = stage_order[min_stage_idx:]

        # Collect all variants from valid stages
        candidates = []
        for stage in valid_stages:
            candidates.extend(self.variants_by_stage.get(stage, []))

        if not candidates:
            # Fallback to any variant
            return random.choice(self.variants)

        return random.choice(candidates)


# ============================================================================
# FLOWER CLUSTER CREATION (4-6 flowers with king bloom)
# ============================================================================


def get_pedicel_length(variant_data):
    """
    Extract the actual pedicel (stem) length from a flower variant

    The pedicel extends downward from z=0, so we get its length
    from the bounding box Z extent

    Args:
        variant_data: Flower variant dict with 'parts' containing 'pedicel'

    Returns:
        Pedicel length in Blender units (mm)
    """
    pedicel = variant_data["parts"]["pedicel"]

    # Get bounding box - pedicel extends from z=0 downward to z=-length
    bbox = pedicel.bound_box
    min_z = min(v[2] for v in bbox)
    max_z = max(v[2] for v in bbox)

    # Length is the absolute Z extent
    return abs(max_z - min_z)


def create_realistic_cluster(flower_library, base_position, cluster_size=5):
    """
    Create realistic apple flower cluster

    Biology:
    - 4-6 flowers per cluster (typically 5)
    - King bloom in center (larger, opens FIRST)
    - King bloom is at least as developed as other flowers (or more)
    - Secondary flowers arranged around king
    - Tight spacing (~30mm cluster diameter)
    - Stems (pedicels) converge at branch attachment point
    - King bloom points away from branch (not straight up!)

    Args:
        flower_library: AccurateFlowerLibrary instance
        base_position: Dict with 'position', 'direction', 'branch_level'
        cluster_size: Number of flowers (4-6)

    Returns:
        List of flower instance data dicts
    """

    cluster = []

    # 1. Determine stage distribution for secondary flowers
    # Weighted toward earlier stages for realism
    stage_weights = {"pink_bud": 0.30, "early_bloom": 0.45, "full_bloom": 0.25}

    # Sample stages for all secondary flowers first
    secondary_stages = random.choices(
        list(stage_weights.keys()),
        weights=list(stage_weights.values()),
        k=cluster_size - 1,  # -1 for king bloom
    )

    # 2. King bloom must be at least as developed as most advanced secondary
    stage_order = ["pink_bud", "early_bloom", "full_bloom"]
    most_advanced_secondary = max(secondary_stages, key=lambda s: stage_order.index(s))

    # King bloom: at least as developed, possibly more
    # 60% chance to be same stage, 40% chance to be more developed
    if random.random() < 0.6:
        king_stage = most_advanced_secondary
    else:
        # Pick from more developed stages
        king_stage_idx = stage_order.index(most_advanced_secondary)
        if king_stage_idx < len(stage_order) - 1:
            king_stage = random.choice(stage_order[king_stage_idx + 1 :])
        else:
            king_stage = most_advanced_secondary

    # 3. Calculate cluster orientation: king bloom points AWAY from branch
    branch_direction = base_position["direction"].normalized()

    # Find a perpendicular vector to the branch (points outward from branch)
    # Start with a random tangent direction
    if abs(branch_direction.z) < 0.9:
        # Branch is mostly horizontal, use Z-up as reference
        tangent = Vector((0, 0, 1)).cross(branch_direction).normalized()
    else:
        # Branch is mostly vertical, use X-axis as reference
        tangent = Vector((1, 0, 0)).cross(branch_direction).normalized()

    # Create a binormal (another perpendicular direction)
    binormal = branch_direction.cross(tangent).normalized()

    # Random angle around the branch (0 to 360 degrees)
    theta = random.uniform(0, 2 * math.pi)

    # Random tilt away from branch (30 to 70 degrees from branch direction)
    # This ensures the flower points somewhat outward, not along the branch
    tilt_angle = random.uniform(math.radians(30), math.radians(70))

    # Calculate king bloom direction in branch-local coordinates
    # Component along branch direction (reduced by tilt)
    along_branch = math.cos(tilt_angle)
    # Component perpendicular to branch (in the tangent-binormal plane)
    perp_magnitude = math.sin(tilt_angle)

    # Rotate in the perpendicular plane by theta
    perp_x = perp_magnitude * math.cos(theta)
    perp_y = perp_magnitude * math.sin(theta)

    # Combine to get final king bloom direction (points away from branch)
    king_bloom_direction = (
        branch_direction * along_branch +
        tangent * perp_x +
        binormal * perp_y
    ).normalized()

    # 4. Create king bloom (central, 20% larger)
    king_variant = flower_library.get_random_variant(king_stage)
    king_pedicel_length = get_pedicel_length(king_variant)
    king_scale = 1.2 * random.uniform(0.95, 1.05)  # 20% larger + random variation

    # Stem bottom attachment point (where all stems meet)
    stem_attachment_point = base_position["position"].copy()

    # IMPORTANT: Account for scale when positioning!
    # The pedicel will be scaled, so use scaled_length for positioning
    scaled_king_pedicel_length = king_pedicel_length * king_scale

    # King bloom receptacle position: offset from attachment in king_bloom_direction
    king_receptacle_position = stem_attachment_point + (
        king_bloom_direction * scaled_king_pedicel_length
    )

    print(f"  DEBUG: Attachment point: {stem_attachment_point}")
    print(f"  DEBUG: King receptacle: {king_receptacle_position}")
    print(f"  DEBUG: Branch dir: {branch_direction}, King dir: {king_bloom_direction}")

    king_data = {
        "position": king_receptacle_position,
        "variant": king_variant,
        "is_king_bloom": True,
        "scale": king_scale,
        "rotation_offset": Vector((0, 0, 0)),
        "stage": king_stage,
        "stem_direction": -king_bloom_direction,  # Points from receptacle back to attachment
    }
    cluster.append(king_data)

    # 5. Create secondary flowers (arranged around king)
    # Strategy: Position flower heads in a dome around king (perpendicular to king bloom axis)
    # then calculate stem directions to point back to the common attachment point

    # Create a local coordinate system perpendicular to the king bloom's stem
    # This ensures secondary flowers are arranged symmetrically around the king bloom
    # regardless of its orientation

    # Find two perpendicular vectors to king_bloom_direction (tangent and binormal)
    if abs(king_bloom_direction.z) < 0.9:
        # King bloom is not pointing straight up/down
        local_tangent = Vector((0, 0, 1)).cross(king_bloom_direction).normalized()
    else:
        # King bloom is nearly vertical, use X-axis as reference
        local_tangent = Vector((1, 0, 0)).cross(king_bloom_direction).normalized()

    local_binormal = king_bloom_direction.cross(local_tangent).normalized()

    cluster_radius = 30.0  # 30mm = 3cm spacing at flower head level (1 BU = 1mm)

    for i, stage in enumerate(secondary_stages):
        # Arrange in circle around king at flower head level
        angle = (i / (cluster_size - 1)) * 2 * math.pi
        angle += random.uniform(-0.2, 0.2)  # Slight irregularity

        # Get the variant and its pedicel length
        secondary_variant = flower_library.get_random_variant(stage)
        secondary_pedicel_length = get_pedicel_length(secondary_variant)

        # Calculate final scale (including random variation)
        # This must be done HERE so we can position correctly
        secondary_scale = 1.0 * random.uniform(0.95, 1.05)  # ±5% variation
        scaled_secondary_pedicel_length = secondary_pedicel_length * secondary_scale

        # STEP 1: Determine where we WANT the flower head to be (target position)
        # Position in a dome around the king bloom's receptacle

        # ASYMMETRY: Random radial distance (not all flowers at exact same radius)
        radial_variation = random.uniform(0.85, 1.15)  # ±15% variation in distance
        radius = cluster_radius * radial_variation

        # Position in the plane perpendicular to king bloom using local coordinates
        perp_offset = (
            local_tangent * (radius * math.cos(angle)) +
            local_binormal * (radius * math.sin(angle))
        )

        # ASYMMETRY: Random offset along king bloom axis (creates dome, not flat circle)
        # Slightly lower than king (5-10mm), but with variation
        axial_offset = king_bloom_direction * random.uniform(-10.0, -5.0)

        # ASYMMETRY: Random 3D jitter for imperfection
        jitter = Vector((
            random.uniform(-3.0, 3.0),
            random.uniform(-3.0, 3.0),
            random.uniform(-3.0, 3.0)
        ))

        # Target position for the flower head (where we want it visually)
        target_head_position = (
            king_receptacle_position + perp_offset + axial_offset + jitter
        )

        # STEP 2: Calculate direction from attachment point to target head position
        # This is the direction the stem should extend
        direction_from_attachment = target_head_position - stem_attachment_point
        stem_direction_normalized = direction_from_attachment.normalized()

        # STEP 3: Position receptacle so stem bottom is EXACTLY at attachment point
        # The receptacle should be at: attachment_point + (stem_direction * SCALED_pedicel_length)
        # This ensures when the pedicel extends downward by its scaled length, it reaches attachment
        receptacle_position = stem_attachment_point + (stem_direction_normalized * scaled_secondary_pedicel_length)

        # Stem direction points from receptacle DOWN to attachment (for flower orientation)
        stem_direction = -stem_direction_normalized

        print(f"  DEBUG: Secondary {i}: Target head at {target_head_position}, receptacle at {receptacle_position}, stem length: {scaled_secondary_pedicel_length:.1f}mm (scale: {secondary_scale:.2f}), stem dir: {stem_direction}")

        secondary_data = {
            "position": receptacle_position,
            "variant": secondary_variant,
            "is_king_bloom": False,
            "scale": secondary_scale,  # Use the calculated scale (not 1.0!)
            "rotation_offset": Vector(
                (
                    0.0,  # No X rotation - would tilt stem away from attachment
                    0.0,  # No Y rotation - would tilt stem away from attachment
                    angle,  # Z rotation around stem axis is fine
                )
            ),
            "stage": stage,
            "stem_direction": stem_direction,  # Points from receptacle toward attachment (downward)
        }
        cluster.append(secondary_data)

    return cluster


# ============================================================================
# FLOWER INSTANCING WITH YOUR ACCURATE MODELS
# ============================================================================


def instance_accurate_flower(variant_data, position_data, parent_tree=None):
    """
    Instance your accurate flower at a position

    Args:
        variant_data: Flower variant from library
        position_data: Position/rotation data
        parent_tree: Tree object to parent to

    Returns:
        Instanced flower root object
    """

    # Get the root empty from your flower structure
    original_root = variant_data["root"]

    # Duplicate the root (and all children)
    flower_instance = original_root.copy()

    # CRITICAL: Clear the parent from the copy!
    # The original template flower may have a parent, and copy() preserves it
    # This was causing the flower's world position to be offset
    flower_instance.parent = None

    # Deep copy all children with unique mesh data for shape diversity
    for child in original_root.children:
        child_copy = child.copy()
        # Make mesh data unique for shape diversity (not shared)
        if child.type == 'MESH' and child.data:
            child_copy.data = child.data.copy()
        else:
            child_copy.data = child.data  # Non-mesh data can be shared
        bpy.context.collection.objects.link(child_copy)
        child_copy.parent = flower_instance

    bpy.context.collection.objects.link(flower_instance)
    flower_instance.hide_set(False)

    # Position
    flower_instance.location = position_data["position"]

    # Rotation - align stem with its direction
    # The flower model has pedicel extending in -Z direction from the receptacle (origin)
    # We need to rotate it so the pedicel points in the correct direction
    if "stem_direction" in position_data:
        stem_dir = position_data["stem_direction"]
        # Create rotation from default -Z direction to desired stem direction
        # Default direction is (0, 0, -1), we want to rotate to stem_dir
        default_down = Vector((0, 0, -1))
        rotation_quat = default_down.rotation_difference(stem_dir)
        flower_instance.rotation_euler = rotation_quat.to_euler()
    elif "direction" in position_data:
        direction = position_data["direction"]
        # Rotate so stem points along the branch direction
        default_down = Vector((0, 0, -1))
        rotation_quat = default_down.rotation_difference(direction)
        flower_instance.rotation_euler = rotation_quat.to_euler()

    # DISABLED: This rotation was breaking stem alignment
    # The rotation around global Z-axis changes the stem direction
    # causing stem bottoms to not meet at the attachment point
    # TODO: Implement proper rotation around the stem axis (local Z) if needed

    # # ONLY rotate around Z-axis (stem axis) for variation
    # # X/Y rotation would tilt the stem away from the attachment point
    # # Extract Z component from rotation_offset if present
    # z_rotation = 0.0
    # if "rotation_offset" in position_data:
    #     z_rotation = position_data["rotation_offset"][2]  # Only use Z component
    #
    # # Add random Z rotation for natural variation
    # z_rotation += random.uniform(0, 2 * math.pi)
    #
    # # Apply Z-axis rotation only (around the stem)
    # flower_instance.rotation_euler.rotate(Euler((0, 0, z_rotation)))

    # Scale - use the pre-calculated scale from position_data
    # NOTE: Random variation is already included in position_data["scale"]
    # from create_realistic_cluster, so don't add more variation here!
    scale = position_data.get("scale", 1.0)
    flower_instance.scale = (scale, scale, scale)

    # Parent to tree
    if parent_tree:
        flower_instance.parent = parent_tree

    # Force Blender to update the scene graph AFTER all transformations are applied
    bpy.context.view_layer.update()

    return flower_instance


# ============================================================================
# COMPLETE WORKFLOW INTEGRATION
# ============================================================================


def place_accurate_flowers_on_tree(
    tree_obj, flower_library, target_clusters=15, cluster_size_range=(4, 6)
):
    """
    Place realistic flower clusters on tree using accurate models

    Args:
        tree_obj: Tree mesh object (from Sapling or custom)
        flower_library: AccurateFlowerLibrary instance
        target_clusters: Number of flower clusters
        cluster_size_range: (min, max) flowers per cluster

    Returns:
        List of all flower instance objects
    """

    print(f"\n{'=' * 60}")
    print("PLACING ACCURATE FLOWERS ON TREE")
    print(f"{'=' * 60}")

    # Step 1: Analyze tree to get branch positions
    from .branch_placement import analyze_tree_branches, sample_positions_along_branches

    branches = analyze_tree_branches(tree_obj)

    # Sample positions for flower clusters (not individual flowers!)
    base_positions = sample_positions_along_branches(
        branches,
        num_positions=target_clusters,  # Number of CLUSTERS
        distribution="endpoint_biased",  # Apple flowers favor branch tips
    )

    print(f"Found {len(base_positions)} cluster positions")

    # Step 2: Create clusters at each position
    all_flowers = []
    total_flowers = 0

    for cluster_idx, base_pos in enumerate(base_positions):
        # Determine cluster size (typically 5)
        cluster_size = random.choices(
            [4, 5, 6],
            weights=[0.2, 0.6, 0.2],  # Favor 5 flowers
        )[0]

        # Create cluster
        cluster_flowers = create_realistic_cluster(
            flower_library, base_pos, cluster_size
        )

        # Instance each flower in cluster
        for flower_data in cluster_flowers:
            flower_instance = instance_accurate_flower(
                flower_data["variant"], flower_data, parent_tree=tree_obj
            )

            flower_instance.name = f"Flower_C{cluster_idx:02d}_{'K' if flower_data['is_king_bloom'] else 'S'}"
            all_flowers.append(flower_instance)
            total_flowers += 1

    print(f"\n{'=' * 60}")
    print("PLACEMENT COMPLETE")
    print(f"{'=' * 60}")
    print(f"Total clusters: {len(base_positions)}")
    print(f"Total flowers: {total_flowers}")
    print(f"Avg flowers/cluster: {total_flowers / len(base_positions):.1f}")

    return all_flowers


# ============================================================================
# BATCH GENERATION WORKFLOW
# ============================================================================


def generate_training_dataset(
    num_trees=10, flowers_per_tree=60, output_folder="./output"
):
    """
    Complete workflow: Generate multiple trees with accurate flowers

    This is what you'd run for your OSKAR dataset generation
    """

    import os

    print(f"\n{'=' * 60}")
    print(f"GENERATING TRAINING DATASET: {num_trees} TREES")
    print(f"{'=' * 60}")

    # STEP 1: Initialize flower library (ONCE!)
    print("\n[1/4] Generating accurate flower library...")
    flower_library = AccurateFlowerLibrary()
    flower_library.generate(num_variants=50)

    os.makedirs(output_folder, exist_ok=True)
    all_trees = []

    # STEP 2: Generate each tree
    for tree_id in range(num_trees):
        print(f"\n[2/4] Generating tree {tree_id + 1}/{num_trees}...")

        # Generate tree structure (using Sapling or your method)
        bpy.ops.curve.tree_add(
            bevel=True,
            prune=False,
            showLeaves=False,
            scale=2.0,
            scaleV=0.2,
            levels=3,
            branches=[0, 30, 10, 5],
            seed=tree_id,
        )

        tree_obj = bpy.context.active_object
        tree_obj.name = f"AppleTree_{tree_id:03d}"

        # Convert to mesh
        bpy.ops.object.convert(target="MESH")

        # STEP 3: Place flowers
        print(f"[3/4] Placing flowers on tree {tree_id + 1}...")

        target_clusters = flowers_per_tree // 5  # ~5 flowers per cluster

        flowers = place_accurate_flowers_on_tree(
            tree_obj,
            flower_library,
            target_clusters=target_clusters,
            cluster_size_range=(4, 6),
        )

        # STEP 4: Export
        print(f"[4/4] Exporting tree {tree_id + 1}...")

        # Select tree and flowers
        bpy.ops.object.select_all(action="DESELECT")
        tree_obj.select_set(True)
        for flower in flowers:
            flower.select_set(True)

        # Export
        output_path = os.path.join(output_folder, f"tree_{tree_id:03d}.blend")
        bpy.ops.wm.save_as_mainfile(filepath=output_path, copy=True)

        # Export annotations (positions, bounding boxes)
        export_flower_annotations(
            tree_obj, flowers, os.path.join(output_folder, f"tree_{tree_id:03d}.json")
        )

        all_trees.append({"tree": tree_obj, "flowers": flowers, "id": tree_id})

        print(f"✓ Tree {tree_id + 1} complete: {len(flowers)} flowers")

    print(f"\n{'=' * 60}")
    print("DATASET GENERATION COMPLETE")
    print(f"{'=' * 60}")
    print(f"Generated: {num_trees} trees")
    print(f"Total flowers: {sum(len(t['flowers']) for t in all_trees)}")
    print(f"Output folder: {output_folder}")

    return all_trees


def export_flower_annotations(tree_obj, flowers, output_path):
    """
    Export flower positions and metadata for training
    Format compatible with Detectron2/COCO
    """

    import json

    annotations = {
        "tree_name": tree_obj.name,
        "num_flowers": len(flowers),
        "flowers": [],
    }

    for i, flower in enumerate(flowers):
        world_pos = flower.matrix_world.translation

        # Get bounding box in world space
        bbox_corners = [
            flower.matrix_world @ Vector(corner) for corner in flower.bound_box
        ]

        min_x = min(c.x for c in bbox_corners)
        max_x = max(c.x for c in bbox_corners)
        min_y = min(c.y for c in bbox_corners)
        max_y = max(c.y for c in bbox_corners)
        min_z = min(c.z for c in bbox_corners)
        max_z = max(c.z for c in bbox_corners)

        # Determine flower stage from name/properties
        is_king = "K" in flower.name

        annotations["flowers"].append(
            {
                "id": i,
                "name": flower.name,
                "position": [world_pos.x, world_pos.y, world_pos.z],
                "bbox_3d": {
                    "min": [min_x, min_y, min_z],
                    "max": [max_x, max_y, max_z],
                    "center": [
                        (min_x + max_x) / 2,
                        (min_y + max_y) / 2,
                        (min_z + max_z) / 2,
                    ],
                    "size": [max_x - min_x, max_y - min_y, max_z - min_z],
                },
                "rotation": list(flower.rotation_euler),
                "scale": list(flower.scale),
                "is_king_bloom": is_king,
                "cluster_id": int(flower.name.split("_C")[1].split("_")[0])
                if "_C" in flower.name
                else -1,
            }
        )

    with open(output_path, "w") as f:
        json.dump(annotations, f, indent=2)

    print(f"  Saved annotations: {output_path}")


# ============================================================================
# USAGE EXAMPLE
# ============================================================================


def example_usage():
    """
    Example: Generate 3 trees for testing
    """

    # Option 1: Quick test - single tree
    print("Option 1: Single tree test")
    library = AccurateFlowerLibrary()
    library.generate(num_variants=30)

    # Generate one tree
    bpy.ops.curve.tree_add(scale=2.0, seed=42)
    bpy.ops.object.convert(target="MESH")
    tree = bpy.context.active_object

    flowers = place_accurate_flowers_on_tree(tree, library, target_clusters=12)
    print(f"Test complete: {len(flowers)} flowers placed")

    # Option 2: Batch generation for dataset
    # Uncomment to run:
    # trees = generate_training_dataset(
    #     num_trees=10,
    #     flowers_per_tree=60,
    #     output_folder='./oskar_training_data'
    # )


if __name__ == "__main__":
    example_usage()
