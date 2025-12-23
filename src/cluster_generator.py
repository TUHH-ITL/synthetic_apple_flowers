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


def create_realistic_cluster(flower_library, base_position, cluster_size=5):
    """
    Create realistic apple flower cluster

    Biology:
    - 4-6 flowers per cluster (typically 5)
    - King bloom in center (larger, opens FIRST)
    - King bloom is at least as developed as other flowers (or more)
    - Secondary flowers arranged around king
    - Tight spacing (~30mm cluster diameter)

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

    # 3. Create king bloom (central, 20% larger)
    king_data = {
        "position": base_position["position"].copy(),
        "variant": flower_library.get_random_variant(king_stage),
        "is_king_bloom": True,
        "scale": 1.2,  # 20% larger
        "rotation_offset": Vector((0, 0, 0)),
        "stage": king_stage,
    }
    cluster.append(king_data)

    # 4. Create secondary flowers (arranged around king)
    cluster_radius = 0.030  # 30mm = 3cm (realistic cluster size)

    for i, stage in enumerate(secondary_stages):
        # Arrange in circle around king
        angle = (i / (cluster_size - 1)) * 2 * math.pi
        angle += random.uniform(-0.2, 0.2)  # Slight irregularity

        # Offset from king bloom
        offset = Vector(
            (
                cluster_radius * math.cos(angle),
                cluster_radius * math.sin(angle),
                random.uniform(-0.005, 0.005),  # Slight height variation (5mm)
            )
        )

        secondary_data = {
            "position": base_position["position"] + offset,
            "variant": flower_library.get_random_variant(stage),
            "is_king_bloom": False,
            "scale": 1.0,
            "rotation_offset": Vector(
                (
                    random.uniform(-0.2, 0.2),
                    random.uniform(-0.2, 0.2),
                    angle,  # Each flower slightly rotated around stem
                )
            ),
            "stage": stage,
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

    # Deep copy all children
    for child in original_root.children:
        child_copy = child.copy()
        child_copy.data = child.data  # Share mesh data (memory efficient!)
        bpy.context.collection.objects.link(child_copy)
        child_copy.parent = flower_instance

    bpy.context.collection.objects.link(flower_instance)
    flower_instance.hide_set(False)

    # Position
    flower_instance.location = position_data["position"]

    # Rotation - align with branch direction
    if "direction" in position_data:
        direction = position_data["direction"]
        # Point flower stem along branch
        flower_instance.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()

    # Add rotation offset from cluster placement
    if "rotation_offset" in position_data:
        flower_instance.rotation_euler.rotate(Euler(position_data["rotation_offset"]))

    # Random rotation around stem
    flower_instance.rotation_euler.rotate(
        Euler(
            (
                random.uniform(-0.15, 0.15),
                random.uniform(-0.15, 0.15),
                random.uniform(0, 2 * math.pi),
            )
        )
    )

    # Scale (king blooms are larger)
    scale = position_data.get("scale", 1.0)
    scale *= random.uniform(0.95, 1.05)  # ±5% variation
    flower_instance.scale = (scale, scale, scale)

    # Parent to tree
    if parent_tree:
        flower_instance.parent = parent_tree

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
