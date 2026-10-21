import math
import random

import bpy
from mathutils import Vector

from .flower_generator import generate_flower_library

DEBUG = False


class FlowerLibrary:
    """Wrapper for flower library."""

    def __init__(self):
        self.variants = []
        self.variants_by_stage = {
            "pink_bud": [],
            "early_bloom": [],
            "full_bloom": [],
        }

    def generate(self, num_variants=50):
        """Generate library.

        Distribution:
        - pink_bud: 10 (20%) - closed buds
        - early_bloom: 20 (40%) - target for thinning detection
        - full_bloom: 20 (40%) - fully open
        """
        print(f"\n{'=' * 60}")
        print("GENERATING FLOWER LIBRARY")
        print(f"{'=' * 60}")

        self.variants = generate_flower_library(num_variants=num_variants)

        for variant in self.variants:
            stage = variant["params"]["stage"]
            if stage in self.variants_by_stage:
                self.variants_by_stage[stage].append(variant)

        print(f"\nGenerated {len(self.variants)} flowers:")
        for stage, variants in self.variants_by_stage.items():
            print(f"  {stage:15s}: {len(variants):3d} variants")

        return self.variants

    def get_random_variant(self, stage_preference=None):
        """Get random variant, optionally filtered by stage.

        Args:
            stage_preference: 'pink_bud', 'early_bloom', 'full_bloom', or None
        """
        if stage_preference and stage_preference in self.variants_by_stage:
            candidates = self.variants_by_stage[stage_preference]
            if candidates:
                return random.choice(candidates)

        return random.choice(self.variants)

    def get_king_bloom_variant(self, min_stage="pink_bud"):
        """Return a variant at least as developed as min_stage.

        The king bloom opens first, so it is always >= other flowers in the cluster.

        Args:
            min_stage: Minimum development stage for king bloom
        """
        stage_order = ["pink_bud", "early_bloom", "full_bloom"]
        min_stage_idx = stage_order.index(min_stage)

        valid_stages = stage_order[min_stage_idx:]

        candidates = []
        for stage in valid_stages:
            candidates.extend(self.variants_by_stage.get(stage, []))

        if not candidates:
            return random.choice(self.variants)

        return random.choice(candidates)


def get_pedicel_length(variant_data):
    """Extract the pedicel (stem) length from a flower variant.

    The pedicel extends downward from z=0, so length is read from the bounding box Z extent.

    Args:
        variant_data: Flower variant dict with 'parts' containing 'pedicel'

    Returns:
        Pedicel length in Blender units (mm)
    """
    pedicel = variant_data["parts"]["pedicel"]
    bbox = pedicel.bound_box
    min_z = min(v[2] for v in bbox)
    max_z = max(v[2] for v in bbox)
    return abs(max_z - min_z)


# Stage odds for the flowers around the king bloom. These, not the flower
# library's own stage split, set how many buds an orchard carries: the library
# only decides which shapes each stage can draw from. At the original 50 % bud
# weight about 42 % of placed flowers were buds and 36-40 % of rendered
# instances, against an estimated 12-20 % in the real Basler tiles.
SECONDARY_STAGE_WEIGHTS = {"pink_bud": 0.50, "early_bloom": 0.45, "full_bloom": 0.05}


def set_secondary_bud_weight(weight):
    """Set the secondary flowers' bud odds, keeping early:full bloom at 9:1."""
    rest = 1.0 - weight
    SECONDARY_STAGE_WEIGHTS.update(
        {"pink_bud": weight, "early_bloom": rest * 0.9, "full_bloom": rest * 0.1},
    )


def create_realistic_cluster(flower_library, base_position, cluster_size=5):
    """Create a realistic apple flower cluster.

    Biology:
    - 4-6 flowers per cluster (typically 5)
    - King bloom in center (larger, opens FIRST)
    - King bloom is at least as developed as other flowers (or more)
    - Secondary flowers arranged around king
    - Tight spacing (~30mm cluster diameter)
    - Stems (pedicels) converge at branch attachment point
    - King bloom points away from branch (not straight up!)

    Args:
        flower_library: FlowerLibrary instance
        base_position: Dict with 'position', 'direction', 'branch_level'
        cluster_size: Number of flowers (4-6)

    Returns:
        List of flower instance data dicts
    """
    cluster = []

    stage_weights = SECONDARY_STAGE_WEIGHTS

    secondary_stages = random.choices(
        list(stage_weights.keys()),
        weights=list(stage_weights.values()),
        k=cluster_size - 1,
    )

    stage_order = ["pink_bud", "early_bloom", "full_bloom"]
    most_advanced_secondary = max(
        secondary_stages,
        key=lambda s: stage_order.index(s),
    )

    # 60% chance king is same stage as most advanced secondary, 40% chance it's further along.
    if random.random() < 0.6:
        king_stage = most_advanced_secondary
    else:
        king_stage_idx = stage_order.index(most_advanced_secondary)
        if king_stage_idx < len(stage_order) - 1:
            king_stage = random.choice(stage_order[king_stage_idx + 1 :])
        else:
            king_stage = most_advanced_secondary

    branch_direction = base_position["direction"].normalized()

    if abs(branch_direction.z) < 0.9:
        tangent = Vector((0, 0, 1)).cross(branch_direction).normalized()
    else:
        tangent = Vector((1, 0, 0)).cross(branch_direction).normalized()

    binormal = branch_direction.cross(tangent).normalized()

    theta = random.uniform(0, 2 * math.pi)
    tilt_angle = random.uniform(math.radians(30), math.radians(70))

    along_branch = math.cos(tilt_angle)
    perp_magnitude = math.sin(tilt_angle)

    perp_x = perp_magnitude * math.cos(theta)
    perp_y = perp_magnitude * math.sin(theta)

    king_bloom_direction = (
        branch_direction * along_branch + tangent * perp_x + binormal * perp_y
    ).normalized()

    king_variant = flower_library.get_random_variant(king_stage)
    king_pedicel_length = get_pedicel_length(king_variant)
    king_scale = 1.2 * random.uniform(0.95, 1.05)

    stem_attachment_point = base_position["position"].copy()

    scaled_king_pedicel_length = king_pedicel_length * king_scale

    king_receptacle_position = stem_attachment_point + (
        king_bloom_direction * scaled_king_pedicel_length
    )

    if DEBUG:
        print(f"  DEBUG: Attachment point: {stem_attachment_point}")
        print(f"  DEBUG: King receptacle: {king_receptacle_position}")
        print(
            f"  DEBUG: Branch dir: {branch_direction}, King dir: {king_bloom_direction}",
        )

    king_data = {
        "position": king_receptacle_position,
        "variant": king_variant,
        "is_king_bloom": True,
        "scale": king_scale,
        "rotation_offset": Vector((0, 0, 0)),
        "stage": king_stage,
        "stem_direction": -king_bloom_direction,
    }
    cluster.append(king_data)

    if abs(king_bloom_direction.z) < 0.9:
        local_tangent = Vector((0, 0, 1)).cross(king_bloom_direction).normalized()
    else:
        local_tangent = Vector((1, 0, 0)).cross(king_bloom_direction).normalized()

    local_binormal = king_bloom_direction.cross(local_tangent).normalized()

    cluster_radius = 30.0  # 30mm = 3cm spacing at flower head level (1 BU = 1mm)

    for i, stage in enumerate(secondary_stages):
        angle = (i / (cluster_size - 1)) * 2 * math.pi
        angle += random.uniform(-0.2, 0.2)

        secondary_variant = flower_library.get_random_variant(stage)
        secondary_pedicel_length = get_pedicel_length(secondary_variant)

        secondary_scale = 1.0 * random.uniform(0.95, 1.05)
        scaled_secondary_pedicel_length = secondary_pedicel_length * secondary_scale

        radial_variation = random.uniform(0.85, 1.15)
        radius = cluster_radius * radial_variation

        perp_offset = local_tangent * (
            radius * math.cos(angle)
        ) + local_binormal * (radius * math.sin(angle))

        axial_offset = king_bloom_direction * random.uniform(-10.0, -5.0)

        jitter = Vector(
            (
                random.uniform(-3.0, 3.0),
                random.uniform(-3.0, 3.0),
                random.uniform(-3.0, 3.0),
            ),
        )

        target_head_position = (
            king_receptacle_position + perp_offset + axial_offset + jitter
        )

        direction_from_attachment = target_head_position - stem_attachment_point
        stem_direction_normalized = direction_from_attachment.normalized()

        receptacle_position = stem_attachment_point + (
            stem_direction_normalized * scaled_secondary_pedicel_length
        )

        stem_direction = -stem_direction_normalized

        if DEBUG:
            print(
                f"  DEBUG: Secondary {i}: Target head at {target_head_position}, receptacle at {receptacle_position}, stem length: {scaled_secondary_pedicel_length:.1f}mm (scale: {secondary_scale:.2f}), stem dir: {stem_direction}",
            )

        secondary_data = {
            "position": receptacle_position,
            "variant": secondary_variant,
            "is_king_bloom": False,
            "scale": secondary_scale,
            "rotation_offset": Vector((0.0, 0.0, angle)),
            "stage": stage,
            "stem_direction": stem_direction,
        }
        cluster.append(secondary_data)

    return cluster


def create_flower_instance(variant_data, position_data, parent_tree=None):
    """Instance a flower at a position.

    Args:
        variant_data: Flower variant from library
        position_data: Position/rotation data
        parent_tree: Tree object to parent to

    Returns:
        Instanced flower root object
    """
    original_root = variant_data["root"]

    flower_instance = original_root.copy()

    # The original template flower may have a parent; copy() preserves it, which
    # would offset the world position. Clear it explicitly.
    flower_instance.parent = None

    for child in original_root.children:
        child_copy = child.copy()
        if child.type == "MESH" and child.data:
            child_copy.data = child.data.copy()
        else:
            child_copy.data = child.data
        bpy.context.collection.objects.link(child_copy)
        child_copy.parent = flower_instance

    bpy.context.collection.objects.link(flower_instance)
    flower_instance.hide_set(False)

    flower_instance.location = position_data["position"]

    # The flower model has its pedicel extending in -Z from the receptacle (origin).
    # Rotate so the pedicel points in the correct stem direction.
    if "stem_direction" in position_data:
        stem_dir = position_data["stem_direction"]
        default_down = Vector((0, 0, -1))
        rotation_quat = default_down.rotation_difference(stem_dir)
        flower_instance.rotation_euler = rotation_quat.to_euler()
    elif "direction" in position_data:
        direction = position_data["direction"]
        default_down = Vector((0, 0, -1))
        rotation_quat = default_down.rotation_difference(direction)
        flower_instance.rotation_euler = rotation_quat.to_euler()

    scale = position_data.get("scale", 1.0)
    flower_instance.scale = (scale, scale, scale)

    if parent_tree:
        flower_instance.parent = parent_tree

    bpy.context.view_layer.update()

    return flower_instance


def place_flowers_on_tree(
    tree_obj,
    flower_library,
    target_clusters=15,
    cluster_size_range=(4, 6),
):
    """Place flower clusters on a tree.

    Args:
        tree_obj: Tree mesh object (from Sapling or custom)
        flower_library: FlowerLibrary instance
        target_clusters: Number of flower clusters
        cluster_size_range: (min, max) flowers per cluster

    Returns:
        List of all flower instance objects
    """
    print(f"\n{'=' * 60}")
    print("PLACING FLOWERS ON TREE")
    print(f"{'=' * 60}")

    from .branch_placement import (
        analyze_tree_branches,
        sample_positions_along_branches,
    )

    branches = analyze_tree_branches(tree_obj)

    base_positions = sample_positions_along_branches(
        branches,
        num_positions=target_clusters,
        distribution="endpoint_biased",
    )

    print(f"Found {len(base_positions)} cluster positions")

    all_flowers = []
    total_flowers = 0

    for cluster_idx, base_pos in enumerate(base_positions):
        sizes = list(range(cluster_size_range[0], cluster_size_range[1] + 1))
        cluster_size = random.choice(sizes)

        cluster_flowers = create_realistic_cluster(
            flower_library,
            base_pos,
            cluster_size,
        )

        for flower_data in cluster_flowers:
            flower_instance = create_flower_instance(
                flower_data["variant"],
                flower_data,
                parent_tree=tree_obj,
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


def generate_training_dataset(
    num_trees=10,
    flowers_per_tree=60,
    output_folder="./output",
) -> list:
    import os

    print(f"\n{'=' * 60}")
    print(f"GENERATING TRAINING DATASET: {num_trees} TREES")
    print(f"{'=' * 60}")

    print("\n[1/4] Generating flower library...")
    flower_library = FlowerLibrary()
    flower_library.generate(num_variants=50)

    os.makedirs(output_folder, exist_ok=True)
    all_trees = []

    for tree_id in range(num_trees):
        print(f"\n[2/4] Generating tree {tree_id + 1}/{num_trees}...")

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

        bpy.ops.object.convert(target="MESH")

        print(f"[3/4] Placing flowers on tree {tree_id + 1}...")

        target_clusters = flowers_per_tree // 5

        flowers = place_flowers_on_tree(
            tree_obj,
            flower_library,
            target_clusters=target_clusters,
            cluster_size_range=(4, 6),
        )

        print(f"[4/4] Exporting tree {tree_id + 1}...")

        bpy.ops.object.select_all(action="DESELECT")
        tree_obj.select_set(True)
        for flower in flowers:
            flower.select_set(True)

        output_path = os.path.join(output_folder, f"tree_{tree_id:03d}.blend")
        bpy.ops.wm.save_as_mainfile(filepath=output_path, copy=True)

        export_flower_annotations(
            tree_obj,
            flowers,
            os.path.join(output_folder, f"tree_{tree_id:03d}.json"),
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
    """Export flower positions and metadata in Detectron2/COCO-compatible format."""
    import json

    annotations = {
        "tree_name": tree_obj.name,
        "num_flowers": len(flowers),
        "flowers": [],
    }

    for i, flower in enumerate(flowers):
        world_pos = flower.matrix_world.translation

        bbox_corners = [
            flower.matrix_world @ Vector(corner) for corner in flower.bound_box
        ]

        min_x = min(c.x for c in bbox_corners)
        max_x = max(c.x for c in bbox_corners)
        min_y = min(c.y for c in bbox_corners)
        max_y = max(c.y for c in bbox_corners)
        min_z = min(c.z for c in bbox_corners)
        max_z = max(c.z for c in bbox_corners)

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
            },
        )

    with open(output_path, "w") as f:
        json.dump(annotations, f, indent=2)

    print(f"  Saved annotations: {output_path}")


def example_usage():
    """Generate a single test tree."""
    library = FlowerLibrary()
    library.generate(num_variants=30)

    bpy.ops.curve.tree_add(scale=2.0, seed=42)
    bpy.ops.object.convert(target="MESH")
    tree = bpy.context.active_object

    flowers = place_flowers_on_tree(tree, library, target_clusters=12)
    print(f"Test complete: {len(flowers)} flowers placed")


if __name__ == "__main__":
    example_usage()
