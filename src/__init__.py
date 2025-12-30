"""
OSKAR Tree Generation Package
Botanically accurate apple tree and flower generation for ML training
"""

__version__ = "0.1.0"
__author__ = "Markus Knitt"

from .branch_placement import analyze_tree_branches, sample_positions_along_branches
from .cluster_generator import (
    AccurateFlowerLibrary,
    create_realistic_cluster,
    instance_accurate_flower,
    place_accurate_flowers_on_tree,
)

# Import main components for easy access
from .flower_generator import AppleFlowerSpec, generate_accurate_library

# Import material setup functions
from .material_setup import (
    assign_materials_to_tree,
    create_bark_material,
    create_leaf_material,
    create_petal_material,
)

# Import UV mapping functions
from .uv_mapping import apply_leaf_uv_mapping, get_leaf_uv_rect, print_uv_mapping_info
from .petal_uv_mapping import (
    apply_petal_uv_planar,
    apply_petal_uv_to_flower,
    get_petal_uv_rect,
    print_petal_uv_info,
)

# Define what's available when doing: from oskar_trees import *
__all__ = [
    # Flower generation
    "generate_accurate_library",
    "AppleFlowerSpec",
    # Branch placement
    "analyze_tree_branches",
    "sample_positions_along_branches",
    # Cluster generation
    "AccurateFlowerLibrary",
    "create_realistic_cluster",
    "place_accurate_flowers_on_tree",
    "instance_accurate_flower",
    # Material setup
    "create_bark_material",
    "create_leaf_material",
    "create_petal_material",
    "assign_materials_to_tree",
    # UV mapping
    "apply_leaf_uv_mapping",
    "get_leaf_uv_rect",
    "print_uv_mapping_info",
    "apply_petal_uv_planar",
    "apply_petal_uv_to_flower",
    "get_petal_uv_rect",
    "print_petal_uv_info",
]

print(f"Blooming Apple Trees Generation package v{__version__} loaded")
