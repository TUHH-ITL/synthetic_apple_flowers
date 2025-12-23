"""
Main Dataset Generation Script
Generates multiple trees with accurate flowers for OSKAR training
"""

import bpy
import sys
import os
from pathlib import Path

# Add package to Python path
project_root = Path(bpy.data.filepath).parent
package_path = project_root
if str(package_path) not in sys.path:
    sys.path.insert(0, str(package_path))

# Now import your package
from src import (
    AccurateFlowerLibrary,
    place_accurate_flowers_on_tree
)

# ============================================================================
# CONFIGURATION
# ============================================================================

CONFIG = {
    # Dataset size
    'num_trees': 100,
    'flowers_per_tree': 60,  # Approximate (clusters of 4-6)
    
    # Tree parameters
    'tree_height': 2.0,      # meters (your 2m requirement)
    'tree_seed_start': 42,   # For reproducibility
    
    # Flower parameters
    'num_flower_variants': 50,
    'target_clusters': 12,   # ~12 clusters × 5 flowers = 60 total
    
    # Output
    'output_dir': project_root / 'output',
    'export_blend': True,
    'export_annotations': True,
    'export_preview_images': False,  # Set True if you want renders
}


# ============================================================================
# DATASET GENERATION
# ============================================================================

def setup_output_directories():
    """Create output directory structure"""
    
    output_dir = CONFIG['output_dir']
    
    dirs = {
        'trees': output_dir / 'trees',
        'annotations': output_dir / 'annotations',
        'renders': output_dir / 'renders',
    }
    
    for dir_path in dirs.values():
        dir_path.mkdir(parents=True, exist_ok=True)
    
    return dirs


def clear_scene():
    """Remove all objects from scene"""
    
    bpy.ops.object.select_all(action='SELECT')
    bpy.ops.object.delete()


def generate_tree(tree_id):
    """
    Generate a single tree using Sapling addon
    
    Args:
        tree_id: Unique tree identifier
    
    Returns:
        Tree object
    """
    
    seed = CONFIG['tree_seed_start'] + tree_id
    
    # Generate tree with Sapling
    bpy.ops.curve.tree_add(
        bevel=True,
        prune=False,
        showLeaves=False,  # We'll add flowers instead
        
        # Size
        scale=CONFIG['tree_height'],
        scaleV=0.2,  # Height variation
        
        # Branch structure
        levels=3,              # Branch generations
        branches=[0, 30, 10, 5],  # Branches per level
        
        # Randomization
        seed=seed,
        
        # You can add more Sapling parameters here
        # See Sapling docs for full list
    )
    
    tree_obj = bpy.context.active_object
    tree_obj.name = f"AppleTree_{tree_id:03d}"
    
    # Convert to mesh
    bpy.ops.object.convert(target='MESH')
    
    return tree_obj


def export_tree(tree_obj, flowers, tree_id, output_dirs):
    """
    Export tree and annotations
    
    Args:
        tree_obj: Tree mesh object
        flowers: List of flower objects
        tree_id: Tree identifier
        output_dirs: Dict of output directories
    """
    
    # Select tree and flowers
    bpy.ops.object.select_all(action='DESELECT')
    tree_obj.select_set(True)
    for flower in flowers:
        flower.select_set(True)
    
    # Export .blend file
    if CONFIG['export_blend']:
        blend_path = output_dirs['trees'] / f"tree_{tree_id:03d}.blend"
        bpy.ops.wm.save_as_mainfile(filepath=str(blend_path), copy=True)
        print(f"  Saved: {blend_path.name}")
    
    # Export annotations
    if CONFIG['export_annotations']:
        from src.cluster_generator import export_flower_annotations
        json_path = output_dirs['annotations'] / f"tree_{tree_id:03d}.json"
        export_flower_annotations(tree_obj, flowers, str(json_path))


def main():
    """Main dataset generation workflow"""
    
    print("\n" + "="*70)
    print("OSKAR APPLE TREE DATASET GENERATION")
    print("="*70)
    
    # Setup
    print("\n[1/5] Setting up directories...")
    output_dirs = setup_output_directories()
    print(f"  Output: {CONFIG['output_dir']}")
    
    # Generate flower library (ONCE for all trees!)
    print("\n[2/5] Generating flower library...")
    flower_library = AccurateFlowerLibrary()
    flower_library.generate(num_variants=CONFIG['num_flower_variants'])
    print(f"  Generated {CONFIG['num_flower_variants']} flower variants")
    
    # Generate each tree
    print(f"\n[3/5] Generating {CONFIG['num_trees']} trees...")
    
    for tree_id in range(CONFIG['num_trees']):
        print(f"\n  Tree {tree_id+1}/{CONFIG['num_trees']}")
        
        # Clear previous tree
        clear_scene()
        
        # Generate tree
        print(f"    Generating tree structure...")
        tree_obj = generate_tree(tree_id)
        
        # Place flowers
        print(f"    Placing flowers...")
        flowers = place_accurate_flowers_on_tree(
            tree_obj,
            flower_library,
            target_clusters=CONFIG['target_clusters']
        )
        print(f"    ✓ {len(flowers)} flowers placed")
        
        # Export
        print(f"    Exporting...")
        export_tree(tree_obj, flowers, tree_id, output_dirs)
        
        # Progress
        progress = (tree_id + 1) / CONFIG['num_trees'] * 100
        print(f"  Progress: {progress:.1f}%")
    
    # Summary
    print("\n" + "="*70)
    print("DATASET GENERATION COMPLETE!")
    print("="*70)
    print(f"Trees generated: {CONFIG['num_trees']}")
    print(f"Output location: {CONFIG['output_dir']}")
    print(f"  - .blend files: {output_dirs['trees']}")
    print(f"  - Annotations: {output_dirs['annotations']}")
    
    total_flowers = CONFIG['num_trees'] * CONFIG['flowers_per_tree']
    print(f"\nTotal flowers: ~{total_flowers:,}")
    print(f"Unique variants: {CONFIG['num_flower_variants']}")
    print(f"Instance ratio: {total_flowers / CONFIG['num_flower_variants']:.0f}:1")


if __name__ == "__main__":
    main()
