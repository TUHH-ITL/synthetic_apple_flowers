# Blooming Apple Tree Generation

Botanically accurate apple tree and flower generation for machine learning training data. Designed for the OSKAR robotic apple flower detection and thinning project.

## Overview

This system generates synthetic training data of apple trees with realistic flower placement for computer vision tasks. Features include:

- **Botanically Accurate Flowers**: Real-world measurements (18-25mm petals, 4-7mm stamens, 30-45mm diameter)
- **Three Growth Stages**: Pink bud, early bloom, and full bloom
- **Realistic Clustering**: 4-6 flowers per cluster with king bloom hierarchy
- **Automatic Placement**: Intelligent branch analysis for natural distribution
- **Batch Generation**: Efficient creation of large training datasets

## Requirements

- **Blender 3.0+** (with Sapling Tree Gen addon enabled)
- **Python 3.10+** (bundled with Blender)
- **~5GB disk space** for 100 trees with flowers

## Setup

### 1. Clone or Download Project

```bash
git clone <repository-url>
cd blooming-apple-tree-generation
```

### 2. Open in Blender

1. Launch Blender
2. Open `tree_generation.blend`
3. Save file to ensure project paths are set correctly

### 3. Enable Sapling Addon

1. Edit → Preferences → Add-ons
2. Search for "Sapling Tree Gen"
3. Enable the checkbox
4. Close preferences

### 4. Verify Package Structure

Ensure your directory matches the structure above, with `src/` containing all Python modules.

## Quick Start

### Test with Single Tree (Recommended First Step)

1. Open `tree_generation.blend` in Blender
2. Switch to **Scripting** workspace
3. Open `scripts/test_single_tree.py` in Text Editor
4. Click **Run Script** (or press `Alt+P`)
5. Verify tree with ~60 flowers appears in 3D viewport

**Expected output:**
```
SINGLE TREE TEST
================
1. Generating flower library (30 variants)...
2. Generating tree...
3. Placing flowers...

TEST COMPLETE!
Flowers placed: 62
Check 3D viewport to verify placement
```

### Generate Full Dataset

1. Open `scripts/generate_dataset.py`
2. Review/adjust `CONFIG` settings (see Configuration section)
3. Run script (`Alt+P`)
4. Wait for completion (~50-70 minutes for 100 trees)
5. Check `output/` folder for results

## Configuration

Edit `CONFIG` dict in `scripts/generate_dataset.py`:

```python
CONFIG = {
    # Dataset size
    'num_trees': 100,              # Total trees to generate
    'flowers_per_tree': 60,        # Approximate flowers per tree
    
    # Tree parameters
    'tree_height': 2.0,            # Maximum height in meters
    'tree_seed_start': 42,         # Random seed for reproducibility
    
    # Flower parameters
    'num_flower_variants': 50,     # Unique flower models in library
    'target_clusters': 12,         # Flower clusters per tree (~5 flowers each)
    
    # Output options
    'output_dir': project_root / 'output',
    'export_blend': True,          # Save .blend files
    'export_annotations': True,    # Save JSON annotations
    'export_preview_images': False, # Generate preview renders (slow)
}
```

### Key Parameters

| Parameter | Description | Recommended |
|-----------|-------------|-------------|
| `num_trees` | Total trees to generate | 100-500 for training |
| `tree_height` | Max tree height (meters) | 2.0 (matches OSKAR specs) |
| `num_flower_variants` | Unique flower models | 30-50 for variety |
| `target_clusters` | Clusters per tree | 10-15 (→ 50-75 flowers) |

## Output Format

### Generated Files

Each tree generates:
- **`tree_XXX.blend`**: Complete tree with flowers
- **`tree_XXX.json`**: Annotations with flower positions

### Annotation Format

```json
{
  "tree_name": "AppleTree_042",
  "num_flowers": 62,
  "flowers": [
    {
      "id": 0,
      "name": "Flower_C03_K",
      "position": [0.123, -0.456, 1.234],
      "bbox_3d": {
        "min": [0.10, -0.47, 1.21],
        "max": [0.15, -0.44, 1.26],
        "center": [0.125, -0.455, 1.235],
        "size": [0.05, 0.03, 0.05]
      },
      "rotation": [0.1, 0.2, 1.57],
      "scale": [1.2, 1.2, 1.2],
      "is_king_bloom": true,
      "cluster_id": 3
    },
    // ... more flowers
  ]
}
```

## Flower Biology Details

### Growth Stages

| Stage | Description | Distribution | Appearance |
|-------|-------------|--------------|------------|
| **Pink Bud** | Closed buds | 20% | Deep pink/red, compact |
| **Early Bloom** | Opening flowers | 40% | Light pink, partially open |
| **Full Bloom** | Fully open | 40% | White/pale pink, spread petals |

### Cluster Structure

- **4-6 flowers per cluster** (typically 5)
- **King bloom**: Central flower, 20% larger, opens first
- **King bloom hierarchy**: Always at least as developed as secondary flowers
- **Spacing**: ~30mm cluster diameter (biologically accurate)

### Morphological Accuracy

All dimensions based on real *Malus domestica* measurements:

- Petal length: 18-25mm
- Petal width: 10-18mm
- Flower diameter: 30-45mm (open)
- Stamen count: 15-25
- Filament length: 4-7mm
- Anther length: 1.5-2.5mm

## Performance

### Generation Time

| Task | Time | Notes |
|------|------|-------|
| Flower library (50 variants) | 2-5 min | Once per session |
| Single tree generation | 20-40 sec | Structure + flowers + export |
| 100 trees | 35-70 min | Can run overnight |

### Memory Usage

| Component | Size | Details |
|-----------|------|---------|
| Flower library (50 variants) | ~20-30 MB | Generated once, reused |
| Single tree with 60 flowers | ~2-3 MB | Instances share meshes |
| 100 trees dataset | ~250 MB | Very memory efficient |

## Troubleshooting

### Error: "No module named 'src'"

**Problem:** Python can't find the package
**Solution:** Ensure `tree_generation.blend` is saved in project root, same level as `src/` folder

### Error: "Please save the .blend file first!"

**Problem:** Blender file path not set
**Solution:** File → Save, ensure saved in `blooming-apple-tree-generation/` root

### No flowers appear on tree

**Problem:** Branch analysis found no suitable positions
**Solution:** 
- Check tree has branches (not just trunk)
- Verify tree is converted to mesh (`bpy.ops.object.convert(target='MESH')`)
- Adjust `min_branch_level` in branch analysis (default: 0.3)

### Script runs but nothing happens

**Problem:** Might be running in wrong context
**Solution:** 
- Check Python console for errors (Window → Toggle System Console)
- Verify all required modules imported without errors

### "King bloom" errors in console

**Problem:** Flower variant library empty
**Solution:** Check flower library generated successfully before tree generation

## Integration with OSKAR Pipeline

### For Detectron2 Training

Annotations are compatible with common formats. Convert to COCO format:

```python
# Example conversion (add to your pipeline)
import json

def convert_to_coco(annotation_path):
    with open(annotation_path) as f:
        data = json.load(f)
    
    coco_format = {
        "images": [...],
        "annotations": [...],
        "categories": [
            {"id": 1, "name": "apple_flower"},
            {"id": 2, "name": "king_bloom"}
        ]
    }
    # Convert flower positions to COCO bbox format
    # ...
```

### Camera Placement

For realistic robot viewpoint:

```python
# Add to generation script
camera_distance = 3.0  # meters
camera_height = 1.0    # meter (robot camera height)
num_views = 8          # Multiple angles per tree
```

## Development

### Package Structure

The `src/` package uses standard Python imports:

```python
# In any script:
from src import AccurateFlowerLibrary
from src import place_accurate_flowers_on_tree
from src.flower_generator import AppleFlowerSpec
```

### Adding Features

1. **New flower stage**: Edit `flower_generator.py` → `generate_flower_params()`
2. **Different tree shapes**: Adjust Sapling parameters in `generate_tree()`
3. **Custom placement**: Modify `sample_positions_along_branches()` distribution

## Citation

If you use this system in your research, please cite:

```bibtex
@software{blooming_apple_trees,
  title = {Blooming Apple Tree Generation},
  author = {OSKAR Project},
  year = {2025},
  note = {Synthetic training data generation for robotic apple flower detection}
}
```

## License

[Add your license here]

## Contact

For questions or issues:
- Open an issue on GitHub
- Contact: [your-email@domain.com]

## Acknowledgments

- Flower morphology based on *Malus domestica* botanical studies
- Tree generation powered by Blender's Sapling Tree Gen addon
- Developed for the OSKAR robotic apple orchard project
