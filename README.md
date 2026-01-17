# Blooming Apple Tree Generation

Apple tree orchard generation and photorealistic dataset rendering for machine learning training data.

## Overview

This system generates synthetic training data of apple orchards with realistic flower placement and photorealistic rendering for computer vision tasks. Features include:

- **Randomized Procedural Flowers**: Real-world measurements (18-25mm petals, 4-7mm stamens, 30-45mm diameter)
- **Three Growth Stages**: Pink bud, early bloom, and full bloom
- **Realistic Clustering**: 4-6 flowers per cluster with king bloom hierarchy
- **Realistic Orchard Layout**: 4m row spacing matching real agricultural setups
- **Photorealistic Rendering**: HDRI lighting with Cycles renderer
- **Instance Segmentation**: COCO format annotations with occlusion awareness
- **Tiled Rendering**: Memory-efficient 640x640 tiles from 5328x4608 virtual resolution
- **Basler Camera**: Accurate camera specifications (13.30mm x 11.53mm sensor)

## Example Output

### RGB Render
![RGB Render](img/demo_rgb.png)

### Distance Map
![Distance Map](img/demo_distance.png)

### Segmentation Maps
| Category Segmentation | Innstance Segmentation |
|:---------------------:|:--------------------:|
| ![Category Segmap](img/demo_segmap_by_category.png) | ![Colored Segmap](img/demo_segmap_colored.png) |

## Requirements

- **Blender 5.0+** (with Sapling Tree Gen addon enabled)
- **Python 3.10+**
- **BlenderProc** for dataset generation
- **GPU recommended** for Cycles rendering
- **~10GB disk space** for orchards and datasets

## Setup

### 1. Clone Repository

```bash
git clone <repository-url>
cd blooming_apple_tree_generation
```

### 2. Install Dependencies

```bash
# Create virtual environment
python3 -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install BlenderProc
pip install blenderproc

# Install image processing libraries
pip install Pillow numpy opencv-python
```

### 3. Enable Blender Sapling Addon

1. Launch Blender
2. Edit → Preferences → Add-ons
3. Search for "Sapling Tree Gen"
4. Enable the checkbox
5. Close preferences

### 4. Setup HDRIs

Place HDRI environment maps (.exr files) in `assets/HDRIs/`:

- `sunny_rose_garden_4k.exr`
- `alps_field_4k.exr`
- `autumn_hill_view_4k.exr`

Free HDRIs available from: [Poly Haven](https://polyhaven.com/hdris)

## Quick Start

### Workflow Overview

```text
1. Generate Orchard → 2. Render Dataset → 3. Train Model
   (orchard.blend)      (COCO + tiles)      (Detectron2/YOLO)
```

### Step 1: Generate Orchard (One-time Setup)

Generate a realistic orchard with trees and flowers:

```bash
# IMPORTANT: Use Blender 4.2.1 for compatibility with BlenderProc
# If you have multiple Blender versions installed:
/path/to/blender-4.2.1/blender --background --python scripts/generate_orchard.py

# Or if Blender 4.2.1 is your default:
blender --background --python scripts/generate_orchard.py
```

**Output:** `orchard.blend` (reusable orchard scene with positioned flowers)

**Note:** BlenderProc uses Blender 4.2.1 internally. If you generate the orchard with a newer Blender version (5.0+), BlenderProc won't be able to load the file. Always use Blender 4.2.1 for orchard generation.

**What it does:**

- Creates 3x3 grid of apple trees (4m row spacing)
- Generates 30 flower variants (pink bud, early bloom, full bloom)
- Places ~60-80 flowers per tree in realistic clusters
- Saves complete scene to `orchard.blend`

**Time:** ~5-10 minutes

### Step 2A: Generate Tiled Dataset with BlenderProc (Recommended)

Generate COCO-format dataset with tiled rendering:

```bash
# Activate virtual environment
source .venv/bin/activate

# Run BlenderProc dataset generation
blenderproc run scripts/generate_dataset.py
```

**Output:** `dataset_blenderproc/`

- `images/` - RGB tiles (640x640)
- `distance/` - Distance maps (.npy + visualization .png)
- `coco_annotations.json` - Instance segmentation annotations
- `tile_metadata.json` - Tile positions in virtual image

**Configuration:**

- Virtual resolution: 5328x4608 (Basler camera)
- Tile size: 640x640
- Only annotates flowers in closest row
- Occlusion-aware rendering

**Time:** ~30-60 minutes for 10 camera poses

### Step 2B: Generate Full-Resolution Image + Tiles (Alternative)

For research/visualization, generate one full image and split into tiles:

```bash
# 1. Render full-resolution image
cd blooming_apple_tree_generation
blender --background --python scripts/generate_full_image.py

# 2. Split into tiles
python scripts/split_image_to_tiles.py full_tree_image.png tiles_output/
```

**Output:**

- `full_tree_image.png` - 5328x4608 full resolution
- `tiles_output/` - 640x640 tiles with metadata

**Use case:** When you need both full image and tiles from same viewpoint

### Step 3: Test with Single Tree (Development)

For testing flower placement:

```bash
blender --background --python scripts/test_single_tree.py
```

## Configuration

### Orchard Generation (`scripts/generate_orchard.py`)

```python
CONFIG = {
    # Orchard layout
    "num_rows": 3,                    # Number of rows
    "trees_per_row": 3,               # Trees per row
    "row_spacing_mm": 4000.0,         # 4m between rows
    "tree_spacing_mm": 1500.0,        # 1.5m between trees in row

    # Tree parameters
    "tree_height_mm": 2500.0,         # 2.5m max height
    "tree_seeds": [42, 43, 44],       # Random seeds for variety

    # Flower parameters
    "num_flower_variants": 30,        # Unique flower models
    "target_clusters_per_tree": 12,   # Clusters per tree (~5 flowers each)
    "flowers_per_tree": 60,           # Approximate total flowers

    # Output
    "output_file": "orchard.blend",
}
```

### Dataset Generation (`scripts/generate_dataset.py`)

```python
CONFIG = {
    # Input
    "orchard_file": "orchard.blend",

    # Dataset settings
    "num_images": 10,                 # Camera poses to generate

    # Camera (Basler specifications)
    "full_resolution": (5328, 4608),  # Virtual full resolution
    "focal_length": 6.0,              # mm (wide-angle ~100° FOV)
    "sensor_width": 13.30,            # mm
    "sensor_height": 11.53,           # mm
    "camera_distance_range": (1200.0, 2000.0),  # mm to tree
    "camera_height_range": (1000.0, 2000.0),    # mm above ground

    # Tiling
    "tile_size": 640,                 # Tile dimensions (square)
    "tile_overlap": 0,                # Overlap in pixels
    "min_flowers_per_tile": 1,        # Min flowers to render tile

    # Rendering
    "render_engine": "CYCLES",
    "samples": 128,                   # Higher = better quality, slower
    "use_denoising": True,

    # Output
    "output_dir": "dataset_blenderproc",
}
```

### Full Image Generation (`scripts/generate_full_image.py`)

```python
CONFIG = {
    "orchard_file": "orchard.blend",
    "resolution": (5328, 4608),
    "camera_distance_range": (2700.0, 3000.0),  # mm
    "camera_height_range": (1000.0, 2000.0),    # mm
    "hdri_file": "sunny_rose_garden_4k.exr",
    "render_engine": "CYCLES",
    "samples": 128,
    "output_file": "full_tree_image.png",
}
```

### Key Parameters

| Parameter | Description | Recommended |
|-----------|-------------|-------------|
| `num_images` | Camera poses in dataset | 10-100 |
| `tile_size` | Tile dimensions (square) | 640 (matches YOLO input) |
| `samples` | Cycles render samples | 128 (quality) or 64 (speed) |
| `camera_distance_range` | Distance to tree (mm) | 1200-3000 (robot range) |
| `num_flower_variants` | Unique flower models | 30 (variety vs speed) |

## Output Format

### Orchard Generation Output

`orchard.blend`:

- 3x3 grid of apple trees with realistic spacing
- 30 flower variants in library (pink bud, early bloom, full bloom)
- ~60-80 positioned flowers per tree
- Reusable for multiple dataset generations

### BlenderProc Dataset Output

```text
dataset_blenderproc/
├── images/
│   ├── 000000.png          # RGB tile (640x640)
│   ├── 000001.png
│   └── ...
├── distance/
│   ├── 000000.npy          # Raw distance values (actual distance from camera)
│   ├── 000000_vis.png      # Distance visualization
│   └── ...
├── coco_annotations.json   # COCO format annotations
├── tile_metadata.json      # Tile positions in virtual image
├── debug_segmap_colored.png
└── debug_segmap_by_category.png
```

### COCO Annotation Format

```json
{
  "info": {
    "description": "OSKAR Apple Blossom Instance Segmentation Dataset",
    "date_created": "2025-01-12T...",
    "version": "1.0"
  },
  "images": [
    {
      "id": 0,
      "file_name": "000000.png",
      "width": 640,
      "height": 640,
      "camera_info": {...},
      "hdri": "sunny_rose_garden_4k.exr"
    }
  ],
  "annotations": [
    {
      "id": 0,
      "image_id": 0,
      "category_id": 1,
      "bbox": [x, y, width, height],
      "area": 1234,
      "segmentation": {
        "size": [640, 640],
        "counts": "RLE_encoded_mask..."
      },
      "iscrowd": 0
    }
  ],
  "categories": [
    {
      "id": 1,
      "name": "appleflower",
      "supercategory": "flower"
    }
  ]
}
```

### Tile Metadata Format

```json
{
  "full_resolution": [5328, 4608],
  "tile_size": 640,
  "tile_overlap": 0,
  "tiles": [
    {
      "pose_idx": 0,
      "tile_idx": 0,
      "tile_x": 0,
      "tile_y": 0,
      "x_start": 0,
      "y_start": 0,
      "x_end": 640,
      "y_end": 640,
      "num_flowers": 5
    }
  ]
}
```

### Full Image + Tiles Output

```text
tiles_output/
├── tile_00_00.png          # Top-left tile
├── tile_00_01.png          # Top-middle tile
├── ...
├── tile_metadata.json      # Tile positions
└── reconstructed_full.png  # Verification image
```

## Camera Specifications

### Basler Camera Configuration

The system simulates a Basler industrial camera with the following specifications:

| Parameter | Value | Notes |
|-----------|-------|-------|
| **Resolution** | 5328 x 4608 | Full sensor resolution |
| **Sensor Width** | 13.30 mm | Physical sensor dimensions |
| **Sensor Height** | 11.53 mm | Maintains aspect ratio |
| **Pixel Size** | 2.74 μm | High resolution sensor |
| **Focal Length** | 6.0 mm | Wide-angle lens (~100° FOV) |
| **Distance to Tree** | 1.2-3.0 m | Typical robot working distance |
| **Camera Height** | 1.0-2.0 m | Mounted on robot arm |

### Camera Positioning

The camera is positioned to simulate realistic robot viewpoints:

- **Movement**: Along row gaps (perpendicular to tree rows)
- **Orientation**: Points directly at trees (perpendicular to rows)
- **Ground Parallel**: No excessive up/down tilt
- **Variation**: ±3° yaw variation for realism
- **Lateral Offset**: ±50cm along row for multiple viewpoints

### Field of View

With 6mm focal length on 13.30mm x 11.53mm sensor:

- **Horizontal FOV**: ~102°
- **Vertical FOV**: ~93°
- **Coverage at 2m distance**: ~3.8m x 3.3m

This wide FOV captures multiple trees and surrounding context, ideal for agricultural robotics.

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
| Orchard generation (9 trees) | 5-10 min | One-time setup, reusable |
| BlenderProc dataset (10 poses) | 30-60 min | GPU accelerated |
| Full-resolution image | 5-10 min | Single render |
| Tile splitting | <1 min | Fast, CPU only |


### Dataset Sizes

| Dataset | Size | Images | Details |
|---------|------|--------|---------|
| Orchard only | ~50 MB | - | Base scene, reusable |
| 10 camera poses (tiles) | ~500 MB | ~80-100 | Tiles + depth + annotations |
| 100 camera poses (tiles) | ~5 GB | ~800-1000 | Full training set |
| Full-res image (single) | ~50 MB | 1 | 5328x4608 PNG |

### Rendering Speed Optimization

**For faster rendering:**

```python
"samples": 64,              # Reduce from 128
"render_engine": "EEVEE",   # Much faster, less realistic
"tile_size": 512,           # Smaller tiles = faster
```

**For better quality:**

```python
"samples": 256,             # Increase from 128
"use_denoising": True,      # Enable AI denoising
"tile_size": 1024,          # Larger tiles = more detail
```

## Troubleshooting

### Error: "Orchard file not found"

**Problem:** Dataset generation script can't find `orchard.blend`
**Solution:**

```bash
# Generate orchard first (use Blender 4.2.1 for compatibility)
/path/to/blender-4.2.1/blender --background --python scripts/generate_orchard.py
```

### Error: "Failed to read blend file" or "not a blend file"

**Problem:** Orchard was created with incompatible Blender version (e.g., 5.0+ when BlenderProc uses 4.2.1)
**Solution:**

```bash
# Always use Blender 4.2.1 to generate the orchard
/path/to/blender-4.2.1/blender --background --python scripts/generate_orchard.py
```

BlenderProc includes Blender 4.2.1 internally and cannot read .blend files created with newer versions.

### Error: "OSError: Python file could not be opened"

**Problem:** Running Blender from wrong directory

**Solution:**

```bash
# Use full path
blender --background --python blooming_apple_tree_generation/scripts/generate_orchard.py

# Or change directory first
cd blooming_apple_tree_generation
blender --background --python scripts/generate_orchard.py
```

### Error: "No module named 'blenderproc'"

**Problem:** BlenderProc not installed

**Solution:**

```bash
source .venv/bin/activate
pip install blenderproc
```

### Error: "HDRI not found"

**Problem:** HDRI files missing from assets directory

**Solution:**

1. Create directory: `mkdir -p assets/HDRIs`
2. Download HDRIs from [Poly Haven](https://polyhaven.com/hdris)
3. Place .exr files in `assets/HDRIs/`

### No tiles rendered / No flowers visible

**Problem:** Flowers not in camera view or behind camera

**Solution:**

- Check `camera_distance_range` in config (try 1500-2500mm)
- Verify orchard was generated successfully
- Check console for "DEBUG: No flowers projected to screen"

### Rendering very slow

**Problem:** High sample count or CPU rendering

**Solution:**

```python
# In config
"samples": 64,              # Reduce from 128
"render_engine": "EEVEE",   # Faster alternative to CYCLES
```

Also ensure GPU rendering enabled:

- Edit → Preferences → System → Cycles Render Devices
- Select your GPU (CUDA/OptiX/Metal)

### Out of GPU memory

**Problem:** Scene too large for GPU VRAM

**Solution:**

```python
# Reduce memory usage
"tile_size": 512,           # Smaller tiles
"samples": 64,              # Fewer samples
```

Or use CPU rendering (slower but unlimited memory):

```python
"render_engine": "CYCLES",
# Then in Blender preferences, use CPU device
```

### Tiles don't match full image

**Problem:** Different camera positions or configurations

**Solution:** Use `generate_full_image.py` + `split_image_to_tiles.py` workflow for guaranteed consistency

### Import errors in Python

**Problem:** Package paths not set correctly

**Solution:**

```python
# Add to top of script if needed
import sys
from pathlib import Path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))
```

## Integration

### Direct COCO Format Support

The BlenderProc dataset output is directly compatible with:

- **Detectron2**: Instance segmentation training
- **YOLO**: Object detection (convert bbox format)
- **MMDetection**: Multi-format support
- **PyTorch**: Native COCO dataset loaders

### Domain Adaptation

To improve real-world performance:

1. **Mix synthetic + real data**: 80% synthetic, 20% real
2. **Domain randomization**: Vary HDRI backgrounds
3. **Augmentation**: Additional transforms in training
4. **Fine-tuning**: Pre-train on synthetic, fine-tune on real

### Distance Map Usage

Distance maps provide actual distance from camera to each point (like real depth cameras such as Zed), not z-buffer depth.

Use distance maps for:

- **3D reconstruction**: Estimate flower positions in 3D space
- **Distance-aware detection**: Filter by working distance
- **Occlusion reasoning**: Handle overlapping flowers

```python
import numpy as np

# Load distance map
distance = np.load("dataset_blenderproc/distance/000000.npy")

# Convert to meters
distance_meters = distance / 1000.0  # mm to m

# Filter by distance (robot working range)
mask = (distance_meters > 1.0) & (distance_meters < 3.0)
```

## Scripts Reference

### Core Scripts

#### `scripts/generate_orchard.py`

Generates reusable orchard scene with trees and flowers.

**Usage:**

```bash
blender --background --python scripts/generate_orchard.py
```

**Output:** `orchard.blend`

**Config:** Orchard layout, tree parameters, flower distribution

#### `scripts/generate_dataset.py`

BlenderProc-based dataset generation with tiled rendering and COCO annotations.

**Usage:**

```bash
blenderproc run scripts/generate_dataset.py
```

**Output:** `dataset_blenderproc/` with tiles, distance, and annotations

**Config:** Camera poses, tile settings, rendering parameters

#### `scripts/generate_full_image.py`

Renders single full-resolution image of one tree.

**Usage:**

```bash
blender --background --python scripts/generate_full_image.py
```

**Output:** `full_tree_image.png` (5328x4608)

**Config:** Camera position, HDRI, render quality

**Output:** Tiles + metadata in output directory

**Config:** Tile size, overlap

### Testing Scripts

#### `scripts/test_single_tree.py`

Tests flower placement on a single tree.

**Usage:**

```bash
blender --background --python scripts/test_single_tree.py
```

**Output:** Console output with flower count

#### `scripts/test_flower_positions.py`

Tests flower positioning system.

**Usage:**

```bash
blender --background --python scripts/test_flower_positions.py
```

**Output:** Visual verification in Blender viewport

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

#### New Flower Stages

Edit `src/flower_generator.py`:

```python
def generate_flower_params():
    stages = {
        "pink_bud": {...},
        "early_bloom": {...},
        "full_bloom": {...},
        "wilted": {...},  # Add new stage
    }
```

#### Custom Tree Shapes

Modify Sapling parameters in `generate_orchard.py`:

```python
tree_params = {
    "0": 0,           # Tree shape preset
    "1": 1.0,         # Branch distribution
    "2": [4, 0, 3],   # Branch levels
    # ... see Sapling addon docs
}
```

#### Different Orchard Layouts

Adjust grid parameters in `generate_orchard.py`:

```python
CONFIG = {
    "num_rows": 5,              # More rows
    "trees_per_row": 4,         # More trees per row
    "row_spacing_mm": 3500.0,   # Tighter spacing
}
```

#### Custom Camera Trajectories

Modify `get_camera_pose_realistic()` in `generate_dataset.py`:

```python
def get_camera_pose_realistic(tree_position, image_idx):
    # Custom movement pattern
    angle = (image_idx / total_poses) * 2 * math.pi
    distance = 2000.0 + 500.0 * math.sin(angle)
    # ... custom positioning logic
```

## Pipeline Architecture

```text
┌─────────────────────────────────────────────────────────────────┐
│                    ORCHARD GENERATION                           │
│  (scripts/generate_orchard.py)                                  │
│                                                                 │
│  1. Generate flower library (30 variants)                      │
│  2. Create 3x3 tree grid (Sapling addon)                      │
│  3. Place flowers on branches (biological clustering)          │
│  4. Save → orchard.blend                                       │
└────────────────────────┬────────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────────────┐
│                  DATASET GENERATION                             │
│                                                                 │
│  ┌──────────────────────┐      ┌──────────────────────┐       │
│  │  BlenderProc Tiled   │      │  Full-Res + Split   │       │
│  │  (generate_dataset)  │      │  (generate_full +   │       │
│  │                      │      │   split_tiles)      │       │
│  │  • 640x640 tiles     │      │  • 5328x4608 full   │       │
│  │  • COCO annotations  │      │  • Split to tiles   │       │
│  │  • Occlusion aware   │      │  • Consistent view  │       │
│  │  • Distance maps     │      │  • Research use     │       │
│  └──────────┬───────────┘      └──────────┬──────────┘       │
│             │                              │                   │
│             ▼                              ▼                   │
│    dataset_blenderproc/           tiles_output/               │
└─────────────────────────────────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────────────┐
│                    ML TRAINING                                  │
│                                                                 │
│  • Detectron2 (Instance Segmentation)                          │
│  • YOLO (Object Detection)                                     │
│  • Custom models                                               │
└─────────────────────────────────────────────────────────────────┘
```text

## Related Projects

- **BlenderProc**: [https://github.com/DLR-RM/BlenderProc](https://github.com/DLR-RM/BlenderProc)
- **Poly Haven HDRIs**: [https://polyhaven.com/hdris](https://polyhaven.com/hdris)

## Project Status

- ✅ Orchard generation with realistic tree placement
- ✅ Randomized procedural flower models (3 growth stages)
- ✅ BlenderProc integration for tiled rendering
- ✅ COCO format instance segmentation annotations
- ✅ Depth map generation
- ✅ Full-resolution image rendering and tiling
- 🚧 More realistic flower meshes
- 🚧 Seasonal variation (leaf density, fruit)
- 📋 Weather conditions (rain, fog, different lighting)
