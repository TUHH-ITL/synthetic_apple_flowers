# Blooming Apple Tree Generation

Apple tree orchard generation and photorealistic dataset rendering for machine learning training data using  [BlenderProc](https://github.com/DLR-RM/BlenderProc).

## Overview

This system generates synthetic training data of apple orchards with realistic flower placement and photorealistic rendering for computer vision tasks. Features include:

- **Randomized Procedural Flowers**: 18-25mm petal range, 4-7mm stamens, 30-45mm diameter
- **Three Growth Stages**: Pink bud, early bloom, and full bloom
- **Clustering**: 4-6 flowers per cluster with king bloom hierarchy
- **Photorealistic Rendering**: HDRI lighting with Cycles renderer
- **Instance Segmentation**: COCO format annotations with occlusion awareness
- **Tiled Rendering**: Memory-efficient 640x640 tiles from 5328x4608 virtual resolution

## Example Output

| RGB Render | Distance Map |
|:---------------------:|:--------------------:|
| ![RGB Render](img/demo_rgb.png) | ![Distance Map](img/demo_distance.png) |
| **Category Segmentation** | **Instance Segmentation** |
| ![Category Segmap](img/demo_segmap_by_category.png) | ![Colored Segmap](img/demo_segmap_colored.png) |

## Assets

- **Petal textures** (`assets/petal_*/`) — created for this project, included in the repository.
- **HDRIs** (`assets/HDRIs/`) — CC0 downloads from [Poly Haven](https://polyhaven.com/hdris). Not included in the repo; see setup instructions below.

### Not Included (third-party licenses)

The following assets are **not included** in this repository because redistribution rights are not held. They must be purchased and downloaded separately. Links are in [links_to_assets.md](links_to_assets.md).

| Asset | Local directory | Source |
| ----- | --------------- | ------ |
| Apple tree leaf texture | `assets/apple_tree_qfynd2_4k/` | [Fab.com](https://www.fab.com/listings/2358130d-0395-484c-9c5e-8b52c627fec9) |
| Beech bark texture | `assets/beech_bark_thspcaes_4k/` | [Fab.com](https://www.fab.com/listings/9538a733-e2c4-436e-9fc8-3d4253b29a2e) |

## Requirements

- **Blender 4.2.1** (with Sapling Tree Gen addon enabled)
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
The links to all HDRIs used in this project are listed in [links_to_assets.md](links_to_assets.md).

## Quick Start

### Workflow Overview

```text
1. Generate Orchard → 2. Render Dataset → 3. Train Model
   (orchard.blend)      (COCO + tiles)      (Detectron2/YOLO)
```

### Step 1: Generate Orchard (One-time Setup)

Generate an orchard with trees and flowers:

```bash
# IMPORTANT: Use Blender 4.2.x for compatibility with BlenderProc
# If you have multiple Blender versions installed:
/path/to/blender-4.2.1/blender --background --python scripts/generate_orchard.py

# Or if Blender 4.2.x is your default:
blender --background --python scripts/generate_orchard.py
```

**Output:** `orchard.blend` (reusable orchard scene with positioned flowers)

**What it does:**

- Creates 2x2 grid of apple trees (3.5m row spacing)
- Generates 30 flower variants (pink bud, early bloom, full bloom)
- Places ~60-80 flowers per tree in clusters
- Saves complete scene to `orchard.blend`

**Time:** ~5-10 minutes

### Step 2: Generate Tiled Dataset with BlenderProc (Recommended)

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

- Virtual resolution: 5328x4608
- Tile size: 640x640
- Only annotates flowers in closest row
- Occlusion-aware rendering

**Time:** ~30-60 minutes for 10 camera poses with an RTX 4090 GPU

## Configuration

### Orchard Generation (`scripts/generate_orchard.py`)

```python
ORCHARD_LAYOUT = {
    "rows": 2,
    "trees_per_row": 2,
    "row_spacing": 3500.0,   # 3.5m between rows
    "tree_spacing": 1000.0,  # 1m between trees in row
    "position_jitter": 100.0,
    "rotation_jitter": 15.0,
}

FLOWER_PARAMS = {
    "target_clusters": (15, 100),
    "cluster_size_min": 3,
    "cluster_size_max": 7,
}
```

### Dataset Generation (`scripts/generate_dataset.py`)

```python
CONFIG = {
    "orchard_file": "orchard.blend",
    "output_dir": "dataset_blenderproc",
    "num_images": 20,
    "full_resolution": (5328, 4608),
    "focal_length": 6.0,    # mm
    "sensor_width": 13.30,  # mm
    "sensor_height": 11.53,  # mm
    "camera_distance_range": (3600.0, 4000.0),  # mm to closest tree
    "camera_height_range": (1400.0, 2000.0),    # mm above ground
    "tile_size": 640,
    "tile_overlap": 128,
    "min_flowers_per_tile": 1,
    "empty_tile_ratio": 0.1,
    "enable_distance": True,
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

- grid of apple trees with realistic spacing
- 30 flower variants in library from all growth stages (pink bud, early bloom, full bloom)
- Randomized flower placement per tree (numbers can be configured)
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

## Camera Specifications

The system simulates an industrial camera with the following specifications:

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

The camera is positioned to simulate realistic robot viewpoints matching a stationary camera on a vehicle moving along the orchard rows. Key positioning parameters include:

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

## Flower Biology Details

### Growth Stages

| Stage | Description | Distribution | Appearance |
|-------|-------------|--------------|------------|
| **Pink Bud** | Closed buds | 20% | Deep pink/red, compact |
| **Early Bloom** | Opening flowers | 40% | Light pink, partially open |
| **Full Bloom** | Fully open | 40% | White/pale pink, spread petals |

### Cluster Structure

- **4-6 flowers per cluster**
- **King bloom**: Central flower, 20% larger, opens first
- **King bloom hierarchy**: Always at least as developed as secondary flowers
- **Spacing**: ~30mm cluster diameter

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

| Task                           | Time      | Notes                          |
|--------------------------------|-----------|--------------------------------|
| Orchard generation (4 trees)   | 5-10 min  | One-time setup, reusable       |
| BlenderProc dataset (10 poses) | 30-60 min | 2× RTX 4090, GPU accelerated   |


### Dataset Sizes

| Dataset | Size | Images | Details |
|---------|------|--------|---------|
| Orchard only | ~50 MB | - | Base scene, reusable |
| 10 camera poses (tiles) | ~500 MB | ~80-100 | Tiles + depth + annotations |
| 100 camera poses (tiles) | ~5 GB | ~800-1000 | Full training set |
| Full-res image (single) | ~50 MB | 1 | 5328x4608 PNG |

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

## Integration

### Direct COCO Format Support

The BlenderProc dataset output is directly compatible with:

- **Detectron2**: Instance segmentation training
- **YOLO**: Object detection (convert bbox format)
- **MMDetection**: Multi-format support
- **PyTorch**: Native COCO dataset loaders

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
