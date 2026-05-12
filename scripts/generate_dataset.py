"""Generate a tiled BlenderProc dataset with COCO instance segmentation annotations.

Loads the orchard from generate_orchard.py and renders only tiles that contain
flowers, using Blender's render border to produce crops identical to slicing the
full-resolution virtual image.  Only flowers in the closest row to the camera are
annotated; background rows remain visible for context.

Outputs:
    - RGB tile images (640x640 from a 5328x4608 virtual image)
    - Depth maps (raw .npy and visualization .png)
    - Instance segmentation masks (closest row only)
    - COCO format annotations
    - Tile metadata (pixel offsets in the virtual image)

Configuration:
    tile_size           Size of each output tile (default 640)
    full_resolution     Virtual full image size (default 5328x4608)
    tile_overlap        Pixel overlap between adjacent tiles (default 128)
    min_flowers_per_tile  Minimum flowers for a tile to be a "flower tile"
    empty_tile_ratio    Target fraction of tiles without flowers (default 0.1)
    enable_distance     Whether to save distance maps alongside RGB tiles (default True)

Usage:
    .venv/bin/blenderproc run scripts/generate_dataset.py
"""

import blenderproc as bproc  # isort: skip

import math
import random
from pathlib import Path

import numpy as np

DEBUG = False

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
    "hdri_dir": "assets/HDRIs",
    "hdri_files": [
        "alps_field_4k.exr",
        "dry_orchard_meadow_4k.exr",
        "killesberg_park_4k.exr",
        "autumn_hill_view_4k.exr",
        "evening_meadow_4k.exr",
        "meadow_2_4k.exr",
        "bloem_field_sunrise_4k.exr",
        "farmland_overcast_4k.exr",
        "resting_place_4k.exr",
        "bryanston_park_sunrise_4k.exr",
        "flower_hillside_4k.exr",
        "river_alcove_4k.exr",
        "charolettenbrunn_park_4k.exr",
        "hilly_terrain_01_4k.exr",
        "sunflowers_4k.exr",
        "cloudy_netted_nursery_4k.exr",
        "horn-koppe_spring_4k.exr",
        "sunny_rose_garden_4k.exr",
        "dreifaltigkeitsberg_4k.exr",
        "je_gray_02_4k.exr",
        "wildflower_field_4k.exr",
    ],
    "render_engine": "CYCLES",
    "samples": 128,
    "use_denoising": True,
    "enable_distance": True,
}


def init_blenderproc():
    """Initialize BlenderProc and load the orchard blend file."""
    bproc.init()

    orchard_path = Path(CONFIG["orchard_file"])
    if not orchard_path.exists():
        raise FileNotFoundError(
            f"Orchard file not found: {orchard_path}\n"
            f"Please run generate_orchard.py first!",
        )

    print(f"Loading orchard: {orchard_path}")
    bproc.loader.load_blend(str(orchard_path))

    import bpy
    # Force evaluation of all matrix_world transformations after load.
    bpy.context.view_layer.update()

    print("✓ BlenderProc initialized")
    print(f"✓ Orchard loaded: {orchard_path}")


def setup_rendering():
    """Configure rendering for tiled output at full virtual resolution."""
    bproc.renderer.set_render_devices(use_only_cpu=False)

    if CONFIG["render_engine"] == "CYCLES":
        bproc.renderer.set_max_amount_of_samples(CONFIG["samples"])
        if CONFIG["use_denoising"]:
            bproc.renderer.set_denoiser("OPTIX")
        else:
            bproc.renderer.set_denoiser(None)

    # Must match full_resolution so render borders crop at the right pixel scale.
    full_width, full_height = CONFIG["full_resolution"]
    bproc.camera.set_resolution(full_width, full_height)

    import bpy
    for cam in bpy.data.cameras:
        cam.clip_start = 100.0    # 10cm
        cam.clip_end = 50000.0    # 50m

    print(f"✓ Rendering configured: {CONFIG['render_engine']}")
    print(f"  Full virtual resolution: {full_width}x{full_height}")
    print(f"  Tile size: {CONFIG['tile_size']}x{CONFIG['tile_size']}")
    print(f"  Samples: {CONFIG['samples']}")


def setup_hdri(hdri_filename):
    """Set up HDRI environment lighting."""
    hdri_path = Path(CONFIG["hdri_dir"]) / hdri_filename

    if not hdri_path.exists():
        print(f"  ⚠️  HDRI not found: {hdri_path}")
        return False

    bproc.world.set_world_background_hdr_img(str(hdri_path))
    print(f"  ✓ HDRI: {hdri_filename}")
    return True


def get_camera_pose_realistic(tree_position: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return a randomized camera pose facing the given tree position.

    Simulates a robot navigating between orchard rows: camera stays roughly
    perpendicular to the row with small lateral and angular variations.
    Assumes trees run along the X-axis with rows along the Y-axis.
    """
    distance = random.uniform(*CONFIG["camera_distance_range"])
    height = random.uniform(*CONFIG["camera_height_range"])
    lateral_offset = random.uniform(-500.0, 500.0)  # ±50cm along row

    cam_x = tree_position[0] + lateral_offset
    cam_y = tree_position[1] - distance
    cam_z = height

    location = np.array([cam_x, cam_y, cam_z])

    target_height = random.uniform(1000.0, 1500.0)
    target = np.array([tree_position[0], tree_position[1], target_height])

    forward = target - location
    forward = forward / np.linalg.norm(forward)

    angle_rad = math.radians(random.uniform(-3.0, 3.0))

    rotation_matrix = bproc.camera.rotation_from_forward_vec(forward)

    cos_a = math.cos(angle_rad)
    sin_a = math.sin(angle_rad)
    z_rotation = np.array([[cos_a, -sin_a, 0], [sin_a, cos_a, 0], [0, 0, 1]])
    rotation_matrix = z_rotation @ rotation_matrix

    return location, rotation_matrix


def get_trees_in_orchard():
    """Return all AppleTree mesh objects from the loaded scene."""
    import bpy

    trees = []
    for obj in bpy.data.objects:
        if "AppleTree_" in obj.name and obj.type == "MESH":
            trees.append(
                {
                    "object": obj,
                    "position": np.array(obj.location),
                    "name": obj.name,
                },
            )

    print(f"✓ Found {len(trees)} trees in orchard")
    return trees


def get_closest_row_flowers(camera_location, all_flowers, trees):
    """Return only flowers that belong to the tree row closest to the camera."""
    if not trees:
        return all_flowers

    rows = {}
    for tree in trees:
        # Round to nearest metre to group trees into rows.
        row_y = round(tree["position"][1] / 1000.0) * 1000.0
        if row_y not in rows:
            rows[row_y] = []
        rows[row_y].append(tree)

    camera_y = camera_location[1]
    closest_row_y = min(rows.keys(), key=lambda y: abs(y - camera_y))
    closest_tree_names = {tree["name"] for tree in rows[closest_row_y]}

    filtered = []
    for flower in all_flowers:
        # Walk the parent chain to find the owning tree.
        parent = flower.parent
        while parent:
            if parent.name in closest_tree_names:
                filtered.append(flower)
                break
            parent = parent.parent

    print(f"    Closest row at Y={closest_row_y:.1f}mm: {len(filtered)} flowers")
    return filtered


def project_flowers_to_screen(flowers, scene, camera):
    """Project flower world positions to pixel coordinates for the current view.

    Flowers are EMPTY objects; their screen position is the average of their
    child mesh positions.

    Returns:
        list of (flower, x_pixel, y_pixel, depth)
    """
    from bpy_extras.object_utils import world_to_camera_view
    from mathutils import Vector

    full_width, full_height = CONFIG["full_resolution"]

    projections = []
    behind_camera = 0
    out_of_bounds = 0

    for flower in flowers:
        if len(flower.children) > 0:
            child_positions = [
                child.matrix_world.translation
                for child in flower.children
                if child.type == "MESH"
            ]
            if child_positions:
                world_pos = sum(child_positions, Vector()) / len(child_positions)
            else:
                world_pos = flower.matrix_world.translation
        else:
            world_pos = flower.matrix_world.translation

        co_2d = world_to_camera_view(scene, camera, world_pos)

        if co_2d.z <= 0:
            behind_camera += 1
            continue

        pixel_x = co_2d.x * full_width
        pixel_y = (1 - co_2d.y) * full_height  # flip Y: image top = screen bottom

        if 0 <= pixel_x < full_width and 0 <= pixel_y < full_height:
            projections.append((flower, pixel_x, pixel_y, co_2d.z))
        else:
            out_of_bounds += 1

    if len(flowers) > 0 and len(projections) == 0:
        if DEBUG:
            print(
                f"      DEBUG: Projection failed - {behind_camera} behind camera, {out_of_bounds} out of bounds",
            )
        if len(flowers) > 0:
            sample = flowers[0]

            if len(sample.children) > 0:
                child_positions = []
                mesh_count = 0
                for child in sample.children:
                    if child.type == "MESH":
                        mesh_count += 1
                        pos = child.matrix_world.translation
                        child_positions.append(pos)
                        if mesh_count <= 3:
                            if DEBUG:
                                print(
                                    f"      DEBUG: Child {mesh_count} pos: ({pos.x:.1f}, {pos.y:.1f}, {pos.z:.1f})",
                                )

                if DEBUG:
                    print(
                        f"      DEBUG: Found {mesh_count} mesh children out of {len(sample.children)} total",
                    )

                if child_positions:
                    world_pos = sum(child_positions, Vector()) / len(child_positions)
                    if DEBUG:
                        print(
                            f"      DEBUG: Calculated average from {len(child_positions)} positions",
                        )
                else:
                    world_pos = sample.matrix_world.translation
                    if DEBUG:
                        print("      DEBUG: No mesh children, using parent position")
            else:
                world_pos = sample.matrix_world.translation
                if DEBUG:
                    print("      DEBUG: No children at all")

            co_2d = world_to_camera_view(scene, camera, world_pos)
            if DEBUG:
                print(
                    f"      DEBUG: Final flower world pos: ({world_pos.x:.1f}, {world_pos.y:.1f}, {world_pos.z:.1f})",
                )
                print(
                    f"      DEBUG: Sample flower screen coords: ({co_2d.x:.3f}, {co_2d.y:.3f}, z={co_2d.z:.3f})",
                )
                print(
                    f"      DEBUG: Camera position: ({camera.matrix_world.translation.x:.1f}, {camera.matrix_world.translation.y:.1f}, {camera.matrix_world.translation.z:.1f})",
                )

    return projections


def calculate_tiles():
    """Return all tile boundaries for the full virtual resolution image.

    Returns:
        list of (tile_x, tile_y, x_start, y_start, x_end, y_end)
    """
    full_width, full_height = CONFIG["full_resolution"]
    tile_size = CONFIG["tile_size"]
    overlap = CONFIG["tile_overlap"]

    stride = tile_size - overlap

    tiles = []
    tile_y = 0
    y = 0
    y_end = 0

    while y < full_height:
        tile_x = 0
        x = 0

        while x < full_width:
            x_end = min(x + tile_size, full_width)
            y_end = min(y + tile_size, full_height)

            tiles.append((tile_x, tile_y, x, y, x_end, y_end))

            x += stride
            tile_x += 1

            if x_end == full_width:
                break

        y += stride
        tile_y += 1

        if y_end == full_height:
            break

    return tiles


def get_tiles_containing_flowers(flowers, scene, camera):
    """Return tiles that contain at least one flower, plus a sampled set of empty tiles.

    Empty tiles are included up to CONFIG["empty_tile_ratio"] of the total:
        E = ratio * N / (1 - ratio)  where N is the number of flower tiles.

    Returns:
        list of (tile_x, tile_y, x_start, y_start, x_end, y_end, flowers_in_tile)
    """
    projections = project_flowers_to_screen(flowers, scene, camera)

    if not projections:
        if DEBUG:
            print(f"      DEBUG: No flowers projected to screen (checked {len(flowers)} flowers)")
        return []

    if DEBUG:
        print(f"      DEBUG: Projected {len(projections)} flowers to screen")
    if len(projections) > 0:
        sample = projections[0]
        if DEBUG:
            print(f"      DEBUG: Sample projection: x={sample[1]:.1f}, y={sample[2]:.1f}, depth={sample[3]:.2f}")

    tiles = calculate_tiles()
    if DEBUG:
        print(f"      DEBUG: Checking {len(tiles)} tiles")

    tiles_with_flowers = []
    empty_tiles = []

    for tile_x, tile_y, x_start, y_start, x_end, y_end in tiles:
        flowers_in_tile = [
            flower
            for flower, px, py, _ in projections
            if x_start <= px < x_end and y_start <= py < y_end
        ]

        if len(flowers_in_tile) >= CONFIG["min_flowers_per_tile"]:
            tiles_with_flowers.append(
                (tile_x, tile_y, x_start, y_start, x_end, y_end, flowers_in_tile),
            )
        else:
            empty_tiles.append(
                (tile_x, tile_y, x_start, y_start, x_end, y_end, []),
            )

    num_flower_tiles = len(tiles_with_flowers)
    target_ratio = CONFIG.get("empty_tile_ratio", 0.35)

    if num_flower_tiles > 0 and target_ratio > 0:
        num_empty_needed = int(target_ratio * num_flower_tiles / (1 - target_ratio))
        num_empty_to_add = min(num_empty_needed, len(empty_tiles))

        if num_empty_to_add > 0:
            selected_empty = random.sample(empty_tiles, num_empty_to_add)
            tiles_with_flowers.extend(selected_empty)

            actual_ratio = num_empty_to_add / (num_flower_tiles + num_empty_to_add)
            print(
                f"      Added {num_empty_to_add} empty tiles (target ratio: {target_ratio:.0%}, actual: {actual_ratio:.0%})",
            )

    return tiles_with_flowers


def setup_camera_for_tile(x_start, y_start, x_end, y_end):
    """Configure the render border so only the given tile region is rendered.

    The render border crops the full virtual resolution image to exactly the
    tile's pixel range, producing output identical to slicing the full render.
    """
    import bpy

    full_width, full_height = CONFIG["full_resolution"]

    border_min_x = x_start / full_width
    border_max_x = x_end / full_width
    border_min_y = 1.0 - (y_end / full_height)   # Blender Y is flipped
    border_max_y = 1.0 - (y_start / full_height)

    scene = bpy.context.scene
    scene.render.use_border = True
    scene.render.use_crop_to_border = True
    scene.render.border_min_x = border_min_x
    scene.render.border_max_x = border_max_x
    scene.render.border_min_y = border_min_y
    scene.render.border_max_y = border_max_y


def get_all_flowers():
    """Return all flower cluster empty objects from the scene."""
    import bpy

    flowers = []
    for obj in bpy.data.objects:
        # Match flower cluster empties by the "Flower_C##_X" naming convention.
        if (
            obj.name.startswith("Flower_")
            and obj.type == "EMPTY"
            and len(obj.children) > 0
        ):
            obj.hide_set(False)  # FBX imports may leave objects hidden
            obj.hide_render = False
            flowers.append(obj)

            for child in obj.children:
                child.hide_set(False)
                child.hide_render = False

    print(f"✓ Found {len(flowers)} flowers in scene")
    return flowers


def join_all_flower_petals():
    """Join each flower's petal meshes into a single mesh for segmentation.

    Must be called once before any rendering.  After joining, each flower is a
    single BlenderProc MeshObject so it gets one instance ID in the segmap.

    Returns:
        dict: Maps flower empty name to the joined BlenderProc MeshObject.
    """
    import bpy

    flower_map = {}  # flower_empty.name -> joined MeshObject

    flower_empties = [
        obj
        for obj in bpy.data.objects
        if obj.name.startswith("Flower_") and obj.type == "EMPTY"
    ]

    print(f"\n  Joining petals for {len(flower_empties)} flowers...")

    for flower_empty in flower_empties:
        petal_meshes = [
            child for child in flower_empty.children if child.type == "MESH"
        ]

        if not petal_meshes:
            continue

        first_petal_bpy = petal_meshes[0]
        first_petal = bproc.filter.one_by_attr(
            bproc.object.get_all_mesh_objects(),
            "name",
            first_petal_bpy.name,
        )

        if first_petal is None:
            continue

        # Start as background (category_id=0); updated per camera pose.
        first_petal.set_cp("category_id", 0)
        first_petal.set_cp("flower_name", flower_empty.name)

        if len(petal_meshes) > 1:
            other_petals = []
            for petal_bpy in petal_meshes[1:]:
                petal = bproc.filter.one_by_attr(
                    bproc.object.get_all_mesh_objects(),
                    "name",
                    petal_bpy.name,
                )
                if petal is not None:
                    other_petals.append(petal)

            if other_petals:
                first_petal.join_with_other_objects(other_petals)

        flower_map[flower_empty.name] = first_petal

    print(f"  ✓ Joined petals for {len(flower_map)} flowers")
    return flower_map


def set_flowers_to_annotate(flower_empties_to_annotate, flower_map):
    """Mark the given flowers as category_id=1; reset all others to 0."""
    for flower_mesh in flower_map.values():
        flower_mesh.set_cp("category_id", 0)

    annotated_count = 0
    for flower_empty in flower_empties_to_annotate:
        if flower_empty.name in flower_map:
            flower_map[flower_empty.name].set_cp("category_id", 1)
            annotated_count += 1

    return annotated_count


def generate_dataset():
    """Run the full tiled dataset generation workflow."""
    print("\n" + "=" * 70)
    print("BLENDERPROC DATASET GENERATION")
    print("=" * 70)
    print("Orchard-aware, occlusion-aware instance segmentation")
    print("=" * 70 + "\n")

    init_blenderproc()
    setup_rendering()

    trees = get_trees_in_orchard()
    all_flowers = get_all_flowers()

    flower_map = join_all_flower_petals()

    hdri_files = CONFIG["hdri_files"]

    bproc.renderer.enable_segmentation_output(
        map_by=["category_id", "instance", "name"],
        default_values={
            "category_id": 0,  # background
            "name": "background",
        },
    )

    if CONFIG["enable_distance"]:
        bproc.renderer.enable_distance_output(activate_antialiasing=True)

    print(f"\n[1/2] Generating {CONFIG['num_images']} camera poses and rendering tiles...")

    import bpy

    scene = bpy.context.scene
    camera = scene.camera

    all_data = {
        "colors": [],
        "distance": [] if CONFIG["enable_distance"] else None,
        "category_id_segmaps": [],
        "instance_segmaps": [],
        "instance_attribute_maps": [],
        "tile_metadata": [],
    }

    total_tiles_rendered = 0

    for pose_idx in range(CONFIG["num_images"]):
        tree_idx = pose_idx % len(trees)
        tree = trees[tree_idx]

        location, rotation = get_camera_pose_realistic(tree["position"])

        print(f"\n  Camera pose {pose_idx + 1}/{CONFIG['num_images']}:")
        print(
            f"    Tree {tree_idx} | "
            f"Dist: {np.linalg.norm(location - tree['position']) / 1000:.2f}m | "
            f"Height: {location[2] / 1000:.2f}m",
        )

        closest_row_flowers = get_closest_row_flowers(location, all_flowers, trees)

        hdri = random.choice(hdri_files)
        setup_hdri(hdri)

        cam2world = bproc.math.build_transformation_mat(location, rotation)
        bproc.camera.add_camera_pose(cam2world)

        # add_camera_pose inserts a keyframe but doesn't move the active camera;
        # set matrix_world directly so world_to_camera_view projections are correct.
        from mathutils import Matrix
        camera.matrix_world = Matrix(cam2world)

        num_annotated = set_flowers_to_annotate(closest_row_flowers, flower_map)
        print(f"    Annotating {num_annotated} flowers from closest row")

        tiles_with_flowers = get_tiles_containing_flowers(
            closest_row_flowers, scene, camera,
        )

        print(f"    Found {len(tiles_with_flowers)} tiles containing flowers")

        if not tiles_with_flowers:
            print("    Warning: No tiles with flowers, skipping this pose")
            bproc.utility.reset_keyframes()
            continue

        for tile_idx, (
            tile_x, tile_y, x_start, y_start, x_end, y_end, flowers_in_tile,
        ) in enumerate(tiles_with_flowers):
            setup_camera_for_tile(x_start, y_start, x_end, y_end)

            tile_data = bproc.renderer.render()

            if DEBUG:
                print(f"      DEBUG: Render output keys: {list(tile_data.keys())}")

            all_data["colors"].extend(tile_data["colors"])
            if CONFIG["enable_distance"]:
                all_data["distance"].extend(tile_data["distance"])
            all_data["category_id_segmaps"].extend(tile_data["category_id_segmaps"])
            all_data["instance_segmaps"].extend(tile_data["instance_segmaps"])
            all_data["instance_attribute_maps"].extend(tile_data["instance_attribute_maps"])

            all_data["tile_metadata"].append(
                {
                    "pose_idx": pose_idx,
                    "tile_idx": tile_idx,
                    "tile_x": tile_x,
                    "tile_y": tile_y,
                    "x_start": x_start,
                    "y_start": y_start,
                    "x_end": x_end,
                    "y_end": y_end,
                    "num_flowers": len(flowers_in_tile),
                },
            )

            total_tiles_rendered += 1

            if (tile_idx + 1) % 10 == 0 or tile_idx == len(tiles_with_flowers) - 1:
                print(f"      Rendered {tile_idx + 1}/{len(tiles_with_flowers)} tiles")

        bproc.utility.reset_keyframes()

    scene.render.use_border = False

    print(f"\n  ✓ Rendered {total_tiles_rendered} tiles from {CONFIG['num_images']} camera poses")

    data = all_data

    if DEBUG:
        print("\n  Debug: Segmentation data:")
    if "cp_inst_id_segmaps" in data and len(data["cp_inst_id_segmaps"]) > 0:
        segmap = data["cp_inst_id_segmaps"][0]
        unique_ids = np.unique(segmap)
        print(f"    Unique flower instance IDs in segmap: {unique_ids[:20]}")
        print(f"    Total unique flower instances: {len(unique_ids)}")
    if "instance_attribute_maps" in data and len(data["instance_attribute_maps"]) > 0:
        attrs = data["instance_attribute_maps"][0]
        print(f"    Instance attribute map entries: {len(attrs)}")
        for i, attr in enumerate(attrs[:5]):
            print(f"      Instance {i}: {attr}")

    if total_tiles_rendered == 0:
        print("\n⚠️  WARNING: No tiles were rendered!")
        print("   This usually means flowers are not visible in the camera view.")
        print("   Exiting without saving.")
        return

    print("\n[2/2] Saving dataset with COCO annotations...")

    output_dir = Path(CONFIG["output_dir"])
    output_dir.mkdir(exist_ok=True)

    import json

    tile_metadata_path = output_dir / "tile_metadata.json"
    with open(tile_metadata_path, "w") as f:
        json.dump(
            {
                "full_resolution": CONFIG["full_resolution"],
                "tile_size": CONFIG["tile_size"],
                "tile_overlap": CONFIG["tile_overlap"],
                "tiles": all_data["tile_metadata"],
            },
            f,
            indent=2,
        )
    print(f"  Saved tile metadata: {tile_metadata_path}")

    if CONFIG["enable_distance"] and data["distance"]:
        distance_dir = output_dir / "distance"
        distance_dir.mkdir(exist_ok=True)

        for i, distance in enumerate(data["distance"]):
            np.save(str(distance_dir / f"{i:06d}.npy"), distance)  # preserves float precision

            from PIL import Image

            distance_normalized = (distance - distance.min()) / (
                distance.max() - distance.min() + 1e-6
            )
            distance_normalized = (distance_normalized * 255).astype(np.uint8)
            Image.fromarray(distance_normalized).save(str(distance_dir / f"{i:06d}_vis.png"))

        print(f"  Saved {len(data['distance'])} distance images to {distance_dir}/")
        print("    - *.npy: raw distance values (actual distance from camera)")
        print("    - *_vis.png: normalized distance for visualization")

    if "instance_segmaps" in data:
        from PIL import Image

        segmap = data["instance_segmaps"][0]
        unique_ids = np.unique(segmap)
        height, width = segmap.shape

        colored_segmap = np.zeros((height, width, 3), dtype=np.uint8)
        np.random.seed(42)  # reproducible debug colors
        for idx in unique_ids:
            if idx == 0:
                colored_segmap[segmap == idx] = [0, 0, 0]
            else:
                colored_segmap[segmap == idx] = np.random.randint(0, 255, 3)

        Image.fromarray(colored_segmap).save(str(output_dir / "debug_segmap_colored.png"))
        print(f"  Saved colored segmentation map: {output_dir}/debug_segmap_colored.png")

        category_segmap = np.zeros((height, width, 3), dtype=np.uint8)
        attrs_dict = {attr["idx"]: attr for attr in data["instance_attribute_maps"][0]}
        for idx in unique_ids:
            if idx == 0:
                category_segmap[segmap == idx] = [0, 0, 0]
            elif idx in attrs_dict and attrs_dict[idx].get("category_id") == 1:
                category_segmap[segmap == idx] = [255, 100, 255]  # flowers = pink
            else:
                category_segmap[segmap == idx] = [100, 255, 100]  # other = green

        Image.fromarray(category_segmap).save(str(output_dir / "debug_segmap_by_category.png"))
        print(f"  Saved category segmentation map: {output_dir}/debug_segmap_by_category.png")

    print(f"  Writing COCO annotations for {len(data['instance_segmaps'])} frames")
    if data["instance_attribute_maps"]:
        print(f"  Sample attrs: {data['instance_attribute_maps'][0][:3]}")

    # bproc COCO writer requires frame_start/frame_end to match the data length.
    scene.frame_start = 0
    scene.frame_end = len(data["colors"])

    bproc.writer.write_coco_annotations(
        output_dir=str(output_dir),
        instance_segmaps=data["instance_segmaps"],
        instance_attribute_maps=data["instance_attribute_maps"],
        colors=data["colors"],
        color_file_format="PNG",
        mask_encoding_format="rle",
        append_to_existing_output=False,
    )

    print(f"  ✓ Saved {len(data['colors'])} RGB images via COCO writer")

    print(f"\n✓ Dataset generated: {output_dir}")
    print(f"  Camera poses: {CONFIG['num_images']}")
    print(f"  Tiles rendered: {total_tiles_rendered}")
    print(f"  Tile size: {CONFIG['tile_size']}x{CONFIG['tile_size']}")
    print(
        f"  Stride: {CONFIG['tile_size'] - CONFIG['tile_overlap']}px (overlap: {CONFIG['tile_overlap']}px)",
    )
    print(f"  Empty tile ratio: {CONFIG.get('empty_tile_ratio', 0.35):.0%}")
    print(f"  Full virtual resolution: {CONFIG['full_resolution'][0]}x{CONFIG['full_resolution'][1]}")
    print("  Format: COCO instance segmentation (tiled)")
    print("  Annotated: ONLY flowers in closest row (background rows visible but not annotated)")
    print("  Occlusion-aware: Yes (only visible flowers annotated)")
    print("  Outputs:")
    print("    - RGB tile images: images/")
    print("    - Distance maps: distance/ (*.npy for raw values, *_vis.png for visualization)")
    print("    - COCO annotations: coco_annotations.json")
    print("    - Tile metadata: tile_metadata.json (contains tile positions)")
    print("    - Debug segmentations: debug_segmap_*.png")
    print(
        f"\n  Note: Each tile appears as if cropped from the full {CONFIG['full_resolution'][0]}x{CONFIG['full_resolution'][1]} image",
    )
    print("=" * 70)


if __name__ == "__main__":
    generate_dataset()
