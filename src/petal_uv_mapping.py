"""
UV Mapping for Flower Petals

Maps procedurally generated petal geometry to texture atlas with 5 petal variations
"""

import random
import bmesh


# Texture dimensions
TEXTURE_WIDTH = 1024
TEXTURE_HEIGHT = 1024

# Petal rectangle size
PETAL_WIDTH = 190
PETAL_HEIGHT = 240

# Top-left corners of 5 petal variations (x, y in pixels)
PETAL_POSITIONS = [
    (41, 388),
    (232, 388),
    (418, 388),
    (608, 388),
    (796, 388),
]


def pixel_to_uv(x, y):
    """
    Convert pixel coordinates to UV coordinates (0.0-1.0)

    Note: Image coordinates have (0,0) at top-left
          UV coordinates have (0,0) at bottom-left
          So we need to flip the Y axis

    Args:
        x: X pixel coordinate
        y: Y pixel coordinate

    Returns:
        (u, v): UV coordinates
    """
    u = x / TEXTURE_WIDTH
    v = 1.0 - (y / TEXTURE_HEIGHT)  # Flip Y axis
    return (u, v)


def get_petal_uv_rect(petal_index):
    """
    Get UV rectangle for a specific petal variation

    Args:
        petal_index: Index of petal variation (0-4)

    Returns:
        tuple: (u_min, v_min, u_max, v_max)
    """
    if petal_index < 0 or petal_index >= len(PETAL_POSITIONS):
        raise ValueError(f"Petal index {petal_index} out of range (0-{len(PETAL_POSITIONS)-1})")

    x, y = PETAL_POSITIONS[petal_index]

    # Convert corners to UV space
    # Top-left corner
    u_min, v_max = pixel_to_uv(x, y)

    # Bottom-right corner (add width/height)
    # Note: Bottom of petal in texture is where it attaches to stem
    u_max, v_min = pixel_to_uv(x + PETAL_WIDTH, y + PETAL_HEIGHT)

    return (u_min, v_min, u_max, v_max)


def apply_petal_uv_planar(mesh_obj, petal_index=None):
    """
    Apply planar UV mapping to a petal mesh object

    The petal is generated with:
    - Base (attachment point) at Y=0
    - Tip at Y=length
    - Width along X axis
    - Curvature along Z axis

    We map this to a rectangular texture region using planar projection.

    Args:
        mesh_obj: Petal mesh object
        petal_index: Which petal texture to use (0-4), or None for random

    Returns:
        int: The petal index used
    """
    # Randomly select petal variation if not specified
    if petal_index is None:
        petal_index = random.randint(0, len(PETAL_POSITIONS) - 1)

    # Get UV rectangle for this petal
    u_min, v_min, u_max, v_max = get_petal_uv_rect(petal_index)

    # Get mesh
    mesh = mesh_obj.data

    # Create or get UV layer
    if not mesh.uv_layers:
        uv_layer = mesh.uv_layers.new(name="UVMap")
    else:
        uv_layer = mesh.uv_layers.active

    # Use BMesh for UV manipulation
    bm = bmesh.new()
    bm.from_mesh(mesh)

    # Get UV layer in bmesh
    uv_layer_bm = bm.loops.layers.uv.verify()

    # Calculate bounding box of petal geometry in XY plane
    # (we ignore Z for UV mapping since it's just curvature)
    if len(bm.verts) == 0:
        bm.free()
        return petal_index

    x_coords = [v.co.x for v in bm.verts]
    y_coords = [v.co.y for v in bm.verts]

    x_min, x_max = min(x_coords), max(x_coords)
    y_min, y_max = min(y_coords), max(y_coords)

    # Avoid division by zero
    x_range = x_max - x_min if x_max != x_min else 1.0
    y_range = y_max - y_min if y_max != y_min else 1.0

    # Map each face's loops to UV coordinates
    for face in bm.faces:
        for loop in face.loops:
            vert = loop.vert

            # Normalize vertex position to 0-1 range based on bounding box
            # X: -width/2 to +width/2 -> 0 to 1
            # Y: 0 (base) to length (tip) -> 0 to 1
            u_normalized = (vert.co.x - x_min) / x_range
            v_normalized = (vert.co.y - y_min) / y_range

            # Map to texture rectangle
            u = u_min + u_normalized * (u_max - u_min)
            v = v_min + v_normalized * (v_max - v_min)

            loop[uv_layer_bm].uv = (u, v)

    # Write bmesh back to mesh
    bm.to_mesh(mesh)
    bm.free()

    # Update mesh
    mesh.update()

    return petal_index


def apply_petal_uv_to_flower(flower_root_obj):
    """
    Apply UV mapping to all petals in a flower

    Args:
        flower_root_obj: Root empty object of the flower

    Returns:
        int: Number of petals UV mapped
    """
    petal_count = 0

    # Find all petal child objects
    for child in flower_root_obj.children:
        if child.type == "MESH" and "petal" in child.name.lower():
            apply_petal_uv_planar(child)
            petal_count += 1

    return petal_count


def print_petal_uv_info():
    """Print information about petal UV mapping"""
    print(f"\nPetal UV Mapping Configuration:")
    print(f"  Texture size: {TEXTURE_WIDTH}x{TEXTURE_HEIGHT}")
    print(f"  Petal size: {PETAL_WIDTH}x{PETAL_HEIGHT}")
    print(f"  Number of petal variations: {len(PETAL_POSITIONS)}")
    print(f"\nPetal UV rectangles:")

    for i, (x, y) in enumerate(PETAL_POSITIONS):
        u_min, v_min, u_max, v_max = get_petal_uv_rect(i)
        print(f"    Petal {i}: pixels ({x:4d}, {y:4d}) -> UV ({u_min:.4f}, {v_min:.4f}) to ({u_max:.4f}, {v_max:.4f})")
