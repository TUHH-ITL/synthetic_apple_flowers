"""UV mapping for flower petals using a texture atlas with 5 petal variations."""

import random
import bmesh


TEXTURE_WIDTH = 1024
TEXTURE_HEIGHT = 1024

PETAL_WIDTH = 190
PETAL_HEIGHT = 240

# Top-left corners of 5 petal variations (x, y in pixels).
PETAL_POSITIONS = [
    (41, 388),
    (232, 388),
    (418, 388),
    (608, 388),
    (796, 388),
]


def pixel_to_uv(x, y):
    """Convert pixel coordinates to UV coordinates.

    Image origin (0,0) is top-left; UV origin (0,0) is bottom-left, so Y is flipped.

    Args:
        x: X pixel coordinate
        y: Y pixel coordinate

    Returns:
        (u, v): UV coordinates in [0, 1]
    """
    u = x / TEXTURE_WIDTH
    v = 1.0 - (y / TEXTURE_HEIGHT)
    return (u, v)


def get_petal_uv_rect(petal_index):
    """Return the UV rectangle for a specific petal variation.

    Args:
        petal_index: Index of petal variation (0-4)

    Returns:
        tuple: (u_min, v_min, u_max, v_max)
    """
    if petal_index < 0 or petal_index >= len(PETAL_POSITIONS):
        raise ValueError(f"Petal index {petal_index} out of range (0-{len(PETAL_POSITIONS)-1})")

    x, y = PETAL_POSITIONS[petal_index]
    u_min, v_max = pixel_to_uv(x, y)
    u_max, v_min = pixel_to_uv(x + PETAL_WIDTH, y + PETAL_HEIGHT)

    return (u_min, v_min, u_max, v_max)


def apply_petal_uv_planar(mesh_obj, petal_index=None):
    """Apply planar UV mapping to a petal mesh object.

    The petal geometry has:
    - Base (attachment point) at Y=0
    - Tip at Y=length
    - Width along X axis
    - Curvature along Z axis (ignored for UV mapping)

    Args:
        mesh_obj: Petal mesh object
        petal_index: Which petal texture to use (0-4), or None for random

    Returns:
        int: The petal index used
    """
    if petal_index is None:
        petal_index = random.randint(0, len(PETAL_POSITIONS) - 1)

    u_min, v_min, u_max, v_max = get_petal_uv_rect(petal_index)

    mesh = mesh_obj.data

    if not mesh.uv_layers:
        mesh.uv_layers.new(name="UVMap")
    uv_layer = mesh.uv_layers.active

    bm = bmesh.new()
    bm.from_mesh(mesh)

    uv_layer_bm = bm.loops.layers.uv.verify()

    if len(bm.verts) == 0:
        bm.free()
        return petal_index

    x_coords = [v.co.x for v in bm.verts]
    y_coords = [v.co.y for v in bm.verts]

    x_min, x_max = min(x_coords), max(x_coords)
    y_min, y_max = min(y_coords), max(y_coords)

    x_range = x_max - x_min if x_max != x_min else 1.0
    y_range = y_max - y_min if y_max != y_min else 1.0

    for face in bm.faces:
        for loop in face.loops:
            vert = loop.vert

            u_normalized = (vert.co.x - x_min) / x_range
            v_normalized = (vert.co.y - y_min) / y_range

            u = u_min + u_normalized * (u_max - u_min)
            v = v_min + v_normalized * (v_max - v_min)

            loop[uv_layer_bm].uv = (u, v)

    bm.to_mesh(mesh)
    bm.free()
    mesh.update()

    return petal_index


def apply_petal_uv_to_flower(flower_root_obj):
    """Apply UV mapping to all petals in a flower.

    Args:
        flower_root_obj: Root empty object of the flower

    Returns:
        int: Number of petals UV mapped
    """
    petal_count = 0

    for child in flower_root_obj.children:
        if child.type == "MESH" and "petal" in child.name.lower():
            apply_petal_uv_planar(child)
            petal_count += 1

    return petal_count


def print_petal_uv_info():
    """Print petal UV mapping configuration."""
    print(f"\nPetal UV Mapping Configuration:")
    print(f"  Texture size: {TEXTURE_WIDTH}x{TEXTURE_HEIGHT}")
    print(f"  Petal size: {PETAL_WIDTH}x{PETAL_HEIGHT}")
    print(f"  Number of petal variations: {len(PETAL_POSITIONS)}")
    print(f"\nPetal UV rectangles:")

    for i, (x, y) in enumerate(PETAL_POSITIONS):
        u_min, v_min, u_max, v_max = get_petal_uv_rect(i)
        print(f"    Petal {i}: pixels ({x:4d}, {y:4d}) -> UV ({u_min:.4f}, {v_min:.4f}) to ({u_max:.4f}, {v_max:.4f})")
