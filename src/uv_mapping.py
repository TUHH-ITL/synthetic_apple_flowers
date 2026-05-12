"""UV mapping for apple tree leaves using a 4K texture atlas."""

import random

import bmesh
import bpy


TEXTURE_WIDTH = 4096
TEXTURE_HEIGHT = 4096

LEAF_WIDTH = 520  # Default width; individual widths vary (see LEAF_WIDTHS)

# Top-left corners of 25 leaf variations (x, y in pixels),
# cropped to actual content bounds to remove transparent padding.
LEAF_POSITIONS = [
    (355, 254),
    (1111, 214),
    (1884, 139),
    (2614, 166),
    (3469, 200),
    (386, 1038),
    (1159, 1052),
    (1938, 1057),
    (2675, 1068),
    (3482, 1106),
    (349, 1807),
    (1162, 1775),
    (1942, 1775),
    (2712, 1842),
    (3384, 1900),
    (370, 2619),
    (1148, 2654),
    (1940, 2646),
    (2675, 2633),
    (520, 2353),
    (360, 3416),
    (1155, 3428),
    (1915, 3513),
    (2674, 3514),
    (3428, 3431),
]

LEAF_HEIGHTS = [
    510, 642, 734, 591, 486,
    592, 604, 541, 554, 425,
    558, 605, 635, 554, 400,
    431, 380, 411, 424, 660,
    433, 459, 313, 402, 561,
]

LEAF_WIDTHS = [
    337, 412, 446, 437, 390, 372, 343, 379, 318, 279,
    327, 316, 315, 286, 328, 291, 295, 296, 270, 141,
    302, 263, 313, 402, 321,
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


def get_leaf_uv_rect(leaf_index):
    """Return the UV rectangle for a specific leaf variation.

    Uses the actual content bounds (cropped to visible pixels) for each leaf.

    Args:
        leaf_index: Index of leaf variation (0-24)

    Returns:
        tuple: (u_min, v_min, u_max, v_max)
    """
    if leaf_index < 0 or leaf_index >= len(LEAF_POSITIONS):
        raise ValueError(f"Leaf index {leaf_index} out of range (0-{len(LEAF_POSITIONS)-1})")

    x, y = LEAF_POSITIONS[leaf_index]
    width = LEAF_WIDTHS[leaf_index]
    height = LEAF_HEIGHTS[leaf_index]

    u_min, v_max = pixel_to_uv(x, y)
    u_max, v_min = pixel_to_uv(x + width, y + height)

    return (u_min, v_min, u_max, v_max)


def apply_leaf_uv_mapping(tree_obj, material_slot_index=1):
    """Apply UV mapping to leaf faces in the tree mesh.

    Each leaf face is randomly assigned one of 25 leaf variations from the texture atlas.

    Args:
        tree_obj: Tree mesh object
        material_slot_index: Material slot index for leaves (default: 1)

    Returns:
        int: Number of leaf faces mapped
    """
    print(f"\n[Applying UV Mapping to Leaves]")

    if bpy.context.object and bpy.context.object.mode != 'OBJECT':
        bpy.ops.object.mode_set(mode='OBJECT')

    mesh = tree_obj.data

    if not mesh.uv_layers:
        uv_layer = mesh.uv_layers.new(name="UVMap")
    else:
        uv_layer = mesh.uv_layers.active

    bm = bmesh.new()
    bm.from_mesh(mesh)

    uv_layer_bm = bm.loops.layers.uv.verify()

    leaf_face_count = 0

    for face in bm.faces:
        if face.material_index != material_slot_index:
            continue

        leaf_index = random.randint(0, len(LEAF_POSITIONS) - 1)
        u_min, v_min, u_max, v_max = get_leaf_uv_rect(leaf_index)

        if len(face.loops) == 4:
            # Rotate 270° to align stem-to-tip with texture bottom-to-top.
            face.loops[0][uv_layer_bm].uv = (u_min, v_min)
            face.loops[1][uv_layer_bm].uv = (u_min, v_max)
            face.loops[2][uv_layer_bm].uv = (u_max, v_max)
            face.loops[3][uv_layer_bm].uv = (u_max, v_min)
        elif len(face.loops) == 3:
            face.loops[0][uv_layer_bm].uv = (u_min, v_min)
            face.loops[1][uv_layer_bm].uv = (u_min, v_max)
            face.loops[2][uv_layer_bm].uv = (u_max, (v_min + v_max) / 2)
        else:
            for i, loop in enumerate(face.loops):
                u = u_min + (u_max - u_min) * (i % 2)
                v = v_min + (v_max - v_min) * (1 if i >= len(face.loops) / 2 else 0)
                loop[uv_layer_bm].uv = (u, v)

        leaf_face_count += 1

    bm.to_mesh(mesh)
    bm.free()
    mesh.update()

    print(f"  ✓ Mapped {leaf_face_count} leaf faces to {len(LEAF_POSITIONS)} texture variations")
    print(f"  ✓ UV layer: {uv_layer.name}")

    return leaf_face_count


def print_uv_mapping_info():
    """Print leaf UV mapping configuration."""
    print("\nLeaf UV Mapping Configuration:")
    print(f"  Texture size: {TEXTURE_WIDTH}x{TEXTURE_HEIGHT}")
    print(f"  Leaf sizes: {min(LEAF_WIDTHS)}x{min(LEAF_HEIGHTS)} to {max(LEAF_WIDTHS)}x{max(LEAF_HEIGHTS)} (variable)")
    print(f"  Number of leaf variations: {len(LEAF_POSITIONS)}")
    print(f"\nLeaf UV rectangles:")

    for i, (x, y) in enumerate(LEAF_POSITIONS):
        u_min, v_min, u_max, v_max = get_leaf_uv_rect(i)
        print(f"    Leaf {i:2d}: pixels ({x:4d}, {y:4d}) -> UV ({u_min:.4f}, {v_min:.4f}) to ({u_max:.4f}, {v_max:.4f})")
