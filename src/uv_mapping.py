"""
UV Mapping for Apple Tree Leaves

Maps leaf faces to specific rectangles in the 4K texture atlas
"""

import random
import bpy
import bmesh


# Texture dimensions
TEXTURE_WIDTH = 4096
TEXTURE_HEIGHT = 4096

# Leaf rectangle size (default width - individual widths vary slightly)
LEAF_WIDTH = 520

# Top-left corners of 25 leaf variations (x, y in pixels)
# These positions are ADJUSTED to the actual content bounds (cropped to remove transparency)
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

# Height of each leaf variation (cropped to actual content)
LEAF_HEIGHTS = [
    510,  # Leaf 0
    642,  # Leaf 1
    734,  # Leaf 2
    591,  # Leaf 3
    486,  # Leaf 4
    592,  # Leaf 5
    604,  # Leaf 6
    541,  # Leaf 7
    554,  # Leaf 8
    425,  # Leaf 9
    558,  # Leaf 10
    605,  # Leaf 11
    635,  # Leaf 12
    554,  # Leaf 13
    400,  # Leaf 14
    431,  # Leaf 15
    380,  # Leaf 16
    411,  # Leaf 17
    424,  # Leaf 18
    660,  # Leaf 19
    433,  # Leaf 20
    459,  # Leaf 21
    313,  # Leaf 22
    402,  # Leaf 23
    561,  # Leaf 24
]

# Width of each leaf variation (for future use if needed)
LEAF_WIDTHS = [
    337, 412, 446, 437, 390, 372, 343, 379, 318, 279,
    327, 316, 315, 286, 328, 291, 295, 296, 270, 141,
    302, 263, 313, 402, 321,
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


def get_leaf_uv_rect(leaf_index):
    """
    Get UV rectangle for a specific leaf variation

    Uses the actual content bounds (cropped to visible pixels) for each leaf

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

    # Convert corners to UV space
    # Top-left corner
    u_min, v_max = pixel_to_uv(x, y)

    # Bottom-right corner (add width/height)
    u_max, v_min = pixel_to_uv(x + width, y + height)

    return (u_min, v_min, u_max, v_max)


def apply_leaf_uv_mapping(tree_obj, material_slot_index=1):
    """
    Apply UV mapping to leaf faces in the tree mesh

    Each leaf face will be randomly assigned one of the 25 leaf variations
    from the texture atlas.

    Args:
        tree_obj: Tree mesh object
        material_slot_index: Material slot index for leaves (default: 1)

    Returns:
        int: Number of leaf faces mapped
    """
    print(f"\n[Applying UV Mapping to Leaves]")

    # Make sure we're in object mode
    if bpy.context.object and bpy.context.object.mode != 'OBJECT':
        bpy.ops.object.mode_set(mode='OBJECT')

    # Get the mesh
    mesh = tree_obj.data

    # Create or get UV layer
    if not mesh.uv_layers:
        uv_layer = mesh.uv_layers.new(name="UVMap")
    else:
        uv_layer = mesh.uv_layers.active

    # Use BMesh for easier face/vertex manipulation
    bm = bmesh.new()
    bm.from_mesh(mesh)

    # Get UV layer in bmesh
    uv_layer_bm = bm.loops.layers.uv.verify()

    # Count leaf faces
    leaf_face_count = 0

    # Process each face
    for face in bm.faces:
        # Check if this face uses the leaf material slot
        if face.material_index == material_slot_index:
            # Randomly select a leaf variation
            leaf_index = random.randint(0, len(LEAF_POSITIONS) - 1)
            u_min, v_min, u_max, v_max = get_leaf_uv_rect(leaf_index)

            # Get face loops (vertices in order around the face)
            # For a quad face, we'll map:
            #   loop[0] -> bottom-left  (u_min, v_min)
            #   loop[1] -> bottom-right (u_max, v_min)
            #   loop[2] -> top-right    (u_max, v_max)
            #   loop[3] -> top-left     (u_min, v_max)

            if len(face.loops) == 4:
                # Quad face (typical for leaves)
                # Rotate 270 degrees (or -90 degrees) to align stem-to-tip with texture bottom-to-top
                # This maps: loop 0->bottom-left, loop 1->top-left, loop 2->top-right, loop 3->bottom-right
                face.loops[0][uv_layer_bm].uv = (u_min, v_min)
                face.loops[1][uv_layer_bm].uv = (u_min, v_max)
                face.loops[2][uv_layer_bm].uv = (u_max, v_max)
                face.loops[3][uv_layer_bm].uv = (u_max, v_min)
            elif len(face.loops) == 3:
                # Triangle face
                face.loops[0][uv_layer_bm].uv = (u_min, v_min)
                face.loops[1][uv_layer_bm].uv = (u_min, v_max)
                face.loops[2][uv_layer_bm].uv = (u_max, (v_min + v_max) / 2)
            else:
                # N-gon - use simple mapping
                for i, loop in enumerate(face.loops):
                    # Distribute vertices around the rectangle
                    t = i / len(face.loops)
                    u = u_min + (u_max - u_min) * (i % 2)
                    v = v_min + (v_max - v_min) * (1 if i >= len(face.loops) / 2 else 0)
                    loop[uv_layer_bm].uv = (u, v)

            leaf_face_count += 1

    # Write bmesh back to mesh
    bm.to_mesh(mesh)
    bm.free()

    # Update mesh
    mesh.update()

    print(f"  ✓ Mapped {leaf_face_count} leaf faces to {len(LEAF_POSITIONS)} texture variations")
    print(f"  ✓ UV layer: {uv_layer.name}")

    return leaf_face_count


def print_uv_mapping_info():
    """
    Print information about the UV mapping setup
    """
    print("\nLeaf UV Mapping Configuration:")
    print(f"  Texture size: {TEXTURE_WIDTH}x{TEXTURE_HEIGHT}")
    print(f"  Leaf sizes: {min(LEAF_WIDTHS)}x{min(LEAF_HEIGHTS)} to {max(LEAF_WIDTHS)}x{max(LEAF_HEIGHTS)} (variable)")
    print(f"  Number of leaf variations: {len(LEAF_POSITIONS)}")
    print(f"\nLeaf UV rectangles:")

    for i, (x, y) in enumerate(LEAF_POSITIONS):
        u_min, v_min, u_max, v_max = get_leaf_uv_rect(i)
        print(f"    Leaf {i:2d}: pixels ({x:4d}, {y:4d}) -> UV ({u_min:.4f}, {v_min:.4f}) to ({u_max:.4f}, {v_max:.4f})")
