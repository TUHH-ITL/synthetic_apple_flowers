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

# Leaf rectangle size
LEAF_WIDTH = 520
LEAF_HEIGHT = 780

# Top-left corners of 25 leaf variations (x, y in pixels)
LEAF_POSITIONS = [
    (285, 124),
    (1052, 124),
    (1838, 93),
    (2575, 31),
    (3392, 0),
    (292, 873),
    (1064, 892),
    (1857, 971),
    (2581, 842),
    (3373, 786),
    (297, 1665),
    (1052, 1690),
    (1807, 1684),
    (2587, 1703),
    (3280, 1572),
    (253, 2463),
    (1027, 2432),
    (1813, 2488),
    (2544, 2462),
    (520, 2353),
    (216, 3126),
    (1022, 3107),
    (1788, 3095),
    (2532, 3169),
    (3318, 3212),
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

    Args:
        leaf_index: Index of leaf variation (0-24)

    Returns:
        tuple: (u_min, v_min, u_max, v_max)
    """
    if leaf_index < 0 or leaf_index >= len(LEAF_POSITIONS):
        raise ValueError(f"Leaf index {leaf_index} out of range (0-{len(LEAF_POSITIONS)-1})")

    x, y = LEAF_POSITIONS[leaf_index]

    # Convert corners to UV space
    # Top-left corner
    u_min, v_max = pixel_to_uv(x, y)

    # Bottom-right corner (add width/height)
    u_max, v_min = pixel_to_uv(x + LEAF_WIDTH, y + LEAF_HEIGHT)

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
                face.loops[0][uv_layer_bm].uv = (u_min, v_min)
                face.loops[1][uv_layer_bm].uv = (u_max, v_min)
                face.loops[2][uv_layer_bm].uv = (u_max, v_max)
                face.loops[3][uv_layer_bm].uv = (u_min, v_max)
            elif len(face.loops) == 3:
                # Triangle face
                face.loops[0][uv_layer_bm].uv = (u_min, v_min)
                face.loops[1][uv_layer_bm].uv = (u_max, v_min)
                face.loops[2][uv_layer_bm].uv = ((u_min + u_max) / 2, v_max)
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
    print(f"\nLeaf UV Mapping Configuration:")
    print(f"  Texture size: {TEXTURE_WIDTH}x{TEXTURE_HEIGHT}")
    print(f"  Leaf size: {LEAF_WIDTH}x{LEAF_HEIGHT}")
    print(f"  Number of leaf variations: {len(LEAF_POSITIONS)}")
    print(f"\nLeaf UV rectangles:")

    for i, (x, y) in enumerate(LEAF_POSITIONS):
        u_min, v_min, u_max, v_max = get_leaf_uv_rect(i)
        print(f"    Leaf {i:2d}: pixels ({x:4d}, {y:4d}) -> UV ({u_min:.4f}, {v_min:.4f}) to ({u_max:.4f}, {v_max:.4f})")
