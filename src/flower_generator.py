"""Paste into Blender's scripting workspace to generate randomized flower models.
All dimensions in MILLIMETERS, converted to Blender units (1 BU = 1mm)
"""

import math
import random

import bmesh
import bpy
from mathutils import Vector

# Import PBR material functions
from .material_setup import create_petal_material

# ============================================================================
# MEASUREMENTS (in millimeters)
# ============================================================================


class AppleFlowerSpec:
    """Real-world apple blossom measurements"""

    # Petals - dimensions for realistic roundish/obovate shape
    PETAL_LENGTH = (15, 25)  # mm
    PETAL_WIDTH_RATIO = (
        0.65,
        0.85,
    )  # width-to-length ratio for realistic variation
    PETAL_THICKNESS = (0.2, 0.4)  # mm

    # Stamens
    STAMEN_COUNT = (15, 25)  # typically ~20
    FILAMENT_LENGTH = (4, 7)  # mm
    FILAMENT_THICKNESS = (0.2, 0.4)  # mm
    ANTHER_LENGTH = (1.5, 2.5)  # mm
    ANTHER_WIDTH = 1.0  # mm

    # Receptacle/Hypanthium
    RECEPTACLE_DIAMETER = (4, 6)  # mm
    RECEPTACLE_HEIGHT = (3, 5)  # mm

    # Sepals
    SEPAL_COUNT = 5
    SEPAL_LENGTH = (5, 8)  # mm
    SEPAL_WIDTH = (1, 2)  # mm

    # Pedicel (stem)
    PEDICEL_LENGTH = (15, 30)  # mm
    PEDICEL_DIAMETER = (1, 2)  # mm

    # Overall flower
    FLOWER_DIAMETER = (30, 45)  # mm (open)
    FLOWER_HEIGHT = (20, 30)  # mm


# Scale factor: 1 Blender unit = 1mm (convenient scale)
MM_TO_BU = 1.0


def mm(value):
    """Convert mm to Blender units"""
    return value * MM_TO_BU


def random_range(min_max_tuple, variation=0.2):
    """Get random value in range with optional extra variation"""
    min_val, max_val = min_max_tuple
    base = random.uniform(min_val, max_val)
    if variation > 0:
        base *= random.uniform(1 - variation, 1 + variation)
    return mm(base)


# ============================================================================
# B-SPLINE UTILITIES
# ============================================================================


def evaluate_bspline(control_points, t):
    """Cubic B-spline evaluation"""
    if t <= 0:
        return control_points[0]
    if t >= 1:
        return control_points[-1]

    n = len(control_points) - 1
    segment = int(t * (n - 2))
    segment = max(0, min(segment, n - 3))
    local_t = (t * (n - 2)) - segment

    u = local_t
    b0 = (1 - u) ** 3 / 6
    b1 = (3 * u**3 - 6 * u**2 + 4) / 6
    b2 = (-3 * u**3 + 3 * u**2 + 3 * u + 1) / 6
    b3 = u**3 / 6

    i = segment
    if i + 3 < len(control_points):
        p0, p1, p2, p3 = control_points[i : i + 4]
        return p0 * b0 + p1 * b1 + p2 * b2 + p3 * b3
    return control_points[-1]


# ============================================================================
# PETAL (18-25mm long, 10-18mm wide, 0.2-0.4mm thick)
# ============================================================================


def create_petal_object(
    params,
    petal_id,
    base_length,
    base_width_ratio,
    name="Petal",
):
    """Create oval/obovate petal with dimensions.

    Uses flower-level base dimensions with only ±5% per-petal variation
    Width is calculated from length * width_ratio for realistic roundish/obovate shapes
    Stage-specific curvature: pink_bud=very convex, early_bloom=moderately convex, full_bloom=slight convex/concave
    """
    bm = bmesh.new()
    stage = params["stage"]

    # Use flower-level base dimensions with only ±5% per-petal variation
    length = base_length * random.uniform(0.95, 1.05)
    width = (
        length * base_width_ratio * random.uniform(0.95, 1.05)
    )  # Width derived from length and ratio

    # Pink buds: shorter petals (1/3 to 2/3 of normal size)
    if stage == "pink_bud":
        length *= random.uniform(0.33, 0.67)
        curvature_strength = random.uniform(0.9, 1.1)
        fold_strength = random.uniform(10.0, 15)  # Strong fold for closed bud
    elif stage == "early_bloom":
        curvature_strength = random.uniform(
            0.4,
            0.6,
        )  # Around 0.5 with variation
        fold_strength = random.uniform(2.8, 5.2)  # Medium fold
    else:  # full_bloom
        curvature_strength = random.uniform(
            0.15,
            0.25,
        )  # Around 0.2 with variation
        fold_strength = random.uniform(0.0, 0.3)  # Minimal to no fold

    # Oval/obovate shape - pink buds wider at base
    if stage == "pink_bud":
        # Wider at bottom, rounder overall for bud
        left_outline = [
            Vector((-width * 0.25, 0, 0)),  # Wider base for bud
            Vector((-width * 0.45, length * 0.20, 0)),  # Wide quickly
            Vector((-width * 0.50, length * 0.40, 0)),  # Widest earlier
            Vector((-width * 0.48, length * 0.60, 0)),
            Vector((-width * 0.35, length * 0.85, 0)),  # Taper to tip
            Vector((0, length, 0)),  # Tip
        ]
    else:
        # Normal obovate shape (wider toward tip)
        left_outline = [
            Vector((-width * 0.05, 0, 0)),  # Narrow base
            Vector((-width * 0.25, length * 0.25, 0)),
            Vector((-width * 0.45, length * 0.50, 0)),  # Widest ~halfway
            Vector((-width * 0.50, length * 0.70, 0)),
            Vector((-width * 0.35, length * 0.90, 0)),  # Taper to tip
            Vector((0, length, 0)),  # Tip
        ]

    right_outline = [Vector((-p.x, p.y, p.z)) for p in left_outline]

    # Sample curves
    samples = 24
    subdivisions_across = 8  # Number of vertices across the width

    # First pass: create the curved petal outline
    all_verts = []

    for i in range(samples):
        t = i / (samples - 1)
        left_pt = evaluate_bspline(left_outline, t)
        right_pt = evaluate_bspline(right_outline, t)

        # Stage-specific curvature falloff (front-to-back curvature when viewing from side)
        if stage == "pink_bud":
            curve_falloff = -math.cos(t * math.pi / 4)
        elif stage == "early_bloom":
            curve_falloff = -math.cos(t * math.pi / 2.7)
        else:
            curve_falloff = math.sin(t * math.pi)

        curve_amount = curvature_strength * abs(left_pt.x) * curve_falloff
        left_pt.z += curve_amount
        right_pt.z += curve_amount

        # Create vertices across the width (from left to right)
        row_verts = []
        for j in range(subdivisions_across):
            u = j / (subdivisions_across - 1)  # 0 = left edge, 1 = right edge

            # Interpolate between left and right
            x = left_pt.x + u * (right_pt.x - left_pt.x)
            y = left_pt.y + u * (right_pt.y - left_pt.y)
            z = left_pt.z + u * (right_pt.z - left_pt.z)

            # Apply fold: modify X based on distance from centerline (u=0.5)
            # Fold creates a trough/channel along the centerline
            fold_falloff = 1.0 - t * 0.5  # Strongest at base, weaker at tip
            distance_from_center = abs(u - 0.5)  # 0 at center, 0.5 at edges

            # Positive fold_amount makes edges come together (trough)
            # The fold modifies X to bring edges inward
            fold_amount = (
                1 * fold_strength * distance_from_center * fold_falloff
            )
            fold_factor = 1.0 - fold_amount * 0.15  # Reduce X by up to 15%

            z *= fold_factor

            vert = bm.verts.new((x, y, z))
            row_verts.append(vert)

        all_verts.append(row_verts)

    # Add subtle mesh noise for organic variation (similar to fold)
    # Random noise intensity per petal
    noise_intensity = random.uniform(0.05, 0.15)  # mm
    noise_scale = random.uniform(8.0, 15.0)  # Frequency of noise

    # Apply noise displacement to all vertices
    for row in all_verts:
        for vert in row:
            # Use vertex position for noise sampling (pseudo-random based on position)
            noise_x = (
                math.sin(
                    vert.co.x * noise_scale + vert.co.y * noise_scale * 0.7,
                )
                * noise_intensity
            )
            noise_y = (
                math.cos(
                    vert.co.x * noise_scale * 0.6 + vert.co.y * noise_scale,
                )
                * noise_intensity
            )
            noise_z = (
                math.sin(
                    vert.co.x * noise_scale * 0.8
                    + vert.co.y * noise_scale * 1.2,
                )
                * noise_intensity
                * 0.5
            )

            # Apply noise displacement
            vert.co.x += noise_x
            vert.co.y += noise_y
            vert.co.z += noise_z

    # Create faces connecting the rows
    for i in range(len(all_verts) - 1):
        for j in range(subdivisions_across - 1):
            v1 = all_verts[i][j]
            v2 = all_verts[i][j + 1]
            v3 = all_verts[i + 1][j + 1]
            v4 = all_verts[i + 1][j]
            bm.faces.new([v1, v2, v3, v4])

    mesh = bpy.data.meshes.new(f"{name}_{petal_id}")
    bm.to_mesh(mesh)
    bm.free()

    obj = bpy.data.objects.new(f"{name}_{petal_id}", mesh)

    # Use PBR materials from material_setup.py
    # Pink level based on flower stage for realistic appearance
    if stage == "pink_bud":
        pink_level = "heavy"  # Deep pink for closed buds
    elif stage == "early_bloom":
        pink_level = "light"  # Light pink for opening flowers
    else:  # full_bloom
        pink_level = "white"  # Nearly white for fully open flowers

    mat = create_petal_material(pink_level=pink_level)
    obj.data.materials.append(mat)

    for poly in mesh.polygons:
        poly.use_smooth = True

    return obj


# ============================================================================
# STAMEN (4-7mm filament, 1.5-2.5mm anther)
# ============================================================================


def create_stamen_object(params, stamen_id, name="Stamen"):
    """Create stamen with curved filament"""
    bm = bmesh.new()
    spec = AppleFlowerSpec()

    # Dimensions
    filament_length = random_range(spec.FILAMENT_LENGTH, variation=0.2)
    filament_radius = random_range(spec.FILAMENT_THICKNESS, variation=0.2) / 2
    anther_length = random_range(spec.ANTHER_LENGTH, variation=0.2)
    anther_width = mm(spec.ANTHER_WIDTH) / 2

    segments = 6

    # Filament with slight curve (not straight!)
    curve_amount = random.uniform(0.3, 0.8)  # mm lateral displacement
    filament_segments = 6

    for seg_i in range(filament_segments):
        t = seg_i / (filament_segments - 1)
        z = filament_length * t

        # Curve: slight S-curve or simple arc
        x_offset = curve_amount * math.sin(t * math.pi)

        for j in range(segments):
            angle = (j / segments) * 2 * math.pi
            x = filament_radius * math.cos(angle) + x_offset
            y = filament_radius * math.sin(angle)
            bm.verts.new((x, y, z))

    bm.verts.ensure_lookup_table()

    # Connect filament
    for i in range(filament_segments - 1):
        for j in range(segments):
            j_next = (j + 1) % segments
            idx1 = i * segments + j
            idx2 = i * segments + j_next
            idx3 = (i + 1) * segments + j_next
            idx4 = (i + 1) * segments + j
            bm.faces.new(
                [
                    bm.verts[idx1],
                    bm.verts[idx2],
                    bm.verts[idx3],
                    bm.verts[idx4],
                ],
            )

    # Anther at top
    anther_base_z = filament_length
    anther_top_z = anther_base_z + anther_length

    # Anther bottom
    anther_bot_verts = []
    for j in range(segments):
        angle = (j / segments) * 2 * math.pi
        x = anther_width * math.cos(angle)
        y = anther_width * math.sin(angle)
        anther_bot_verts.append(bm.verts.new((x, y, anther_base_z)))

    # Anther top
    anther_top_verts = []
    for j in range(segments):
        angle = (j / segments) * 2 * math.pi
        x = anther_width * math.cos(angle)
        y = anther_width * math.sin(angle)
        anther_top_verts.append(bm.verts.new((x, y, anther_top_z)))

    bm.verts.ensure_lookup_table()

    # Connect anther
    for i in range(segments):
        i_next = (i + 1) % segments
        bm.faces.new(
            [
                anther_bot_verts[i],
                anther_bot_verts[i_next],
                anther_top_verts[i_next],
                anther_top_verts[i],
            ],
        )

    # Cap anther
    bm.faces.new(anther_top_verts)

    mesh = bpy.data.meshes.new(f"{name}_{stamen_id}")
    bm.to_mesh(mesh)
    bm.free()

    obj = bpy.data.objects.new(f"{name}_{stamen_id}", mesh)

    # Yellow anther, white filament
    mat = create_material(f"Stamen_Mat_{stamen_id}", (1.0, 0.85, 0.3, 1.0))
    obj.data.materials.append(mat)

    for poly in mesh.polygons:
        poly.use_smooth = True

    return obj


# ============================================================================
# RECEPTACLE/HYPANTHIUM (4-6mm diameter, 3-5mm height)
# ============================================================================


def create_receptacle_object(params, name="Receptacle"):
    """Create cup-shaped receptacle"""
    bm = bmesh.new()
    spec = AppleFlowerSpec()

    diameter = random_range(spec.RECEPTACLE_DIAMETER, variation=0.2)
    height = random_range(spec.RECEPTACLE_HEIGHT, variation=0.2)
    radius = diameter / 2

    segments_circ = 16
    segments_height = 6

    for i in range(segments_height):
        t = i / (segments_height - 1)
        r = radius * math.sqrt(t)  # Flares toward top
        z = -height * (1 - t)  # Bottom to top

        for j in range(segments_circ):
            angle = (j / segments_circ) * 2 * math.pi
            x = r * math.cos(angle)
            y = r * math.sin(angle)
            bm.verts.new((x, y, z))

    bm.verts.ensure_lookup_table()

    # Faces
    for i in range(segments_height - 1):
        for j in range(segments_circ):
            j_next = (j + 1) % segments_circ
            idx1 = i * segments_circ + j
            idx2 = i * segments_circ + j_next
            idx3 = (i + 1) * segments_circ + j_next
            idx4 = (i + 1) * segments_circ + j
            bm.faces.new(
                [
                    bm.verts[idx1],
                    bm.verts[idx2],
                    bm.verts[idx3],
                    bm.verts[idx4],
                ],
            )

    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()

    obj = bpy.data.objects.new(name, mesh)

    mat = create_material("Receptacle_Mat", (0.6, 0.7, 0.5, 1.0))
    obj.data.materials.append(mat)

    return obj


# ============================================================================
# SEPAL (5-8mm long, 1-2mm wide, green, narrow)
# ============================================================================


def create_sepal_object(params, sepal_id, name="Sepal"):
    """Create narrow, pointed sepal"""
    bm = bmesh.new()
    spec = AppleFlowerSpec()

    length = random_range(spec.SEPAL_LENGTH, variation=0.2)
    width = random_range(spec.SEPAL_WIDTH, variation=0.2)

    segments = 10

    left_verts = []
    right_verts = []

    for i in range(segments):
        t = i / (segments - 1)
        y = length * t

        # Narrow shape: widest at base, tapers to point
        w = width * (1 - t * 0.9)

        z = -mm(1) * t * t * t  # Curves back more with cubic falloff

        left_verts.append(bm.verts.new((-w / 2, y, z)))
        right_verts.append(bm.verts.new((w / 2, y, z)))

    # Faces
    for i in range(len(left_verts) - 1):
        bm.faces.new(
            [
                left_verts[i],
                left_verts[i + 1],
                right_verts[i + 1],
                right_verts[i],
            ],
        )

    mesh = bpy.data.meshes.new(f"{name}_{sepal_id}")
    bm.to_mesh(mesh)
    bm.free()

    obj = bpy.data.objects.new(f"{name}_{sepal_id}", mesh)

    # Dark green
    mat = create_material(f"Sepal_Mat_{sepal_id}", (0.25, 0.5, 0.25, 1.0))
    obj.data.materials.append(mat)

    return obj


# ============================================================================
# PEDICEL (15-30mm long, 1-2mm diameter)
# ============================================================================


def create_pedicel_object(params, name="Pedicel"):
    """Create flower stem"""
    bm = bmesh.new()
    spec = AppleFlowerSpec()

    length = random_range(spec.PEDICEL_LENGTH, variation=0.2)
    diameter = random_range(spec.PEDICEL_DIAMETER, variation=0.2)
    radius = diameter / 2

    segments = 8
    length_segments = 8

    for i in range(length_segments):
        t = i / (length_segments - 1)
        z = -length * t

        # Slight taper and curve
        r = radius * (1 - t * 0.1)
        x_offset = mm(0.5) * math.sin(t * math.pi)

        for j in range(segments):
            angle = (j / segments) * 2 * math.pi
            x = r * math.cos(angle) + x_offset
            y = r * math.sin(angle)
            bm.verts.new((x, y, z))

    bm.verts.ensure_lookup_table()

    # Faces
    for i in range(length_segments - 1):
        for j in range(segments):
            j_next = (j + 1) % segments
            idx1 = i * segments + j
            idx2 = i * segments + j_next
            idx3 = (i + 1) * segments + j_next
            idx4 = (i + 1) * segments + j
            bm.faces.new(
                [
                    bm.verts[idx1],
                    bm.verts[idx2],
                    bm.verts[idx3],
                    bm.verts[idx4],
                ],
            )

    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()

    obj = bpy.data.objects.new(name, mesh)

    # Green/brown stem
    mat = create_material("Pedicel_Mat", (0.45, 0.55, 0.35, 1.0))
    obj.data.materials.append(mat)

    for poly in mesh.polygons:
        poly.use_smooth = True

    return obj


# ============================================================================
# MATERIAL HELPER
# ============================================================================


def create_material(name, color):
    """Create material"""
    mat = bpy.data.materials.get(name)
    if mat:
        return mat

    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Base Color"].default_value = color
        bsdf.inputs["Roughness"].default_value = 0.4
        if "Specular IOR Level" in bsdf.inputs:
            bsdf.inputs["Specular IOR Level"].default_value = 0.3
        elif "Specular" in bsdf.inputs:
            bsdf.inputs["Specular"].default_value = 0.3
    return mat


# ============================================================================
# ASSEMBLY
# ============================================================================


def create_flower(params, variant_id):
    """Assemble complete flower with dimensions."""
    spec = AppleFlowerSpec()
    flower_name = f"Flower_{variant_id:03d}"
    parts = {}
    stage = params["stage"]

    # Generate flower-level base dimensions (all petals similar size)
    base_petal_length = random_range(spec.PETAL_LENGTH, variation=0.25)
    # Width ratio determines petal roundness (0.65=elongated obovate, 0.85=nearly circular)
    base_width_ratio = random.uniform(*spec.PETAL_WIDTH_RATIO)

    # 1. Pedicel
    parts["pedicel"] = create_pedicel_object(params, f"{flower_name}_Pedicel")

    # 2. Receptacle
    parts["receptacle"] = create_receptacle_object(
        params,
        f"{flower_name}_Receptacle",
    )

    # 3. Sepals (5) - tilt will be set to match petals later
    parts["sepals"] = []

    for i in range(5):
        sepal = create_sepal_object(params, i, f"{flower_name}_Sepal")
        angle = (i / 5) * 2 * math.pi
        offset = mm(2)  # Closer to center
        sepal.location = (
            offset * math.cos(angle),
            offset * math.sin(angle),
            mm(-2),
        )
        # Rotation will be updated after we know petal tilt
        parts["sepals"].append(sepal)

    # 4. Petals (5) - with reduced, stage-specific tilt
    parts["petals"] = []

    # Stage-specific tilt ranges (REDUCED - mesh curvature does the work now)
    if stage == "pink_bud":
        # Minimal tilt - let mesh convexity create the closed bud shape
        tilt_base = random.uniform(0.1, 0.2)
        tilt_variation = 0.05
        petal_offset = mm(1)  # Very close together
    elif stage == "early_bloom":
        # Medium tilt for opening flowers
        tilt_base = random.uniform(0.5, 1.0)
        tilt_variation = 0.05
        petal_offset = mm(2)
    else:  # full_bloom
        # Very small outward tilt or nearly flat
        tilt_base = random.uniform(-0.05, 0.05)
        tilt_variation = 0.05
        petal_offset = mm(1)

    for i in range(5):
        petal = create_petal_object(
            params,
            i,
            base_petal_length,
            base_width_ratio,
            f"{flower_name}_Petal",
        )
        angle = (i / 5) * 2 * math.pi + (math.pi / 5)
        angle += random.uniform(-0.1, 0.1)

        petal.location = (
            petal_offset * math.cos(angle),
            petal_offset * math.sin(angle),
            0,
        )

        # Stage-specific tilt + small random variation
        tilt = tilt_base + random.uniform(-tilt_variation, tilt_variation)

        # Pink buds need extra 90° rotation to orient curved petals correctly
        if stage == "pink_bud":
            petal.rotation_euler = (tilt + math.pi / 2, 0, angle - math.pi / 2)
        else:
            petal.rotation_euler = (tilt, 0, angle - math.pi / 2)

        parts["petals"].append(petal)

    # Now set sepal tilt to match petal tilt but more bent back
    sepal_tilt = tilt_base + 0.4  # 0.4 radians (~23 degrees) more than petals
    for i, sepal in enumerate(parts["sepals"]):
        angle = (i / 5) * 2 * math.pi
        sepal.rotation_euler = (sepal_tilt, 0, angle - math.pi / 2)

    # 5. Stamens (15-25) - skip for pink buds
    parts["stamens"] = []
    if stage != "pink_bud":
        stamen_count = random.randint(*spec.STAMEN_COUNT)
        stamen_ring_radius = mm(3)

        for i in range(stamen_count):
            stamen = create_stamen_object(params, i, f"{flower_name}_Stamen")
            angle = (i / stamen_count) * 2 * math.pi + random.uniform(
                -0.2,
                0.2,
            )
            r = stamen_ring_radius * random.uniform(0.6, 1.0)

            stamen.location = (r * math.cos(angle), r * math.sin(angle), mm(1))
            stamen.rotation_euler = (
                random.uniform(-0.1, 0.1),
                random.uniform(-0.1, 0.1),
                angle,
            )
            parts["stamens"].append(stamen)

    return parts, flower_name


def organize_flower(parts, flower_name, collection):
    """Organize with empty root"""
    empty = bpy.data.objects.new(flower_name, None)
    empty.empty_display_type = "PLAIN_AXES"
    empty.empty_display_size = mm(1)
    collection.objects.link(empty)

    all_parts = (
        [parts["pedicel"], parts["receptacle"]]
        + parts["sepals"]
        + parts["petals"]
    )

    # Add stamens if present
    all_parts.extend(parts["stamens"])

    for obj in all_parts:
        collection.objects.link(obj)
        obj.parent = empty

    return empty


# ============================================================================
# GENERATION
# ============================================================================


def generate_flower_params(stage="full_bloom"):
    """Generate parameters with stage-specific colors and openness"""
    stages = {
        "pink_bud": {
            "openness": random.uniform(0.0, 0.05),  # Tightly closed
            "color": (0.95, 0.35, 0.50),  # Deep pink/red
        },
        "early_bloom": {
            "openness": random.uniform(0.6, 0.8),
            "color": (1.0, 0.85, 0.88),  # Light pink
        },
        "full_bloom": {
            "openness": 1.0,
            "color": (1.0, 0.95, 0.97),  # Nearly white
        },
    }

    s = stages[stage]
    # Add some color variation
    color = tuple(
        max(0, min(1, c + random.uniform(-0.05, 0.05))) for c in s["color"]
    )

    return {"stage": stage, "openness": s["openness"], "color": color}


def generate_flower_library(num_variants=30):
    collection = bpy.data.collections.get("FlowerVariants")
    if collection:
        for obj in list(collection.objects):
            bpy.data.objects.remove(obj)
        bpy.data.collections.remove(collection)

    collection = bpy.data.collections.new("FlowerVariants")
    bpy.context.scene.collection.children.link(collection)

    variants = []
    # Stage distribution based on num_variants parameter
    # Distribution: 20% pink_bud, 40% early_bloom, 40% full_bloom
    stage_distribution = [
        ("pink_bud", 0.20),  # Closed pink/red buds
        ("early_bloom", 0.40),  # Opening, curving inward
        ("full_bloom", 0.40),  # Fully open, curving outward
    ]

    # Calculate actual counts, ensuring at least 1 of each stage
    stages = []
    allocated = 0
    for stage, ratio in stage_distribution:
        count = max(1, int(num_variants * ratio))
        stages.append((stage, count))
        allocated += count

    # If we allocated too many due to rounding, reduce from largest group
    if allocated > num_variants:
        max_idx = max(range(len(stages)), key=lambda i: stages[i][1])
        stage, count = stages[max_idx]
        stages[max_idx] = (stage, count - (allocated - num_variants))

    # If we allocated too few, add to largest group
    elif allocated < num_variants:
        max_idx = max(range(len(stages)), key=lambda i: stages[i][1])
        stage, count = stages[max_idx]
        stages[max_idx] = (stage, count + (num_variants - allocated))

    variant_id = 0
    for stage, count in stages:
        for _ in range(count):
            params = generate_flower_params(stage)
            parts, name = create_flower(params, variant_id)
            root = organize_flower(parts, name, collection)
            root.hide_set(True)

            variants.append({"root": root, "parts": parts, "params": params})
            variant_id += 1

    return variants


if __name__ == "__main__":
    library = generate_flower_library(num_variants=30)
