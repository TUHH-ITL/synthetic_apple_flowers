"""PBR material creation for tree bark, leaves, and flower petals."""

import random
from pathlib import Path

import bpy


def get_project_root():
    """Return the project root directory."""
    if bpy.data.filepath:
        return Path(bpy.data.filepath).parent
    return Path.cwd()


def create_bark_material():
    """Create PBR bark material using beech bark textures.

    Returns:
        bpy.types.Material: The created bark material
    """
    mat_name = "TreeBark_Material"

    if mat_name in bpy.data.materials:
        return bpy.data.materials[mat_name]

    mat = bpy.data.materials.new(mat_name)
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    nodes.clear()

    assets_dir = get_project_root() / "assets" / "beech_bark_thspcaes_4k"

    textures = {
        "base_color": assets_dir / "Beech_Bark_thspcaes_4K_BaseColor.jpg",
        "normal": assets_dir / "Beech_Bark_thspcaes_4K_Normal.jpg",
        "roughness": assets_dir / "Beech_Bark_thspcaes_4K_Roughness.jpg",
        "displacement": assets_dir / "Beech_Bark_thspcaes_4K_Displacement.jpg",
        "ao": assets_dir / "Beech_Bark_thspcaes_4K_AO.jpg",
    }

    node_output = nodes.new("ShaderNodeOutputMaterial")
    node_output.location = (800, 0)

    node_bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    node_bsdf.location = (400, 0)

    node_tex_coord = nodes.new("ShaderNodeTexCoord")
    node_tex_coord.location = (-1200, 0)

    node_mapping = nodes.new("ShaderNodeMapping")
    node_mapping.inputs["Scale"].default_value = (4.0, 1.0, 1.0)
    node_mapping.location = (-1000, 0)
    links.new(node_tex_coord.outputs["UV"], node_mapping.inputs["Vector"])

    node_base_color = nodes.new("ShaderNodeTexImage")
    node_base_color.image = bpy.data.images.load(str(textures["base_color"]))
    node_base_color.location = (-400, 400)
    links.new(node_mapping.outputs["Vector"], node_base_color.inputs["Vector"])
    links.new(node_base_color.outputs["Color"], node_bsdf.inputs["Base Color"])

    node_normal_map = nodes.new("ShaderNodeNormalMap")
    node_normal_map.location = (0, -200)

    node_normal_tex = nodes.new("ShaderNodeTexImage")
    node_normal_tex.image = bpy.data.images.load(str(textures["normal"]))
    node_normal_tex.image.colorspace_settings.name = "Non-Color"
    node_normal_tex.location = (-400, -200)
    links.new(node_mapping.outputs["Vector"], node_normal_tex.inputs["Vector"])
    links.new(node_normal_tex.outputs["Color"], node_normal_map.inputs["Color"])
    links.new(node_normal_map.outputs["Normal"], node_bsdf.inputs["Normal"])

    node_roughness = nodes.new("ShaderNodeTexImage")
    node_roughness.image = bpy.data.images.load(str(textures["roughness"]))
    node_roughness.image.colorspace_settings.name = "Non-Color"
    node_roughness.location = (-400, 0)
    links.new(node_mapping.outputs["Vector"], node_roughness.inputs["Vector"])
    links.new(node_roughness.outputs["Color"], node_bsdf.inputs["Roughness"])

    node_ao = nodes.new("ShaderNodeTexImage")
    node_ao.image = bpy.data.images.load(str(textures["ao"]))
    node_ao.image.colorspace_settings.name = "Non-Color"
    node_ao.location = (-800, 400)
    links.new(node_mapping.outputs["Vector"], node_ao.inputs["Vector"])

    node_mix_ao = nodes.new("ShaderNodeMix")
    node_mix_ao.data_type = "RGBA"
    node_mix_ao.blend_type = "MULTIPLY"
    node_mix_ao.inputs["Factor"].default_value = 0.5
    node_mix_ao.location = (-200, 400)
    links.new(node_base_color.outputs["Color"], node_mix_ao.inputs["A"])
    links.new(node_ao.outputs["Color"], node_mix_ao.inputs["B"])
    links.new(node_mix_ao.outputs["Result"], node_bsdf.inputs["Base Color"])

    links.new(node_bsdf.outputs["BSDF"], node_output.inputs["Surface"])

    print(f"  ✓ Created bark material: {mat_name}")
    return mat


def create_leaf_material():
    """Create PBR leaf material with transparency and translucency.

    Returns:
        bpy.types.Material: The created leaf material
    """
    mat_name = "AppleLeaf_Material"

    if mat_name in bpy.data.materials:
        return bpy.data.materials[mat_name]

    mat = bpy.data.materials.new(mat_name)
    mat.use_nodes = True
    mat.blend_method = "CLIP"

    try:
        mat.shadow_method = "CLIP"
    except AttributeError:
        pass

    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    nodes.clear()

    assets_dir = get_project_root() / "assets" / "apple_tree_qfynd2_4k"

    textures = {
        "base_color": assets_dir / "Apple_Tree_qfynD2_4K_BaseColor.jpg",
        "normal": assets_dir / "Apple_Tree_qfynD2_4K_Normal.jpg",
        "roughness": assets_dir / "Apple_Tree_qfynD2_4K_Roughness.jpg",
        "opacity": assets_dir / "Apple_Tree_qfynD2_4K_Opacity.jpg",
        "translucency": assets_dir / "Apple_Tree_qfynD2_4K_Translucency.jpg",
        "displacement": assets_dir / "Apple_Tree_qfynD2_4K_Displacement.jpg",
    }

    node_output = nodes.new("ShaderNodeOutputMaterial")
    node_output.location = (800, 0)

    node_bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    node_bsdf.location = (400, 0)

    node_base_color = nodes.new("ShaderNodeTexImage")
    node_base_color.image = bpy.data.images.load(str(textures["base_color"]))
    node_base_color.location = (-600, 400)
    links.new(node_base_color.outputs["Color"], node_bsdf.inputs["Base Color"])

    node_normal_map = nodes.new("ShaderNodeNormalMap")
    node_normal_map.location = (0, -200)

    node_normal_tex = nodes.new("ShaderNodeTexImage")
    node_normal_tex.image = bpy.data.images.load(str(textures["normal"]))
    node_normal_tex.image.colorspace_settings.name = "Non-Color"
    node_normal_tex.location = (-400, -200)
    links.new(node_normal_tex.outputs["Color"], node_normal_map.inputs["Color"])
    links.new(node_normal_map.outputs["Normal"], node_bsdf.inputs["Normal"])

    node_roughness = nodes.new("ShaderNodeTexImage")
    node_roughness.image = bpy.data.images.load(str(textures["roughness"]))
    node_roughness.image.colorspace_settings.name = "Non-Color"
    node_roughness.location = (-400, 0)
    links.new(node_roughness.outputs["Color"], node_bsdf.inputs["Roughness"])

    node_opacity = nodes.new("ShaderNodeTexImage")
    node_opacity.image = bpy.data.images.load(str(textures["opacity"]))
    node_opacity.image.colorspace_settings.name = "Non-Color"
    node_opacity.location = (-400, 200)
    links.new(node_opacity.outputs["Color"], node_bsdf.inputs["Alpha"])

    node_translucency = nodes.new("ShaderNodeTexImage")
    node_translucency.image = bpy.data.images.load(str(textures["translucency"]))
    node_translucency.image.colorspace_settings.name = "sRGB"
    node_translucency.location = (-800, -400)

    node_multiply = nodes.new("ShaderNodeMix")
    node_multiply.data_type = "RGBA"
    node_multiply.blend_type = "MULTIPLY"
    node_multiply.inputs["Factor"].default_value = 1.0
    node_multiply.location = (-400, -400)
    links.new(node_translucency.outputs["Color"], node_multiply.inputs["A"])
    links.new(node_opacity.outputs["Color"], node_multiply.inputs["B"])

    node_translucent = nodes.new("ShaderNodeBsdfTranslucent")
    node_translucent.location = (200, -400)
    links.new(node_multiply.outputs["Result"], node_translucent.inputs["Color"])

    node_add_shader = nodes.new("ShaderNodeAddShader")
    node_add_shader.location = (600, 0)
    links.new(node_bsdf.outputs["BSDF"], node_add_shader.inputs[0])
    links.new(node_translucent.outputs["BSDF"], node_add_shader.inputs[1])
    links.new(node_add_shader.outputs["Shader"], node_output.inputs["Surface"])

    node_displacement_tex = nodes.new("ShaderNodeTexImage")
    node_displacement_tex.image = bpy.data.images.load(str(textures["displacement"]))
    node_displacement_tex.image.colorspace_settings.name = "Non-Color"
    node_displacement_tex.location = (200, -600)

    node_displacement = nodes.new("ShaderNodeDisplacement")
    node_displacement.inputs["Scale"].default_value = 0.2
    node_displacement.location = (400, -600)
    links.new(node_displacement_tex.outputs["Color"], node_displacement.inputs["Height"])
    links.new(node_displacement.outputs["Displacement"], node_output.inputs["Displacement"])

    print(f"  ✓ Created leaf material: {mat_name}")
    return mat


# The delivered petal base-colour textures are very close to neutral: measured
# in CIE Lab they sit at a* +0.05 (white) through +1.82 (heavy), while blossoms
# in both hand-annotated real sets measure a* +8.8 (Basler, overcast) and +8.3
# (ZED, direct sun). Two cameras under opposite lighting agreeing to within 0.5
# makes that a property of the flower, not the light, so the textures are simply
# not pink. Rather than repaint them, each is multiplied by a tint that lands the
# rendered blossom on a realistic hue while keeping the texture's own detail and
# most of its lightness.
#
# The multipliers below were solved numerically against the measured mean of
# each texture; scripts/analysis/compare_blossom_colour.py re-measures the
# rendered result against the real sets after any change here.
# The petal textures are a five-petal atlas on a grey sheet, not a single petal
# filling the image, so a blade whose UVs span the whole sheet samples all five
# petals plus the background and renders grey with white blotches. These are
# the atlas cells measured from opacity_map.png (blob bounding boxes).
PETAL_ATLAS_CELLS = 5
PETAL_ATLAS_U0 = 0.0410
PETAL_ATLAS_STRIDE = 0.1853
PETAL_ATLAS_W = 0.1817
PETAL_ATLAS_V0 = 0.3828
PETAL_ATLAS_H = 0.2295
# The measured cell is the blob's bounding box, so its border sits exactly on
# the atlas background. Sampling right up to it drags a grey fringe around the
# blade's rim, so the cell is inset by 2% on each side.
_INSET = 0.02
PETAL_ATLAS_U0 += PETAL_ATLAS_W * _INSET
PETAL_ATLAS_V0 += PETAL_ATLAS_H * _INSET
PETAL_ATLAS_W *= 1.0 - 2.0 * _INSET
PETAL_ATLAS_H *= 1.0 - 2.0 * _INSET


def normalise_petal_uv(mesh):
    """Rescale a petal's UV layer so the blade fills [0,1], creating one if
    the mesh has none.

    The two arms arrive here differently. The artist blade carries an authored
    unwrap, but it was made for a texture holding one centred petal, so it
    spans only u[0.21,0.82] of our atlas. The procedural blade has no UV layer
    at all, so every texture samples a single point and the petal comes out
    flat. Normalising both to [0,1] lets one Mapping node in the material put
    either of them on an atlas cell, which also keeps the A/B honest: the arms
    are then textured by the same path instead of one being untextured.

    Idempotent -- a layer already filling [0,1] is left as it is.
    """
    if not mesh.polygons:
        return

    layer = mesh.uv_layers.active
    if layer is None:
        layer = mesh.uv_layers.new(name="UVMap")
        # Planar project on the blade's local X/Y. The petal is modelled as a
        # near-flat sheet in that plane, so this is the unwrap an artist would
        # make by hand, and it costs no seam decisions.
        xs = [v.co.x for v in mesh.vertices]
        ys = [v.co.y for v in mesh.vertices]
        x0, x1 = min(xs), max(xs)
        y0, y1 = min(ys), max(ys)
        dx = (x1 - x0) or 1.0
        dy = (y1 - y0) or 1.0
        for poly in mesh.polygons:
            for loop_index in poly.loop_indices:
                co = mesh.vertices[mesh.loops[loop_index].vertex_index].co
                layer.data[loop_index].uv = ((co.x - x0) / dx, (co.y - y0) / dy)
        return

    us = [datum.uv[0] for datum in layer.data]
    vs = [datum.uv[1] for datum in layer.data]
    u0, u1 = min(us), max(us)
    v0, v1 = min(vs), max(vs)
    du = (u1 - u0) or 1.0
    dv = (v1 - v0) or 1.0
    for datum in layer.data:
        datum.uv = ((datum.uv[0] - u0) / du, (datum.uv[1] - v0) / dv)


PETAL_TINT = {
    "white": (1.0, 0.835, 0.770),    # a* +0.04 -> +4.0
    "light": (1.0, 0.765, 0.730),    # a* +0.31 -> +7.0
    "medium": (1.0, 0.715, 0.690),   # a* +0.88 -> +9.5
    "heavy": (1.0, 0.660, 0.660),    # a* +2.02 -> +13.0
}


def _flower_tint(nodes, links, location):
    """Per-flower tint factor, read off the object the petals were joined into.

    The renderer gives every placed flower its own colour by writing
    `petal_tint_log` -- the natural log of an RGB multiplier -- onto the joined
    flower object, drawn from the measured real petal distribution. Storing the
    log rather than the factor is what makes a flower without the property
    safe: an absent attribute reads as zero, exp(0) is 1, and the material
    renders exactly as it did before the property existed.
    """
    attribute = nodes.new("ShaderNodeAttribute")
    attribute.attribute_type = "OBJECT"
    attribute.attribute_name = "petal_tint_log"
    attribute.location = (location[0] - 600, location[1])
    split = nodes.new("ShaderNodeSeparateXYZ")
    split.location = (location[0] - 450, location[1])
    links.new(attribute.outputs["Vector"], split.inputs["Vector"])
    combine = nodes.new("ShaderNodeCombineColor")
    combine.location = (location[0] - 150, location[1])
    for i, (axis, channel) in enumerate((("X", "Red"), ("Y", "Green"), ("Z", "Blue"))):
        exp = nodes.new("ShaderNodeMath")
        exp.operation = "EXPONENT"
        exp.location = (location[0] - 300, location[1] - 60 * i)
        links.new(split.outputs[axis], exp.inputs[0])
        links.new(exp.outputs["Value"], combine.inputs[channel])
    return combine.outputs["Color"]


def _multiply(nodes, links, colour, factor, location):
    """Multiply a colour socket by a factor socket, returning the result socket."""
    node = nodes.new("ShaderNodeMix")
    node.data_type = "RGBA"
    node.blend_type = "MULTIPLY"
    node.inputs["Factor"].default_value = 1.0
    node.location = location
    links.new(colour, node.inputs["A"])
    links.new(factor, node.inputs["B"])
    return node.outputs["Result"]


def create_petal_material(pink_level="medium"):
    """Create PBR petal material with translucency.

    Args:
        pink_level: Color level — "white", "light", "medium", or "heavy"

    Returns:
        bpy.types.Material: The created petal material
    """
    mat_name = f"FlowerPetal_{pink_level}_Material"

    if mat_name in bpy.data.materials:
        return bpy.data.materials[mat_name]

    mat = bpy.data.materials.new(mat_name)
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    nodes.clear()

    if pink_level == "white":
        assets_dir = get_project_root() / "assets" / "petal_white"
    else:
        assets_dir = get_project_root() / "assets" / f"petal_pink_{pink_level}"

    base_color_files = {
        "white": "base_color_white.png",
        "light": "base_color_light_pink.png",
        "medium": "base_color_medium_pink.png",
        "heavy": "base_color_heavy_pink.png",
    }

    translucency_files = {
        "white": "translucency_map_white.png",
        "light": "translucency_pink.png",
        "medium": "translucency_pink.png",
        "heavy": "translucency_heavy_pink.png",
    }

    textures = {
        "base_color": assets_dir / base_color_files.get(pink_level, "base_color_medium_pink.png"),
        "normal": assets_dir / "normal_map.png",
        "roughness": assets_dir / "roughness_map.png",
        "opacity": assets_dir / "opacity_map.png",
        "translucency": assets_dir / translucency_files.get(pink_level, "translucency_pink.png"),
    }

    node_output = nodes.new("ShaderNodeOutputMaterial")
    node_output.location = (800, 0)

    node_bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    node_bsdf.location = (400, 0)

    # Put every texture on one cell of the five-petal atlas. Without this the
    # blade samples the whole sheet -- all five petals and the grey background
    # -- and renders as grey with white blotches. Object Info's per-object
    # Random picks the cell, so the five petals of a flower get different vein
    # patterns from one shared material instead of five copies of it.
    node_texcoord = nodes.new("ShaderNodeTexCoord")
    node_texcoord.location = (-1400, 200)

    node_objinfo = nodes.new("ShaderNodeObjectInfo")
    node_objinfo.location = (-1400, -100)

    node_cell = nodes.new("ShaderNodeMath")
    node_cell.operation = "MULTIPLY"
    node_cell.inputs[1].default_value = float(PETAL_ATLAS_CELLS)
    node_cell.location = (-1250, -100)
    links.new(node_objinfo.outputs["Random"], node_cell.inputs[0])

    node_cell_floor = nodes.new("ShaderNodeMath")
    node_cell_floor.operation = "FLOOR"
    node_cell_floor.location = (-1100, -100)
    links.new(node_cell.outputs["Value"], node_cell_floor.inputs[0])

    node_cell_u = nodes.new("ShaderNodeMath")
    node_cell_u.operation = "MULTIPLY_ADD"
    node_cell_u.inputs[1].default_value = PETAL_ATLAS_STRIDE
    node_cell_u.inputs[2].default_value = PETAL_ATLAS_U0
    node_cell_u.location = (-950, -100)
    links.new(node_cell_floor.outputs["Value"], node_cell_u.inputs[0])

    node_offset = nodes.new("ShaderNodeCombineXYZ")
    node_offset.inputs["Y"].default_value = PETAL_ATLAS_V0
    node_offset.location = (-800, -100)
    links.new(node_cell_u.outputs["Value"], node_offset.inputs["X"])

    node_mapping = nodes.new("ShaderNodeMapping")
    node_mapping.vector_type = "POINT"
    node_mapping.inputs["Scale"].default_value = (
        PETAL_ATLAS_W, PETAL_ATLAS_H, 1.0,
    )
    node_mapping.location = (-900, 200)
    links.new(node_texcoord.outputs["UV"], node_mapping.inputs["Vector"])
    links.new(node_offset.outputs["Vector"], node_mapping.inputs["Location"])

    node_base_color = nodes.new("ShaderNodeTexImage")
    node_base_color.image = bpy.data.images.load(str(textures["base_color"]))
    node_base_color.location = (-600, 400)
    links.new(node_mapping.outputs["Vector"], node_base_color.inputs["Vector"])

    # Tint toward a real blossom's hue. Multiplying attenuates green and blue
    # rather than adding red, which keeps the texture's variation intact
    # instead of flattening it under a wash of colour.
    tint = PETAL_TINT.get(pink_level, PETAL_TINT["medium"])
    node_tint = nodes.new("ShaderNodeMixRGB")
    node_tint.blend_type = "MULTIPLY"
    node_tint.inputs["Fac"].default_value = 1.0
    node_tint.inputs["Color2"].default_value = (*tint, 1.0)
    node_tint.location = (-500, 400)
    links.new(node_base_color.outputs["Color"], node_tint.inputs["Color1"])

    if pink_level == "heavy":
        # Extreme color boost for pink buds — deep pink to vibrant red.
        node_color_boost = nodes.new("ShaderNodeHueSaturation")
        node_color_boost.location = (-400, 400)
        node_color_boost.inputs["Hue"].default_value = 0.5 + random.uniform(-0.08, -0.03)
        node_color_boost.inputs["Saturation"].default_value = random.uniform(2.2, 3.5)
        node_color_boost.inputs["Value"].default_value = random.uniform(1.2, 1.5)
        links.new(node_tint.outputs["Color"], node_color_boost.inputs["Color"])

        node_hue_sat = nodes.new("ShaderNodeHueSaturation")
        node_hue_sat.location = (-200, 400)
        node_hue_sat.inputs["Hue"].default_value = 0.5 + random.uniform(-0.015, 0.015)
        node_hue_sat.inputs["Saturation"].default_value = random.uniform(0.95, 1.05)
        node_hue_sat.inputs["Value"].default_value = 1.0
        links.new(node_color_boost.outputs["Color"], node_hue_sat.inputs["Color"])
    else:
        node_hue_sat = nodes.new("ShaderNodeHueSaturation")
        node_hue_sat.location = (-200, 400)
        node_hue_sat.inputs["Hue"].default_value = 0.5 + random.uniform(-0.02, 0.02)
        node_hue_sat.inputs["Saturation"].default_value = random.uniform(0.95, 1.05)
        node_hue_sat.inputs["Value"].default_value = 1.0
        links.new(node_tint.outputs["Color"], node_hue_sat.inputs["Color"])

    flower_tint = _flower_tint(nodes, links, (0, 650))
    links.new(
        _multiply(nodes, links, node_hue_sat.outputs["Color"], flower_tint, (100, 400)),
        node_bsdf.inputs["Base Color"],
    )

    node_normal_map = nodes.new("ShaderNodeNormalMap")
    node_normal_map.location = (0, -200)

    node_normal_tex = nodes.new("ShaderNodeTexImage")
    node_normal_tex.image = bpy.data.images.load(str(textures["normal"]))
    node_normal_tex.image.colorspace_settings.name = "Non-Color"
    node_normal_tex.location = (-400, -200)
    links.new(node_mapping.outputs["Vector"], node_normal_tex.inputs["Vector"])
    links.new(node_normal_tex.outputs["Color"], node_normal_map.inputs["Color"])
    links.new(node_normal_map.outputs["Normal"], node_bsdf.inputs["Normal"])

    node_roughness = nodes.new("ShaderNodeTexImage")
    node_roughness.image = bpy.data.images.load(str(textures["roughness"]))
    node_roughness.image.colorspace_settings.name = "Non-Color"
    node_roughness.location = (-400, 0)
    links.new(node_mapping.outputs["Vector"], node_roughness.inputs["Vector"])
    links.new(node_roughness.outputs["Color"], node_bsdf.inputs["Roughness"])

    node_opacity = nodes.new("ShaderNodeTexImage")
    node_opacity.image = bpy.data.images.load(str(textures["opacity"]))
    node_opacity.image.colorspace_settings.name = "Non-Color"
    node_opacity.location = (-400, 200)
    links.new(node_mapping.outputs["Vector"], node_opacity.inputs["Vector"])
    # The opacity map is a flat-card cutout: it is 85% below 0.5 and averages
    # 0.147, so it carries the petal's outline, not its surface opacity. Both
    # arms model the petal as real geometry that already has that outline, so
    # driving Alpha with it punches the blade full of holes -- the rendered
    # silhouette dropped from 99334 px to 38790 px and broke into 12 pieces,
    # which is where the shredded "webbed" instance masks came from. The map
    # still gates translucency below, which is a genuine use for it.

    node_translucency = nodes.new("ShaderNodeTexImage")
    node_translucency.image = bpy.data.images.load(str(textures["translucency"]))
    node_translucency.image.colorspace_settings.name = "sRGB"
    node_translucency.location = (-800, -400)
    links.new(node_mapping.outputs["Vector"], node_translucency.inputs["Vector"])

    node_multiply = nodes.new("ShaderNodeMix")
    node_multiply.data_type = "RGBA"
    node_multiply.blend_type = "MULTIPLY"
    node_multiply.inputs["Factor"].default_value = 1.0
    node_multiply.location = (-400, -400)
    links.new(node_translucency.outputs["Color"], node_multiply.inputs["A"])
    links.new(node_opacity.outputs["Color"], node_multiply.inputs["B"])

    node_translucent = nodes.new("ShaderNodeBsdfTranslucent")
    node_translucent.location = (200, -400)
    # Light through a petal takes on the petal's colour, so the per-flower
    # tint goes on the transmitted light too, not only the reflected.
    links.new(
        _multiply(nodes, links, node_multiply.outputs["Result"], flower_tint, (0, -500)),
        node_translucent.inputs["Color"],
    )

    node_add_shader = nodes.new("ShaderNodeAddShader")
    node_add_shader.location = (600, 0)
    links.new(node_bsdf.outputs["BSDF"], node_add_shader.inputs[0])
    links.new(node_translucent.outputs["BSDF"], node_add_shader.inputs[1])
    links.new(node_add_shader.outputs["Shader"], node_output.inputs["Surface"])

    print(f"  ✓ Created petal material: {mat_name}")
    return mat


def assign_materials_to_tree(
    tree_obj,
    flower_objects=None,
    apply_leaf_uvs=True,
    petal_pink_level=None,
):
    """Assign bark and leaf materials to a tree, and UV-map petals and leaves.

    Args:
        tree_obj: The tree mesh object
        flower_objects: List of flower objects (optional)
        apply_leaf_uvs: Whether to apply UV mapping to leaves (default: True)
        petal_pink_level: Deprecated — petal materials are set per-stage in
                         flower_generator.py and this parameter is ignored.
    """
    print("\n[Assigning Materials]")

    bark_mat = create_bark_material()
    leaf_mat = create_leaf_material()

    if len(tree_obj.data.materials) >= 2:
        tree_obj.data.materials[0] = bark_mat
        tree_obj.data.materials[1] = leaf_mat
    elif len(tree_obj.data.materials) == 1:
        tree_obj.data.materials[0] = bark_mat
        tree_obj.data.materials.append(leaf_mat)
    else:
        tree_obj.data.materials.append(bark_mat)
        tree_obj.data.materials.append(leaf_mat)

    print(f"  ✓ Assigned bark material to slot 0: {tree_obj.name}")
    print(f"  ✓ Assigned leaf material to slot 1: {tree_obj.name}")

    if apply_leaf_uvs:
        from .uv_mapping import apply_leaf_uv_mapping

        leaves_obj = None
        for obj in bpy.data.objects:
            if obj.parent == tree_obj and "leaves" in obj.name.lower():
                leaves_obj = obj
                break

        if leaves_obj:
            if leaves_obj.data.materials:
                leaves_obj.data.materials[0] = leaf_mat
            else:
                leaves_obj.data.materials.append(leaf_mat)
            print(f"  ✓ Assigned leaf material to separate leaves object: {leaves_obj.name}")
            apply_leaf_uv_mapping(leaves_obj, material_slot_index=0)
        else:
            apply_leaf_uv_mapping(tree_obj, material_slot_index=1)

    if flower_objects:
        from .petal_uv_mapping import apply_petal_uv_planar

        petal_count = 0
        for flower_obj in flower_objects:
            if hasattr(flower_obj, "children"):
                for child in flower_obj.children:
                    if child.type == "MESH" and "petal" in child.name.lower():
                        if child.data.users > 1:
                            child.data = child.data.copy()
                        apply_petal_uv_planar(child)
                        petal_count += 1

        print(f"  ✓ Preserved stage-based petal materials for {len(flower_objects)} flower instances")
        print(f"  ✓ Applied UV mapping to {petal_count} petals")

    print("  ✓ Material assignment complete!")
