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

    node_base_color = nodes.new("ShaderNodeTexImage")
    node_base_color.image = bpy.data.images.load(str(textures["base_color"]))
    node_base_color.location = (-600, 400)

    if pink_level == "heavy":
        # Extreme color boost for pink buds — deep pink to vibrant red.
        node_color_boost = nodes.new("ShaderNodeHueSaturation")
        node_color_boost.location = (-400, 400)
        node_color_boost.inputs["Hue"].default_value = 0.5 + random.uniform(-0.08, -0.03)
        node_color_boost.inputs["Saturation"].default_value = random.uniform(2.2, 3.5)
        node_color_boost.inputs["Value"].default_value = random.uniform(1.2, 1.5)
        links.new(node_base_color.outputs["Color"], node_color_boost.inputs["Color"])

        node_hue_sat = nodes.new("ShaderNodeHueSaturation")
        node_hue_sat.location = (-200, 400)
        node_hue_sat.inputs["Hue"].default_value = 0.5 + random.uniform(-0.015, 0.015)
        node_hue_sat.inputs["Saturation"].default_value = random.uniform(0.95, 1.05)
        node_hue_sat.inputs["Value"].default_value = 1.0
        links.new(node_color_boost.outputs["Color"], node_hue_sat.inputs["Color"])
        links.new(node_hue_sat.outputs["Color"], node_bsdf.inputs["Base Color"])
    else:
        node_hue_sat = nodes.new("ShaderNodeHueSaturation")
        node_hue_sat.location = (-200, 400)
        node_hue_sat.inputs["Hue"].default_value = 0.5 + random.uniform(-0.02, 0.02)
        node_hue_sat.inputs["Saturation"].default_value = random.uniform(0.95, 1.05)
        node_hue_sat.inputs["Value"].default_value = 1.0
        links.new(node_base_color.outputs["Color"], node_hue_sat.inputs["Color"])
        links.new(node_hue_sat.outputs["Color"], node_bsdf.inputs["Base Color"])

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
