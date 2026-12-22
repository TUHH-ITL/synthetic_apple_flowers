"""Render one isolated blossom with its instance mask, for judging mask quality.

A blossom in the orchard is always partly behind a leaf or a twig, so it is hard
to tell from a canopy render whether a mask is wrong because the reshaping is
too aggressive or because the flower really is occluded. Rendering one flower
against an empty background separates those: whatever the mask does here is the
mask logic alone.

The mask is taken from the render's alpha channel, which is exact, then passed
through the same reshaping the dataset pipeline applies.

    blender -b --python scripts/analysis/render_single_flower.py -- \
        --stage full_bloom --view front --out results/previews/single_open.png
"""

import argparse
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))


def pick_variant(library, stage):
    for variant in library:
        if variant["params"]["stage"] == stage:
            return variant
    return library[0]


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", default="full_bloom",
                        choices=["pink_bud", "early_bloom", "full_bloom"])
    parser.add_argument("--view", default="front", choices=["front", "side"])
    parser.add_argument("--out", required=True)
    parser.add_argument("--res", type=int, default=900)
    parser.add_argument(
        "--flower-px", type=float, default=None,
        help="Render at whatever resolution puts the blossom's longer bbox "
             "side at this many pixels, so it is the size a flower really is "
             "in a ZED frame (median 37 px, p75 60, p90 87). Overrides --res.",
    )
    parser.add_argument("--seed", type=int, default=3)
    parser.add_argument("--samples", type=int, default=96)
    parser.add_argument(
        "--no-petal-alpha", action="store_true",
        help="Disconnect the petal material's opacity map from Alpha.",
    )
    parser.add_argument(
        "--zero-key", default=None,
        help="Set this petal shape key to 0, to isolate which key is deforming "
             "the blade past recognition.",
    )
    parser.add_argument(
        "--key-scale", type=float, default=1.0,
        help="Multiply every petal shape-key value by this. 1.0 is what the "
             "pipeline ships; lower values test whether the full-range key "
             "draws are deforming the blade past recognition.",
    )
    args = parser.parse_args(argv)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    from src.artist_flower_library import ArtistFlowerLibrary

    library = ArtistFlowerLibrary(seed=args.seed).generate(num_variants=12, verbose=False)
    variant = pick_variant(library, args.stage)
    root = variant["root"]
    # The library hides its variants with hide_set(), which only affects the
    # viewport -- every variant still renders. Without this the frame contains
    # the whole library stacked at the origin, which looks like one impossibly
    # dense flower and makes the mask meaningless.
    keep = {child.name for child in root.children}
    for obj in bpy.data.objects:
        if obj.type != "MESH":
            continue
        obj.hide_render = obj.name not in keep
        # The seven appended base parts are not linked to the view layer, so
        # hide_set() raises on them; hide_render is what matters for a render.
        try:
            obj.hide_set(obj.name not in keep)
        except RuntimeError:
            pass

    if args.zero_key:
        for child in root.children:
            if "_Petal" not in child.name or not child.data.shape_keys:
                continue
            for block in child.data.shape_keys.key_blocks:
                if block.name.strip() == args.zero_key.strip():
                    block.value = 0.0
    if args.key_scale != 1.0:
        for child in root.children:
            if "_Petal" not in child.name or not child.data.shape_keys:
                continue
            for block in child.data.shape_keys.key_blocks:
                if block.name != "Basis":
                    block.value *= args.key_scale

    if args.no_petal_alpha:
        for material in bpy.data.materials:
            if not material.name.startswith("FlowerPetal") or not material.use_nodes:
                continue
            for node in material.node_tree.nodes:
                if node.type != "BSDF_PRINCIPLED":
                    continue
                for link in list(material.node_tree.links):
                    if link.to_socket is node.inputs["Alpha"]:
                        material.node_tree.links.remove(link)
                node.inputs["Alpha"].default_value = 1.0

    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = args.samples
    scene.cycles.use_denoising = True
    try:
        scene.cycles.device = "GPU"
        prefs = bpy.context.preferences.addons["cycles"].preferences
        prefs.get_devices()
        for kind in ("OPTIX", "CUDA"):
            try:
                prefs.compute_device_type = kind
                for device in prefs.devices:
                    device.use = True
                break
            except Exception:
                pass
    except Exception:
        scene.cycles.device = "CPU"

    scene.render.resolution_x = scene.render.resolution_y = args.res
    # Transparent film: the alpha channel is then exactly the flower silhouette,
    # which is the instance mask with no occluders to confuse it.
    scene.render.film_transparent = True
    scene.render.image_settings.color_mode = "RGBA"
    scene.view_settings.view_transform = "Standard"

    world = bpy.data.worlds.new("w")
    scene.world = world
    world.use_nodes = True
    nodes = world.node_tree.nodes
    nodes.clear()
    background = nodes.new("ShaderNodeBackground")
    background.inputs["Color"].default_value = (0.55, 0.57, 0.6, 1.0)
    background.inputs["Strength"].default_value = 2.2
    output = nodes.new("ShaderNodeOutputWorld")
    world.node_tree.links.new(background.outputs["Background"], output.inputs["Surface"])

    depsgraph = bpy.context.evaluated_depsgraph_get()
    points = []
    for child in root.children:
        if child.type != "MESH" or "_Pedicel" in child.name:
            continue
        evaluated = child.evaluated_get(depsgraph)
        mesh = evaluated.to_mesh()
        points += [child.matrix_world @ v.co for v in mesh.vertices]
        evaluated.to_mesh_clear()
    array = np.array([[p.x, p.y, p.z] for p in points])
    centre = Vector(array.mean(axis=0).tolist())
    span = float(np.linalg.norm(array.max(axis=0) - array.min(axis=0)))

    camera = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    scene.collection.objects.link(camera)
    scene.camera = camera
    camera.data.type = "ORTHO"
    camera.data.ortho_scale = span * 1.25
    # The receptacle sits at the object origin and the blossom opens away from
    # it, so the petal faces point away from the origin along the flower's own
    # axis. Looking back along that axis gives the face-on view of all five.
    axis = (centre - root.matrix_world.translation)
    axis = axis.normalized() if axis.length > 1e-6 else Vector((0.0, 0.0, 1.0))
    if args.view == "front":
        camera.location = centre + axis * (span * 3.0)
    else:
        side = axis.cross(Vector((0.0, 0.0, 1.0)))
        if side.length < 1e-6:
            side = axis.cross(Vector((1.0, 0.0, 0.0)))
        camera.location = centre + side.normalized() * (span * 3.0)
    camera.rotation_euler = (centre - camera.location).to_track_quat("-Z", "Y").to_euler()

    # Match the blossom's on-screen size to a real one. The camera is
    # orthographic, so ortho_scale world units span the frame and the scale
    # factor is exact: res = target_px * ortho_scale / bbox_world. Measuring
    # the bbox in camera space rather than world space is what makes this hold
    # for any view direction. The pedicel is left out because the label is.
    if args.flower_px:
        view = camera.matrix_world.inverted()
        flat = [view @ p for p in points]
        bbox_world = max(
            max(q[axis] for q in flat) - min(q[axis] for q in flat)
            for axis in (0, 1)
        )
        res = int(round(args.flower_px * camera.data.ortho_scale / bbox_world))
        res = max(res, 8)
        scene.render.resolution_x = scene.render.resolution_y = res
        print(f"FLOWER_PX {args.flower_px} -> resolution {res}")

    scene.render.filepath = args.out
    bpy.ops.render.render(write_still=True)

    # The beauty pass shows the pedicel because the flower really has one, but
    # the real ZED labels stop at the flower and the dataset pipeline drops
    # "_Pedicel" from the joined mask object. Taking the mask straight off the
    # beauty alpha therefore previews a label the pipeline would never emit --
    # one running the length of the stem. Re-render with the pedicel hidden and
    # keep that alpha as the mask, so what is judged here is the real label.
    mask_path = str(Path(args.out).with_suffix(".mask.png"))
    for obj in bpy.data.objects:
        if obj.type == "MESH" and "_Pedicel" in obj.name:
            obj.hide_render = True
    scene.render.filepath = mask_path
    bpy.ops.render.render(write_still=True)
    print(f"RENDERED {args.stage} {args.view} -> {args.out} (mask: {mask_path})")


if __name__ == "__main__":
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    main(argv)
