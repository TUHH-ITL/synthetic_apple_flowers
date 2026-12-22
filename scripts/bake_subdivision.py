"""Bake the subsurf modifier into the delivered parts, shape keys included.

The delivered meshes are coarse cages -- a petal is 140 vertices -- and the
subsurf modifier is what turns one into the broad smooth blade the flower is
supposed to have. Stripping the modifier (which was necessary: subdividing 500
variants at render time took one build to 88 GB resident and crashed another
inside OpenSubdiv) left the cage itself, whose silhouette is narrower and more
angular. Assembled that way the five petals no longer meet, and the blossom
renders as a ring of detached fragments instead of a flower.

Baking gets both: the subdivided silhouette, and no modifier at render time.
Blender cannot apply a modifier to a mesh that has shape keys, so each key is
evaluated separately -- set that key to 1 and the rest to 0, read the evaluated
mesh, and keep its vertices -- and the keys are then rebuilt on the subdivided
topology. Vertex order is stable across those evaluations because only the key
values change, never the topology.

    blender -b --python scripts/bake_subdivision.py -- \
        --in artist_model/blossom_apple_elstar_2026_09_18_keyed.blend \
        --out artist_model/blossom_apple_elstar_2026_09_18_baked.blend
"""

import argparse
import sys

import bpy


def evaluated_vertices(obj):
    """Vertex positions of obj with its modifiers applied, in local space."""
    depsgraph = bpy.context.evaluated_depsgraph_get()
    evaluated = obj.evaluated_get(depsgraph)
    mesh = evaluated.to_mesh()
    try:
        return [v.co.copy() for v in mesh.vertices]
    finally:
        evaluated.to_mesh_clear()


def evaluated_topology(obj):
    depsgraph = bpy.context.evaluated_depsgraph_get()
    evaluated = obj.evaluated_get(depsgraph)
    mesh = evaluated.to_mesh()
    try:
        verts = [v.co.copy() for v in mesh.vertices]
        faces = [tuple(p.vertices) for p in mesh.polygons]
        uvs = None
        if mesh.uv_layers.active:
            uvs = [d.uv.copy() for d in mesh.uv_layers.active.data]
            uv_name = mesh.uv_layers.active.name
        return verts, faces, uvs, (uv_name if uvs else None)
    finally:
        evaluated.to_mesh_clear()


def bake(obj):
    """Replace obj's mesh with its subdivided form, keys rebuilt to match."""
    mesh = obj.data
    subsurf = [m for m in obj.modifiers if m.type == "SUBSURF"]
    if not subsurf:
        return None

    # Evaluate at render level, which is the quality the dataset was meant to
    # have; the viewport level is only a preview setting.
    for modifier in subsurf:
        modifier.levels = modifier.render_levels

    keys = mesh.shape_keys
    names = [k.name for k in keys.key_blocks] if keys else []
    saved = {k.name: k.value for k in keys.key_blocks} if keys else {}
    limits = (
        {k.name: (k.slider_min, k.slider_max) for k in keys.key_blocks} if keys else {}
    )

    if keys:
        for block in keys.key_blocks:
            block.value = 0.0
    bpy.context.view_layer.update()
    base_verts, faces, uvs, uv_name = evaluated_topology(obj)

    baked = {}
    for name in names:
        if name == "Basis":
            continue
        for block in keys.key_blocks:
            block.value = 1.0 if block.name == name else 0.0
        bpy.context.view_layer.update()
        verts = evaluated_vertices(obj)
        if len(verts) != len(base_verts):
            raise SystemExit(
                f"{obj.name}: key {name!r} changed the evaluated vertex count "
                f"({len(verts)} vs {len(base_verts)}); cannot bake safely",
            )
        baked[name] = verts

    new_mesh = bpy.data.meshes.new(mesh.name + "_baked")
    new_mesh.from_pydata([tuple(v) for v in base_verts], [], faces)
    new_mesh.update()
    if uvs and uv_name:
        layer = new_mesh.uv_layers.new(name=uv_name)
        for i, uv in enumerate(uvs):
            if i < len(layer.data):
                layer.data[i].uv = uv
    for material in mesh.materials:
        new_mesh.materials.append(material)
    for polygon in new_mesh.polygons:
        polygon.use_smooth = True

    obj.data = new_mesh
    for modifier in list(obj.modifiers):
        if modifier.type == "SUBSURF":
            obj.modifiers.remove(modifier)

    if names:
        obj.shape_key_add(name="Basis", from_mix=False)
        for name, verts in baked.items():
            block = obj.shape_key_add(name=name, from_mix=False)
            for i, co in enumerate(verts):
                block.data[i].co = co
            low, high = limits.get(name, (0.0, 1.0))
            block.slider_min, block.slider_max = low, high
            block.value = saved.get(name, 0.0)

    return len(base_verts), len(baked)


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--in", dest="source", required=True)
    parser.add_argument("--out", dest="target", required=True)
    args = parser.parse_args(argv)

    bpy.ops.wm.open_mainfile(filepath=args.source)
    scene = bpy.context.scene
    for obj in bpy.data.objects:
        if obj.type == "MESH" and obj.name not in scene.collection.objects:
            try:
                scene.collection.objects.link(obj)
            except RuntimeError:
                pass

    for obj in list(bpy.data.objects):
        if obj.type != "MESH" or not obj.name.endswith("_base_01"):
            continue
        before = len(obj.data.vertices)
        result = bake(obj)
        if result:
            after, keys = result
            print(f"  {obj.name:<22} {before:>5} -> {after:>6} verts, {keys} keys baked")

    bpy.ops.wm.save_as_mainfile(filepath=bpy.path.abspath(args.target))
    print(f"baked library -> {args.target}")


if __name__ == "__main__":
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    main(argv)
