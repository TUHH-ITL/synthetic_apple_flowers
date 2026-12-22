"""Author the shape keys the delivery is missing onto the sepal and the pedicel.

The artist delivered keys for the petal, filament and anther only. Without any
on the sepal or the stem, every sepal in the orchard is the same rigid blade
that can only swing about its attachment, and every pedicel is a straight rod --
which is what makes a cluster read as manufactured however well the blossoms
themselves are assembled.

Two keys are generated here, both as smooth parabolic bends about the part's own
growth axis, which is what the artist's own `filament_bend` and `curl_reflex` do:

* **sepal_reflex** curls the sepal's tip away from the flower centre. The base
  and middle stay against the petal, matching how a real sepal clasps a bud and
  only peels back at the tip as the flower opens.
* **pedicel_bend** bows the stem. Because the assembled flower keeps its
  receptacle on the object origin, the caller has to compensate for the tip
  displacement this introduces -- `tip_offset` on the returned record gives it.

Run once; the keyed library is what the flower library should then load:

    blender -b --python scripts/add_part_shape_keys.py -- \
        --in artist_model/blossom_apple_elstar_2026_09_18.blend \
        --out artist_model/blossom_apple_elstar_2026_09_18_keyed.blend
"""

import argparse
import sys

import bpy
from mathutils import Vector

# Tip travel at slider 1.0, as a fraction of the part's own length. Both are
# deliberately generous: a key that cannot reach far enough is useless, while
# one that reaches too far can always be driven at a fraction of its range.
SEPAL_REFLEX_FRACTION = 0.55
PEDICEL_BEND_FRACTION = 0.30


def growth_extent(mesh):
    """Return (min_y, max_y) along the part's local growth axis."""
    ys = [v.co.y for v in mesh.vertices]
    return min(ys), max(ys)


def add_bend_key(obj, key_name, axis, fraction, exponent=2.0):
    """Add a parabolic bend along the growth axis, displacing toward `axis`.

    The profile is `t ** exponent` where `t` runs 0 at the base to 1 at the
    tip, so the attachment end does not move at all and the travel is
    concentrated toward the tip -- a blade peeling back, not a blade sliding.
    """
    mesh = obj.data
    if mesh.shape_keys and key_name in mesh.shape_keys.key_blocks:
        return mesh.shape_keys.key_blocks[key_name]

    if not mesh.shape_keys:
        obj.shape_key_add(name="Basis", from_mix=False)

    block = obj.shape_key_add(name=key_name, from_mix=False)
    low, high = growth_extent(mesh)
    span = max(high - low, 1e-6)
    travel = fraction * span

    for i, vertex in enumerate(mesh.vertices):
        t = (vertex.co.y - low) / span
        block.data[i].co = vertex.co + Vector(axis) * (travel * (t**exponent))

    block.slider_min = -1.0
    block.slider_max = 1.0
    block.value = 0.0
    return block


def tip_offset(obj, key_name):
    """How far the part's tip moves at slider 1.0, in local space.

    The assembled flower pins its receptacle to the object origin, so a bent
    stem has to be shifted back by this much for its tip to stay put.
    """
    mesh = obj.data
    block = mesh.shape_keys.key_blocks[key_name]
    low, high = growth_extent(mesh)
    tip = max(range(len(mesh.vertices)), key=lambda i: mesh.vertices[i].co.y)
    return block.data[tip].co - mesh.vertices[tip].co


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--in", dest="source", required=True)
    parser.add_argument("--out", dest="target", required=True)
    args = parser.parse_args(argv)

    bpy.ops.wm.open_mainfile(filepath=args.source)

    sepal = bpy.data.objects["sepal_base_01"]
    pedicel = bpy.data.objects["pedicel_base_01"]

    # Local +Z is the face that ends up pointing in toward the flower axis, so
    # curling toward -Z peels the sepal tip outward, away from the centre.
    add_bend_key(sepal, "sepal_reflex", (0.0, 0.0, -1.0), SEPAL_REFLEX_FRACTION)
    # The stem is round, so the bend direction is arbitrary in local space; the
    # assembly rolls each pedicel to scatter it.
    add_bend_key(pedicel, "pedicel_bend", (0.0, 0.0, 1.0), PEDICEL_BEND_FRACTION)

    for obj, key in ((sepal, "sepal_reflex"), (pedicel, "pedicel_bend")):
        low, high = growth_extent(obj.data)
        offset = tip_offset(obj, key)
        print(
            f"  {obj.name}: {key} added, length {high - low:.2f} mm, "
            f"tip travel at 1.0 = ({offset.x:.2f}, {offset.y:.2f}, {offset.z:.2f}) mm",
        )

    bpy.ops.wm.save_as_mainfile(filepath=bpy.path.abspath(args.target))
    print(f"keyed library -> {args.target}")


if __name__ == "__main__":
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    main(argv)
