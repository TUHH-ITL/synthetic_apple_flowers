"""Assemble apple blossoms from the artist-delivered part library.

The delivered parts (artist_model/blossom_apple_elstar_*.blend) are rest-pose
geometry plus the shape keys authored on the petal, filament and anther. This
script positions and orients the seven base parts into a complete flower and
drives those keys to make every blossom -- and every organ within a blossom --
a little different. The delivered meshes are used at their authored size: the
artist has confirmed the meshes are correct where they disagreed with the
*_measure reference boxes, so nothing is rescaled here.

Part convention from the brief: origin at the attachment point, local +Y is the
growth direction, local +Z is dorsal, 1 Blender unit = 1 mm. The assembled
flower grows along world +Z with the pedicel base at the world origin.

Run headless:
    blender -b --python scripts/assemble_blossom.py -- \
        --library artist_model/blossom_apple_elstar_2026_09_18.blend \
        --out results/blossom_assembly.blend --variants 5
"""

import argparse
import math
import random
import sys

import bpy
from mathutils import Matrix, Vector

BASE_PARTS = (
    "petal_base_01",
    "sepal_base_01",
    "filament_base_01",
    "anther_base_01",
    "receptacle_base_01",
    "pedicel_base_01",
    "pistil_base_01",
)

# Local-space landmarks measured off the evaluated (post-subsurf) meshes of the
# 2026-09-18 delivery.
PEDICEL_TIP_Y = 22.446
RECEPTACLE_RIM_Y = 6.447
RECEPTACLE_RIM_R = 1.624
FILAMENT_TIP_Y = 12.392
ANTHER_TIP_Y = 1.540

# The one part that is scaled, and only along its own length. The delivered
# filament is 12.392 mm, which stands the anthers well clear above the petal
# cup. 0.49 brings the anther cluster to just above the petal plane. Thickness
# (local X/Z) stays at 1.0 -- a shorter filament is not a thinner one. The
# anther rides on the tip at its delivered size, never scaled.
FILAMENT_SCALE = 0.49

# Widest a stamen leans off the flower axis. Each stamen draws its own tilt
# between 2 deg and this, so the cluster keeps a near-upright core instead of
# every filament sitting at the same angle. The draw is pushed outward by
# raising a uniform sample to STAMEN_TILT_BIAS: below 1.0 favours the wide end,
# and 0.8 moves the mean tilt from 15.4 to 16.9 deg -- enough to loosen the
# bundle, not enough to fan it. 1.0 is an even draw, lower is wider.
STAMEN_TILT_MAX = 28.8
STAMEN_TILT_BIAS = 0.8

STAMEN_COUNT = 20

# At or below this stage the flower is a closed bud. The stamens and the pistil
# are then fully enclosed by the petals and contribute nothing but hidden
# geometry, so they are left out of the build entirely.
BUD_STAGE = 0.12

# Petals are not full size in a bud -- they grow as it swells and are only
# fully grown by the time it cracks open. At the pink-bud stage the blade is a
# fifth to a third of its final length, so each flower draws its own figure
# from that range; the blade then scales uniformly about its attachment point
# up to 1.0 by PETAL_GROWN.
PETAL_SCALE_BUD_RANGE = (0.20, 0.33)
PETAL_GROWN = 0.45

# Petals stop closing here. Five blades on a 1.6 mm rim already overlap heavily
# by this stage -- measured at 1454 intersecting face pairs per flower -- and
# tilting them any further upright does not wrap them tighter, it drives them
# through each other (2969 pairs at stage 0.17, 2643 at stage 0.00). So below
# this stage the bud only gets smaller, never more closed.
PETAL_TILT_FLOOR_STAGE = 0.33

# Petal angle off the flower axis at stage 1.0, in degrees: 0 is upright, 90
# lies flat. This was 72, on the reading that a full-bloom apple petal stops
# short of horizontal. Against the real Basler frames it is too closed -- they
# are shot at full bloom and their blossoms face the camera as flat open
# saucers, while the artist arm at 72 read as a cup or a tulip in every crop.
# The procedural arm opens to flat (tilt_base +-0.05 rad), so leaving this at
# 72 also made the mesh comparison partly a comparison of opening angle.
PETAL_TILT_OPEN = 86.0


def petal_tilt(stage):
    """Petal tilt in radians for a stage, from -4 deg (bud) to PETAL_TILT_OPEN."""
    stage = max(stage, PETAL_TILT_FLOOR_STAGE)
    return math.radians(-4.0 + (PETAL_TILT_OPEN + 4.0) * stage)


# Where the sepals end up once the flower is fully open: reflexed back and
# down, well below horizontal.
SEPAL_TILT_OPEN = 118.0

# Shape key names exactly as delivered. fold_center carries a trailing space in
# the .blend; keep it, do not "tidy" it, or the lookup misses.
PETAL_CUP = "curl_cup"
PETAL_FOLD = "fold_center "
PETAL_TWIST = "twist"
PETAL_TWIST_NEG = "twist_negative"
PETAL_REFLEX = "curl_reflex"
PETAL_RUFFLE = "edge_ruffle"
PETAL_NARROW = "width_narrow"
FILAMENT_BEND = "filament_bend"
ANTHER_OPEN = "anther_open"


def load_parts(library_path):
    """Append only the seven base parts, by exact name.

    The library also holds an `assembly test` collection of linked duplicates
    named petal_base_01.001 etc. and a `measurements` collection of reference
    cubes. Filtering by exact name keeps both out, so nothing lands in the
    scene under a .001 suffix that would break name-based lookup later.
    """
    with bpy.data.libraries.load(str(library_path), link=False) as (src, dst):
        missing = [n for n in BASE_PARTS if n not in src.objects]
        if missing:
            raise SystemExit(f"library is missing parts: {', '.join(missing)}")
        dst.objects = list(BASE_PARTS)

    parts = {}
    for obj in dst.objects:
        # Appended objects are not linked to any collection yet; keep them out
        # of the scene so only the assembled copies are visible.
        obj.location = (0.0, 0.0, 0.0)
        parts[obj.name] = obj
    return parts


def set_keys(obj, values):
    """Give `obj` its own copy of the mesh, then set its shape key values.

    Shape key values live on the mesh datablock, not the object, so linked
    duplicates that share a mesh also share one set of slider values. Copying
    the mesh is what buys per-organ variation; it is only done for the parts
    that actually carry keys, so the un-keyed parts stay shared instances.
    """
    obj.data = obj.data.copy()
    blocks = obj.data.shape_keys.key_blocks
    for name, value in values.items():
        block = blocks.get(name)
        if block is None:
            raise SystemExit(f"{obj.data.name} has no shape key {name!r}")
        # Several keys are delivered with a 0..1 slider even though the artist
        # authored them to work negative, so widen the range before assigning.
        block.slider_min = min(block.slider_min, value, -1.0)
        block.slider_max = max(block.slider_max, value, 1.0)
        block.value = value


def place(
    source, name, collection, location, azimuth, tilt, roll=0.0, scale=None, keys=None
):
    """Link-duplicate a part and aim its local +Y growth axis.

    `tilt` is the angle away from the flower axis (0 = straight up along world
    +Z), `azimuth` rotates that tilt around the axis, `roll` spins the part
    about its own growth axis. Rotating X by (90 deg - tilt) sends local +Y to
    (0, sin tilt, cos tilt); the azimuth rotation then swings it into place.
    """
    basis = (
        Matrix.Rotation(azimuth, 4, "Z")
        @ Matrix.Rotation(math.pi / 2.0 - tilt, 4, "X")
        @ Matrix.Rotation(roll, 4, "Y")
    )
    return _link(source, name, collection, location, basis, scale, keys)


def place_aimed(source, name, collection, location, direction, roll=0.0, keys=None):
    """Like `place`, but aims local +Y at an arbitrary world direction.

    Used for the anthers, which have to sit on wherever the bent filament tip
    actually ended up rather than on a nominal azimuth/tilt.
    """
    basis = Vector(direction).normalized().to_track_quat("Y", "Z").to_matrix().to_4x4()
    basis = basis @ Matrix.Rotation(roll, 4, "Y")
    return _link(source, name, collection, location, basis, None, keys)


def _link(source, name, collection, location, basis, scale, keys):
    obj = source.copy()  # shares mesh data -- no geometry is duplicated
    obj.name = name
    collection.objects.link(obj)
    obj.rotation_euler = basis.to_euler()
    obj.location = Vector(location)
    if scale is not None:
        obj.scale = Vector(scale)
    if keys:
        set_keys(obj, keys)
    return obj


def growth_direction(azimuth, tilt):
    """World-space unit vector a part with this azimuth/tilt grows along."""
    return Vector(
        (
            -math.sin(tilt) * math.sin(azimuth),
            math.sin(tilt) * math.cos(azimuth),
            math.cos(tilt),
        )
    )


def tip_frame(obj, depsgraph):
    """World-space tip point and growth tangent of a placed, deformed part.

    Reads the evaluated mesh, so subsurf, shape keys and object scale are all
    already baked in. Rings are picked by local +Y (the part's own length axis)
    and then pushed through the object matrix, which is what makes this work
    for a filament that is both scaled and bent.
    """
    evaluated = obj.evaluated_get(depsgraph)
    mesh = evaluated.to_mesh()
    try:
        coords = [v.co.copy() for v in mesh.vertices]
        top = max(c.y for c in coords)
        tip_ring = [c for c in coords if c.y > top - 0.05]
        # A band roughly a tenth of the length below the tip: far enough down
        # to give a stable tangent, close enough to read the local bend.
        low, high = top - 1.5, top - 0.8
        back_ring = [c for c in coords if low <= c.y <= high]
        if not back_ring:
            back_ring = [c for c in coords if c.y <= top - 0.05]
        tip = sum(tip_ring, Vector()) / len(tip_ring)
        back = sum(back_ring, Vector()) / len(back_ring)
    finally:
        evaluated.to_mesh_clear()

    matrix = obj.matrix_world
    tip_world = matrix @ tip
    tangent = (tip_world - (matrix @ back)).normalized()
    return tip_world, tangent


def petal_keys(rng, stage, spread=1.0):
    """Draw one petal's shape key values.

    A bud petal is tightly cupped and barely ruffled; an open one has relaxed
    most of the cup, picked up edge ruffle, and started to reflex at the tip.
    `twist` and `twist_negative` are the artist's two halves of one two-sided
    key, so exactly one of them is used per petal and which one is a coin flip
    -- that is what keeps the five petals of a flower from all leaning the same
    way around their own axis.

    `spread` scales how far each random draw may stray from the delivered
    rest shape. 1.0 is the whole range the artist authored, which is what every
    flower used to get; smaller values keep a flower near the rest pose and
    only shift it a little. The stage-driven trends -- cup relaxing and reflex
    growing as the flower opens -- are left alone; only the random part narrows.
    """
    # Every key is driven across the whole range the artist authored for it:
    # 0..1 for the one-sided keys, -1..1 for edge_ruffle and width_narrow, which
    # she confirmed work negative. Earlier caps here were caution from
    # assembling without a reference, not anything the meshes required. The
    # `loose` factor below still closes them down toward the bud end, which is
    # the one place the restraint is earned -- petals packed inside a closed bud
    # really are pressed smooth.
    #
    # Twist and ruffle are relaxed out of a bud. Packed inside a closed bud the
    # blades are pressed smooth against each other; letting them wander at
    # stage 0 just makes the tips cross and leaves gaps in a shape that should
    # read as sealed. `loose` fades that freedom in as the flower opens.
    loose = 0.15 + 0.85 * stage
    twist = rng.uniform(0.0, 1.0) * loose * spread
    keys = {
        # Cup is held at the floor stage for the same reason as the tilt: past
        # that point it curls tips through neighbouring blades, not around them.
        PETAL_CUP: min(
            1.0,
            max(
                0.0,
                1.15
                - 0.95 * max(stage, PETAL_TILT_FLOOR_STAGE)
                + rng.uniform(-0.12, 0.12) * loose * spread,
            ),
        ),
        # fold_center pinches the blade in along its midrib, which narrows it.
        # With the tilt and cup pinned at the floor stage, that narrowing is
        # what leaves the crown of a bud open, so the fold is relaxed toward
        # the bud end instead of tightened: wider blades close the gap and,
        # being flatter, intersect their neighbours less rather than more.
        PETAL_FOLD: rng.uniform(0.0, 1.0) * spread * (0.25 + 0.75 * stage),
        PETAL_TWIST: twist if rng.random() < 0.5 else 0.0,
        # Reflex is drawn across the whole band a stage allows, not jittered
        # around a stage mean and clipped: clipping pinned 21% of open petals
        # at exactly 1.0 and 42% of bud petals at exactly 0.0, so a fifth of
        # the fully open flowers were wearing one identical petal shape.
        # Narrowed about the band's midpoint rather than toward zero, so a mild
        # flower still reflexes as much as an average open one.
        PETAL_REFLEX: stage * (0.56 + (rng.uniform(0.12, 1.0) - 0.56) * spread),
        PETAL_RUFFLE: rng.uniform(-1.0, 1.0) * loose * spread,
        PETAL_NARROW: rng.uniform(-1.0, 1.0) * loose * spread,
    }
    keys[PETAL_TWIST_NEG] = 0.0 if keys[PETAL_TWIST] else twist
    return keys


def assemble(parts, name="blossom_001", stage=1.0, seed=0, origin=(0.0, 0.0, 0.0)):
    """Build one flower.

    `stage` runs 0 (bud: petals upright and cupped, anthers shut) to 1 (fully
    open). With the shape keys in hand it now drives geometry as well as
    arrangement, so it is closer to the brief's `stage` scalar than it was.
    """
    rng = random.Random(seed)
    origin = Vector(origin)

    collection = bpy.data.collections.new(name)
    bpy.context.scene.collection.children.link(collection)

    root = bpy.data.objects.new(name, None)
    root.empty_display_type = "PLAIN_AXES"
    root.empty_display_size = 5.0
    root.location = origin
    collection.objects.link(root)

    place(parts["pedicel_base_01"], f"{name}_pedicel", collection, origin, 0.0, 0.0)

    receptacle_base = origin + Vector((0.0, 0.0, PEDICEL_TIP_Y))
    place(
        parts["receptacle_base_01"],
        f"{name}_receptacle",
        collection,
        receptacle_base,
        0.0,
        0.0,
    )

    rim_z = receptacle_base.z + RECEPTACLE_RIM_Y
    rim_r = RECEPTACLE_RIM_R

    # Petals: five, on the rim, opening from upright (bud) to a near-flat
    # saucer at PETAL_TILT_OPEN.
    #
    # Local +Z is the inner face. The brief called +Z dorsal, but the delivered
    # curl_cup key bends the blade tip toward +Z by 8 mm, and a petal cups
    # toward the flower centre -- so +Z has to be the side facing the middle.
    # The aiming basis below already sends local +Z up and inward, so cupping
    # closes the flower rather than peeling it open.
    petal_angle = petal_tilt(stage)
    # One size for the whole flower plus a little per-petal slack, so a bud
    # reads as a small bud rather than five independently shrunken blades.
    bud_scale = rng.uniform(*PETAL_SCALE_BUD_RANGE)
    flower_petal_scale = min(
        1.0, bud_scale + (1.0 - bud_scale) * stage / PETAL_GROWN
    )
    slack = 0.2 + 0.8 * stage  # a bud's petals are packed, not scattered
    for i in range(5):
        az = i * 2.0 * math.pi / 5.0 + rng.uniform(-0.06, 0.06) * slack
        tilt = petal_angle + rng.uniform(-0.07, 0.07) * slack
        petal_scale = flower_petal_scale * rng.uniform(0.96, 1.04)
        place(
            parts["petal_base_01"],
            f"{name}_petal_{i:02d}",
            collection,
            origin + Vector((rim_r * math.sin(az) * -1.0, rim_r * math.cos(az), rim_z - origin.z)),
            az,
            tilt,
            roll=rng.uniform(-0.05, 0.05) * slack,
            scale=(petal_scale,) * 3,
            keys=petal_keys(rng, stage),
        )

    # Sepals: five, offset half a segment from the petals. On a bud they clasp
    # it tightly -- the sepal lies against the petal along its base and middle
    # and only the tip stands off -- so their angle starts just outside the
    # petal angle rather than splayed. As the flower opens they swing back and
    # end up reflexed below the rim. No shape keys were delivered for the
    # sepal, so the blade itself stays rest pose and only this angle changes;
    # the standing-off tip would need a sepal_curve key to model properly.
    sepal_hug = math.degrees(petal_angle) + 3.0
    sepal_tilt = math.radians(sepal_hug + (SEPAL_TILT_OPEN - sepal_hug) * stage)
    for i in range(5):
        az = (i + 0.5) * 2.0 * math.pi / 5.0 + rng.uniform(-0.04, 0.04)
        tilt = sepal_tilt + rng.uniform(-0.06, 0.06)
        place(
            parts["sepal_base_01"],
            f"{name}_sepal_{i:02d}",
            collection,
            origin + Vector((rim_r * math.sin(az) * -1.0, rim_r * math.cos(az), rim_z - origin.z - 0.3)),
            az,
            tilt,
        )

    # Stamens and pistil are skipped outright on a bud: at BUD_STAGE and below
    # the petals have closed over them, so they would only add hidden geometry
    # and stray verts for anything that measures the flower from outside.
    if stage <= BUD_STAGE:
        for obj in collection.objects:
            if obj is not root:
                obj.parent = root
                obj.matrix_parent_inverse = root.matrix_world.inverted()
        return root, collection

    # Stamens, in two passes. The filaments go down first with their own bend,
    # then the anthers are seated on wherever each bent tip actually landed.
    #
    # The filament's bend key displaces the tip sideways by 2.57 mm at value
    # 1.0, and that sideways travel is in local X/Z, which the (1, 0.49, 1)
    # scale does not touch. Left alone, a shortened filament would therefore
    # bend more than twice as hard as the artist authored. Multiplying the
    # drawn value by FILAMENT_SCALE keeps deflection proportional to the length
    # that is actually on screen.
    #
    # The spread also has to close down as the flower does. At full bloom the
    # anthers may sit 5.6 mm off the axis, but a petal wall that has folded in
    # to 2.5 mm will not contain that -- measured on the first build, anthers
    # stood 2.7 mm proud of the petals at stage 0.12 and 1.5 mm at stage 0.34.
    # Tapering the maximum tilt with stage keeps the bundle inside the cup at
    # every stage while leaving full bloom exactly as it was.
    # Three things taper together, because a half-open flower has a small cup
    # and the stamens have to stay inside it: the filaments are still short and
    # elongating, the ring they rise from is tighter, and they lean less.
    filament_scale = FILAMENT_SCALE * (0.55 + 0.45 * stage)
    tilt_max = STAMEN_TILT_MAX * (0.12 + 0.88 * stage)
    ring_scale = 0.3 + 0.7 * stage
    filaments = []
    for i in range(STAMEN_COUNT):
        az = i * 2.0 * math.pi / STAMEN_COUNT + rng.uniform(-0.12, 0.12)
        tilt = math.radians(2.0 + (tilt_max - 2.0) * rng.random() ** STAMEN_TILT_BIAS)
        r = rim_r * rng.uniform(0.45, 0.85) * ring_scale
        base = origin + Vector((-r * math.sin(az), r * math.cos(az), rim_z - origin.z - 0.2))
        bend = rng.uniform(0.15, 0.70) * filament_scale * (0.3 + 0.7 * stage)
        filaments.append(
            place(
                parts["filament_base_01"],
                f"{name}_filament_{i:02d}",
                collection,
                base,
                az,
                tilt,
                # The bend key always throws the tip toward local -Z, which the
                # aiming basis puts on the outward, drooping side. Rolling each
                # filament a little keeps twenty stamens from bowing in lockstep
                # without letting any of them bend back in through the pistil.
                roll=rng.uniform(-1.0, 1.0),
                scale=(1.0, filament_scale, 1.0),
                keys={FILAMENT_BEND: bend},
            )
        )

    # The anther carries its own filament_bend key, which is a rigid move onto
    # the bent tip -- but one baked for an unscaled filament at bend 1.0, so it
    # cannot follow a filament that is scaled or bent by any other amount.
    # Measuring the evaluated tip instead keeps the two in contact whatever the
    # filament does, and leaves that key at 0.
    bpy.context.view_layer.update()
    depsgraph = bpy.context.evaluated_depsgraph_get()
    for i, filament in enumerate(filaments):
        tip, tangent = tip_frame(filament, depsgraph)
        place_aimed(
            parts["anther_base_01"],
            f"{name}_anther_{i:02d}",
            collection,
            tip,
            tangent,
            roll=rng.uniform(0.0, 2.0 * math.pi),
            keys={
                ANTHER_OPEN: max(0.0, rng.uniform(-0.3, 1.0) * stage),
                FILAMENT_BEND: 0.0,
            },
        )

    # Pistil: single, centred, its fused column buried in the receptacle. The
    # ovary flare at the pistil's own base is 0.77 mm across where the
    # receptacle wall is only 0.67 mm, so seating it flush leaves a thin ring
    # of pistil showing through the seam. Sinking it 0.6 mm puts that flare
    # where the wall has widened past it.
    place(
        parts["pistil_base_01"],
        f"{name}_pistil",
        collection,
        receptacle_base + Vector((0.0, 0.0, 0.6)),
        0.0,
        0.0,
    )

    for obj in collection.objects:
        if obj is not root:
            obj.parent = root
            obj.matrix_parent_inverse = root.matrix_world.inverted()
    return root, collection


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--library",
        default="artist_model/blossom_apple_elstar_2026_09_18.blend",
        help="part library delivered by the artist",
    )
    parser.add_argument("--out", default="results/blossom_assembly.blend")
    parser.add_argument(
        "--stage",
        type=float,
        default=1.0,
        help="0 = tight bud, 1 = fully open",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--variants",
        type=int,
        default=1,
        help="how many blossoms to build, laid out in a row along +X",
    )
    parser.add_argument(
        "--spacing", type=float, default=50.0, help="mm between variants"
    )
    parser.add_argument(
        "--stage-range",
        type=float,
        nargs=2,
        metavar=("LOW", "HIGH"),
        help="spread the variants evenly over this stage range instead of --stage",
    )
    args = parser.parse_args(argv)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.scale_length = 0.001  # 1 Blender unit = 1 mm

    parts = load_parts(args.library)
    for i in range(args.variants):
        if args.stage_range and args.variants > 1:
            low, high = args.stage_range
            stage = low + (high - low) * i / (args.variants - 1)
        elif args.stage_range:
            stage = args.stage_range[0]
        else:
            stage = args.stage
        root, _ = assemble(
            parts,
            name=f"blossom_{i + 1:03d}",
            stage=stage,
            seed=args.seed + i,
            origin=(i * args.spacing, 0.0, 0.0),
        )
        print(f"{root.name}: stage {stage:.2f}, seed {args.seed + i}, "
              f"{len(root.children)} parts")

    bpy.ops.wm.save_as_mainfile(filepath=bpy.path.abspath(args.out))
    print(f"saved {args.variants} blossom(s) -> {args.out}")


if __name__ == "__main__":
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    main(argv)
