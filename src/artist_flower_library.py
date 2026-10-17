"""Build the orchard's flower library from the artist-delivered blossom parts.

`FlowerLibrary` in cluster_generator builds every flower procedurally from
`flower_generator`. This is the drop-in alternative that assembles them from the
seven meshes the artist delivered, so the two can be swapped and the rest of the
orchard, dataset and training pipeline run unchanged. That swap is the point:
it is what lets "do the artist's meshes segment better than the procedural
ones?" be answered by a measurement rather than by looking at renders.

Three contracts have to be honoured for the rest of the pipeline to work:

* **Variant shape.** Each variant is `{"root", "parts", "params"}`, where
  `parts` carries `pedicel`, `receptacle`, `sepals`, `petals` and `stamens`,
  and `params["stage"]` is one of pink_bud / early_bloom / full_bloom.
* **Naming.** Children are `Flower_NNN_<Part>`; `generate_dataset` filters on
  `_Pedicel` to keep the stem out of the blossom mask, exactly as it does for
  the procedural flowers.
* **Origin and the two ends of the stem.** Every flower's pedicel has a tip
  connection point, where the receptacle and everything above it attach, and a
  bottom connection point at the far end. A cluster joins its flowers by their
  *bottom* points: `create_realistic_cluster` converges them all on one
  `stem_attachment_point` on the twig. It expresses that by handing each flower
  the position of its *receptacle* -- `attachment + direction * pedicel_length`
  -- together with a `stem_direction` pointing back down the stem, which
  `create_flower_instance` aims the local -Z at. So the object origin is the
  tip connection point, the stem runs from it along local -Z, and the bottom
  point lands on the shared attachment. The stem's modelled length therefore has
  to match what `get_pedicel_length` reports, or the bottom points miss the
  attachment by the difference.
"""

import importlib.util
import math
import random
from pathlib import Path

import bpy
from mathutils import Matrix, Vector

_ASSEMBLY = Path(__file__).resolve().parent.parent / "scripts" / "assemble_blossom.py"
_spec = importlib.util.spec_from_file_location("_assemble_blossom", _ASSEMBLY)
_ab = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_ab)

DEFAULT_LIBRARY = (
    Path(__file__).resolve().parent.parent
    / "artist_model"
    / "blossom_apple_elstar_2026_09_18_baked.blend"
)

# Where each named stage sits on the assembly script's continuous 0..1 scalar.
# pink_bud stays at or below its BUD_STAGE, which is what drops the stamens and
# pistil from a closed bud instead of burying invisible geometry inside it.
STAGE_RANGES = {
    "pink_bud": (0.0, _ab.BUD_STAGE),
    "early_bloom": (0.38, 0.62),
    "full_bloom": (0.85, 1.0),
}

STAGE_DISTRIBUTION = (("pink_bud", 0.20), ("early_bloom", 0.40), ("full_bloom", 0.40))

# How far each flower's random shape-key draws may stray from the delivered
# rest shape, as (tier, share of the library, spread). Every flower used to be
# drawn across the artist's whole authored range, which made the odd, heavily
# twisted or ruffled blade as common as an ordinary one. Real blossoms are
# mostly ordinary with a tail of odd ones, so most variants now stay near the
# rest pose and a tenth each go to medium and to the full range. The extreme
# tier is exactly the old behaviour.
VARIATION_TIERS = (("mild", 0.80, 0.35), ("medium", 0.10, 0.65), ("extreme", 0.10, 1.0))

# Keys authored by scripts/add_part_shape_keys.py, which the delivery lacks.
SEPAL_REFLEX = "sepal_reflex"
PEDICEL_BEND = "pedicel_bend"

# Matches AppleFlowerSpec.PEDICEL_LENGTH in flower_generator, widened by the
# same 20% the procedural path applies, so the two libraries spread their
# clusters over the same range of stem lengths.
PEDICEL_LENGTH_RANGE = (12.0, 36.0)

# The delivered parts assemble into a blossom whose size-versus-stage curve
# differs from the procedural one, and the procedural one tracks both real
# annotation sets almost percentile for percentile (equivalent mask side 27.4 px
# against 27.3). An uncalibrated artist arm rendered 40% smaller in mask area,
# which dominated a segmentation comparison between the two and made it measure
# size rather than mesh quality.
#
# So the blossom head is scaled per stage, fitted against the procedural arm's
# 3D diagonals (bud 29.6 mm, early 45.9, full 55.9). A single global factor does
# not work: at 1.28 the buds still came out 20% small while full bloom overshot
# by 17%, because these petals splay wider with stage than the procedural ones.
#
# This is calibration to the target domain, not flattery of the meshes -- with
# both arms landing on the same apparent size, a comparison between them is
# about shape. It does sit awkwardly against the botanical note that bud petals
# are a fifth to a third of final size: matching the real *annotation*
# distribution needs larger buds than that implies.
#
# The pedicel is deliberately excluded from the scaling: the cluster layout
# spaces flowers by stem length, so scaling the stem would spread clusters apart
# as a side effect.
BLOSSOM_SCALE = {
    "pink_bud": 1.59,
    "early_bloom": 1.26,
    "full_bloom": 1.09,
}


# The delivered parts are coarse cages -- a petal is 140 vertices -- and their
# subsurf modifier is what makes a petal a broad smooth blade. Evaluating that
# modifier for 500 variants at render time is not affordable (one build reached
# 88 GB resident, another crashed inside OpenSubdiv), but simply removing it
# left the cage, whose narrower silhouette stopped the five petals meeting: the
# blossom rendered as a ring of detached fragments in 11 pieces instead of one.
#
# scripts/bake_subdivision.py bakes the subdivision into the meshes, shape keys
# and all, so the library loads parts that are already dense and carry no
# modifier. Silhouette correct, nothing to evaluate per instance.


def _load_parts(library_path):
    """Append the seven base parts once; every variant link-duplicates them."""
    existing = {n: bpy.data.objects.get(n) for n in _ab.BASE_PARTS}
    if all(existing.values()):
        return existing
    return _ab.load_parts(str(library_path))


# The delivered meshes carry a single placeholder material slot. The rest of
# the pipeline expects the per-part materials that flower_generator assigns, and
# colour is a dominant segmentation cue, so an artist flower left with its
# delivered slot would render as an undifferentiated white shape and make the
# comparison meaningless. These mirror flower_generator exactly.
# The pedicel, the calyx tube (receptacle) and the sepals are one continuous
# piece of green tissue on a real flower, so they share one material rather
# than the three different greens they used to carry. Only the stamens differ.
FLOWER_GREEN = (0.30, 0.50, 0.27, 1.0)
# The styles are far paler than the calyx -- almost white with a green cast --
# so the pistil does not share the green.
PISTIL_PALE = (0.88, 0.92, 0.84, 1.0)
PART_COLOURS = {
    "sepal": FLOWER_GREEN,
    "receptacle": FLOWER_GREEN,
    "pedicel": FLOWER_GREEN,
    "pistil": PISTIL_PALE,
    "stamen": (1.0, 0.85, 0.3, 1.0),
}

# Petals redden as the flower closes, the same mapping flower_generator uses.
PINK_BY_STAGE = {"pink_bud": "heavy", "early_bloom": "light", "full_bloom": "white"}


def _stem_ends(obj, depsgraph):
    """World-space (tip, base) of a placed pedicel, read off the evaluated mesh."""
    evaluated = obj.evaluated_get(depsgraph)
    mesh = evaluated.to_mesh()
    try:
        coords = [v.co.copy() for v in mesh.vertices]
        high = max(c.y for c in coords)
        low = min(c.y for c in coords)
        top = [c for c in coords if c.y > high - 0.05]
        bottom = [c for c in coords if c.y < low + 0.05]
        tip = sum(top, Vector()) / len(top)
        base = sum(bottom, Vector()) / len(bottom)
    finally:
        evaluated.to_mesh_clear()
    return obj.matrix_world @ tip, obj.matrix_world @ base


def _seat_pedicel(obj):
    """Put the stem's tip on the origin with its base straight down local -Z.

    A cluster converges its flowers' bottom attachment points on one spot, and
    it does that by placing each receptacle a stem-length along the flower's
    own -Z. That only works if the stem actually runs down -Z. Bending it bows
    the base sideways, so the chord from tip to base is rotated back onto -Z
    first; seating the tip afterwards then puts the base exactly where the
    cluster expects to find it. get_pedicel_length reads the Z extent, which
    after this is the chord, so the two agree by construction.
    """
    bpy.context.view_layer.update()
    tip, base = _stem_ends(obj, bpy.context.evaluated_depsgraph_get())
    chord = base - tip
    if chord.length > 1e-6:
        align = chord.normalized().rotation_difference(Vector((0.0, 0.0, -1.0)))
        obj.matrix_basis = align.to_matrix().to_4x4() @ obj.matrix_basis
        bpy.context.view_layer.update()
        tip, base = _stem_ends(obj, bpy.context.evaluated_depsgraph_get())
    obj.location -= tip
    return (base - tip).length


def _share_keyed_mesh(objects, keys):
    """Give a group of parts one shared, keyed mesh instead of one each.

    Shape key values live on the mesh datablock, so varying them per object
    means a unique mesh per object: at 500 variants the artist library was
    creating ~45 of them per flower, and a two-tree orchard then copied those
    again per placement. That reached 88 GB of resident memory and stalled the
    render outright.

    Petals keep their own meshes, because at this camera distance the petal
    silhouette is most of what the detector sees. Sepals, filaments and anthers
    share one mesh per flower: they are 2-7 mm parts on a blossom that covers
    about 27 px, so their per-organ key differences are far below a pixel.
    Position, orientation and roll are object-level and still vary per organ,
    and every variant still draws its own values -- what is lost is only the
    difference *within* one flower's twenty stamens.
    """
    if not objects:
        return
    _ab.set_keys(objects[0], keys)
    for obj in objects[1:]:
        obj.data = objects[0].data


def _assign_material(obj, material):
    """Replace the delivered placeholder slot rather than adding beside it."""
    obj.data.materials.clear()
    obj.data.materials.append(material)


def _build_variant(parts, variant_id, stage, collection, rng, tier="extreme", spread=1.0):
    """Assemble one flower and return it in the library's variant format."""
    from .flower_generator import create_material
    from .material_setup import create_petal_material, normalise_petal_uv

    name = f"Flower_{variant_id:03d}"
    built = {"petals": [], "sepals": [], "stamens": []}
    petal_material = create_petal_material(
        pink_level=PINK_BY_STAGE[stage_name_for(stage)]
    )
    sepal_material = create_material("FlowerGreen_Mat", PART_COLOURS["sepal"])
    stamen_material = create_material("Stamen_Mat_0", PART_COLOURS["stamen"])
    receptacle_material = create_material("FlowerGreen_Mat", PART_COLOURS["receptacle"])
    pistil_material = create_material("FlowerPistil_Mat", PART_COLOURS["pistil"])
    pedicel_material = create_material("FlowerGreen_Mat", PART_COLOURS["pedicel"])

    # Everything is assembled about the pedicel base and then shifted down, so
    # the receptacle lands on the origin the way the procedural flower does.
    # The stem is stretched along its own axis to a drawn length: the cluster
    # layout spaces flowers by pedicel length, so leaving every artist flower
    # on the one delivered 22.4 mm stem collapses a cluster into a single blob
    # instead of a staggered spray. The range matches the procedural spec.
    # The stem is modelled from its bottom point growing +Y, so placing it a
    # pedicel-length below the origin puts its tip exactly on the origin: the
    # receptacle sits there and the bottom point ends up at local -Z * length,
    # which is where the cluster's shared attachment lands.
    pedicel_length = rng.uniform(*PEDICEL_LENGTH_RANGE)
    stem_ratio = pedicel_length / _ab.PEDICEL_TIP_Y
    # The bend displaces the tip in local X/Z, which the length-only scale does
    # not touch, so a short stem would bow as hard as a long one. Scaling the
    # drawn value by the same ratio keeps the bow proportional to the stem.
    pedicel = _ab.place(
        parts["pedicel_base_01"], f"{name}_Pedicel", collection,
        Vector((0.0, 0.0, -pedicel_length)), 0.0, 0.0,
        roll=rng.uniform(0.0, 2.0 * math.pi),
        scale=(1.0, stem_ratio, 1.0),
        keys={PEDICEL_BEND: rng.uniform(0.0, 1.0) * stem_ratio},
    )
    _seat_pedicel(pedicel)
    receptacle = _ab.place(
        parts["receptacle_base_01"], f"{name}_Receptacle", collection,
        Vector((0.0, 0.0, 0.0)), 0.0, 0.0,
    )
    _assign_material(pedicel, pedicel_material)
    _assign_material(receptacle, receptacle_material)

    # The rim sits above the receptacle, and the receptacle sits on the origin.
    # Writing this as RECEPTACLE_RIM_Y - PEDICEL_TIP_Y, as it was at first, put
    # every petal, sepal and stamen 22 mm below its own receptacle.
    rim_z = _ab.RECEPTACLE_RIM_Y
    rim_r = _ab.RECEPTACLE_RIM_R

    petal_tilt = _ab.petal_tilt(stage)
    bud_scale = rng.uniform(*_ab.PETAL_SCALE_BUD_RANGE)
    flower_scale = min(1.0, bud_scale + (1.0 - bud_scale) * stage / _ab.PETAL_GROWN)
    slack = 0.2 + 0.8 * stage
    for i in range(5):
        az = i * 2.0 * math.pi / 5.0 + rng.uniform(-0.06, 0.06) * slack
        built["petals"].append(
            _ab.place(
                parts["petal_base_01"], f"{name}_Petal_{i}", collection,
                Vector((-rim_r * math.sin(az), rim_r * math.cos(az), rim_z)),
                az,
                petal_tilt + rng.uniform(-0.07, 0.07) * slack,
                roll=rng.uniform(-0.05, 0.05) * slack,
                scale=(flower_scale * rng.uniform(0.96, 1.04),) * 3,
                keys=_ab.petal_keys(rng, stage, spread),
            )
        )
        normalise_petal_uv(built["petals"][-1].data)
        _assign_material(built["petals"][-1], petal_material)

    # Sepals clasp the bud and reflex back below the rim as the flower opens,
    # so the blade angle has to travel with the stage the way the validated
    # assembly does it. sepal_reflex peels the tip only; pinning the blade at
    # the petal angle and leaving the rest to the key left the sepals splayed
    # out alongside the petals at full bloom, covering them in a green star
    # instead of sitting behind them. Interpolating from the hug angle keeps
    # the bud clasp the key was added for -- at stage 0 this is sepal_hug.
    sepal_hug = math.degrees(petal_tilt) + 3.0
    sepal_tilt = math.radians(
        sepal_hug + (_ab.SEPAL_TILT_OPEN - sepal_hug) * stage
    )
    for i in range(5):
        az = (i + 0.5) * 2.0 * math.pi / 5.0 + rng.uniform(-0.04, 0.04)
        built["sepals"].append(
            _ab.place(
                parts["sepal_base_01"], f"{name}_Sepal_{i}", collection,
                Vector((-rim_r * math.sin(az), rim_r * math.cos(az), rim_z - 0.3)),
                az,
                sepal_tilt + rng.uniform(-0.06, 0.06),
            )
        )
        _assign_material(built["sepals"][-1], sepal_material)
    _share_keyed_mesh(
        built["sepals"],
        {SEPAL_REFLEX: stage * (0.625 + (rng.uniform(0.25, 1.0) - 0.625) * spread)},
    )

    if stage > _ab.BUD_STAGE:
        filament_scale = _ab.FILAMENT_SCALE * (0.55 + 0.45 * stage)
        tilt_max = _ab.STAMEN_TILT_MAX * (0.12 + 0.88 * stage)
        ring = 0.3 + 0.7 * stage
        filaments = []
        for i in range(_ab.STAMEN_COUNT):
            az = i * 2.0 * math.pi / _ab.STAMEN_COUNT + rng.uniform(-0.12, 0.12)
            tilt = math.radians(
                2.0 + (tilt_max - 2.0) * rng.random() ** _ab.STAMEN_TILT_BIAS
            )
            r = rim_r * rng.uniform(0.45, 0.85) * ring
            base = Vector((-r * math.sin(az), r * math.cos(az), rim_z - 0.2))
            filaments.append(
                _ab.place(
                    parts["filament_base_01"], f"{name}_Stamen_{i}", collection,
                    base, az, tilt,
                    roll=rng.uniform(-1.0, 1.0),
                    scale=(1.0, filament_scale, 1.0),
                )
            )
        _share_keyed_mesh(
            filaments,
            {
                _ab.FILAMENT_BEND: rng.uniform(0.15, 0.70)
                * filament_scale
                * (0.3 + 0.7 * stage)
            },
        )
        bpy.context.view_layer.update()
        depsgraph = bpy.context.evaluated_depsgraph_get()
        anthers = []
        for i, filament in enumerate(filaments):
            tip, tangent = _ab.tip_frame(filament, depsgraph)
            anther = _ab.place_aimed(
                parts["anther_base_01"], f"{name}_Stamen_{i}_Anther", collection,
                tip, tangent,
                roll=rng.uniform(0.0, 2.0 * math.pi),
            )
            _assign_material(filament, stamen_material)
            _assign_material(anther, stamen_material)
            anthers.append(anther)
            built["stamens"].extend((filament, anther))
        _share_keyed_mesh(
            anthers,
            {
                _ab.ANTHER_OPEN: max(0.0, rng.uniform(-0.3, 1.0) * stage),
                _ab.FILAMENT_BEND: 0.0,
            },
        )

        pistil = _ab.place(
            parts["pistil_base_01"], f"{name}_Pistil", collection,
            Vector((0.0, 0.0, 0.6)), 0.0, 0.0,
        )
        _assign_material(pistil, pistil_material)
        built["stamens"].append(pistil)

    # Scale the head about the origin, where the receptacle sits, so the whole
    # blossom grows while the stem and its attachment point stay put.
    factor = BLOSSOM_SCALE[stage_name_for(stage)]
    if factor != 1.0:
        grow = Matrix.Scale(factor, 4)
        for obj in [receptacle, *built["petals"], *built["sepals"], *built["stamens"]]:
            obj.matrix_basis = grow @ obj.matrix_basis

    everything = [pedicel, receptacle, *built["petals"], *built["sepals"], *built["stamens"]]

    root = bpy.data.objects.new(name, None)
    root.empty_display_type = "PLAIN_AXES"
    root.empty_display_size = 2.0
    collection.objects.link(root)
    for obj in everything:
        obj.parent = root
    root.hide_set(True)

    return {
        "root": root,
        "parts": {
            "pedicel": pedicel,
            "receptacle": receptacle,
            "petals": built["petals"],
            "sepals": built["sepals"],
            "stamens": built["stamens"],
        },
        "params": {
            "stage": stage_name_for(stage),
            "stage_scalar": stage,
            "variation": tier,
            "spread": spread,
        },
    }


def stage_name_for(scalar):
    """Map the continuous stage scalar back onto the library's stage names."""
    if scalar <= _ab.BUD_STAGE:
        return "pink_bud"
    if scalar < 0.75:
        return "early_bloom"
    return "full_bloom"


def generate_artist_flower_library(num_variants=30, library_path=None, seed=0):
    """Assemble `num_variants` blossoms from the delivered parts."""
    collection = bpy.data.collections.get("FlowerVariants")
    if collection:
        for obj in list(collection.objects):
            bpy.data.objects.remove(obj)
        bpy.data.collections.remove(collection)
    collection = bpy.data.collections.new("FlowerVariants")
    bpy.context.scene.collection.children.link(collection)

    parts = _load_parts(Path(library_path or DEFAULT_LIBRARY))
    rng = random.Random(seed)

    counts = []
    allocated = 0
    for stage, ratio in STAGE_DISTRIBUTION:
        count = max(1, int(num_variants * ratio))
        counts.append([stage, count])
        allocated += count
    counts[1][1] += num_variants - allocated

    variants = []
    variant_id = 0
    for stage_name, count in counts:
        low, high = STAGE_RANGES[stage_name]
        for tier, spread in _tier_plan(count, rng):
            variants.append(
                _build_variant(
                    parts, variant_id, rng.uniform(low, high), collection, rng,
                    tier=tier, spread=spread,
                )
            )
            variant_id += 1
    return variants


def _tier_plan(count, rng):
    """Exact tier shares for one stage's variants, in shuffled order.

    Allotted per stage rather than drawn per flower, so the shares hold within
    every stage and do not drift with a small library.
    """
    plan = []
    for tier, share, spread in VARIATION_TIERS[1:]:
        plan += [(tier, spread)] * round(count * share)
    mild = VARIATION_TIERS[0]
    plan += [(mild[0], mild[2])] * (count - len(plan))
    rng.shuffle(plan)
    return plan


class ArtistFlowerLibrary:
    """Same surface as `cluster_generator.FlowerLibrary`, artist meshes inside."""

    def __init__(self, library_path=None, seed=0):
        self.library_path = library_path
        self.seed = seed
        self.variants = []
        self.variants_by_stage = {"pink_bud": [], "early_bloom": [], "full_bloom": []}

    def generate(self, num_variants=50, verbose=True):
        if verbose:
            print(f"\n{'=' * 60}")
            print("GENERATING ARTIST FLOWER LIBRARY")
            print(f"{'=' * 60}")

        self.variants = generate_artist_flower_library(
            num_variants=num_variants, library_path=self.library_path, seed=self.seed
        )
        for variant in self.variants:
            self.variants_by_stage[variant["params"]["stage"]].append(variant)

        if verbose:
            print(f"\nAssembled {len(self.variants)} flowers from artist parts:")
            for stage, group in self.variants_by_stage.items():
                print(f"  {stage:15s}: {len(group):3d} variants")
            for tier, _, spread in VARIATION_TIERS:
                n = sum(v["params"]["variation"] == tier for v in self.variants)
                print(f"  variation {tier:8s} (spread {spread:.2f}): {n:3d}")
        return self.variants

    def get_random_variant(self, stage_preference=None):
        if stage_preference and self.variants_by_stage.get(stage_preference):
            return random.choice(self.variants_by_stage[stage_preference])
        return random.choice(self.variants)

    def get_king_bloom_variant(self, min_stage="pink_bud"):
        order = ["pink_bud", "early_bloom", "full_bloom"]
        candidates = []
        for stage in order[order.index(min_stage):]:
            candidates.extend(self.variants_by_stage.get(stage, []))
        return random.choice(candidates or self.variants)
