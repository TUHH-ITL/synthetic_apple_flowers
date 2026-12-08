import blenderproc as bproc  # isort: skip  # must be first line for BlenderProc

"""Generate a tiled BlenderProc dataset with COCO instance segmentation annotations.

Loads the orchard from generate_orchard.py and renders only tiles that contain
flowers, using Blender's render border to produce crops identical to slicing the
full-resolution virtual image.  Only flowers in the closest row to the camera are
annotated; background rows remain visible for context.

Outputs:
    - RGB tile images (640x640 from a 5328x4608 virtual image)
    - Depth maps (raw .npy and visualization .png)
    - Instance segmentation masks (closest row only)
    - COCO format annotations
    - Tile metadata (pixel offsets in the virtual image)

Configuration:
    tile_size           Size of each output tile (default 640)
    full_resolution     Virtual full image size (default 5328x4608)
    tile_overlap        Pixel overlap between adjacent tiles (default 128)
    min_flowers_per_tile  Minimum flowers for a tile to be a "flower tile"
    empty_tile_ratio    Target fraction of tiles without flowers (default 0.1)
    enable_distance     Whether to save distance maps alongside RGB tiles (default True)

Usage:
    .venv/bin/blenderproc run scripts/generate_dataset.py
    .venv/bin/blenderproc run scripts/generate_dataset.py -- --orchard orchard_100_clusters.blend --output dataset_blenderproc_100_clusters --num-images 40
"""

import argparse
import math
import random
import sys
from pathlib import Path

import numpy as np

DEBUG = False

CONFIG = {
    "orchard_file": "orchard.blend",
    "output_dir": "dataset_blenderproc",
    "num_images": 20,
    "full_resolution": (5328, 4608),
    "focal_length": 6.0,    # mm
    "sensor_width": 13.30,  # mm
    "sensor_height": 11.53,  # mm
    "camera_distance_range": (2500.0, 4000.0),  # mm to closest tree
    "camera_height_range": (1400.0, 2000.0),    # mm above ground
    # Where on the tree the camera is pointed. The trees are 2.1 m to 2.9 m
    # tall, so aiming at 1.0-1.5 m puts the frame on the trunk and the lower
    # canopy, and with BlenderProc's default 50 mm lens only the top quarter of
    # the frame is above the horizon -- where the next rows' canopies, 3.5 m
    # and 7 m back, cover it completely. The result is a render with no sky in
    # it: measured on the distance pass, 63% of every tile is background past
    # 10 m, and that background is the HDRI's ground at luminance 60-70, green
    # in 8-17% of its pixels and bluer than it is red in 0.3%.
    #
    # The real Basler frames are the opposite. Their blown-out background sits
    # in the top five tile rows of ten, 12-28% of it clipped, and is exactly
    # zero in the bottom five: a photographer shooting blossom against the sky.
    "aim_height_range": (1000.0, 1500.0),       # mm above ground
    "orbit": False,  # 360° azimuth orbit; use --orbit for single-tree orchards
    "tile_size": 640,
    "tile_overlap": 128,
    "min_flowers_per_tile": 1,
    "empty_tile_ratio": 0.1,
    # Instances smaller than this are dropped to background before the COCO
    # writer sees them. Human annotators do not label specks: the 1st
    # percentile of real instance area is 56 px in the Basler set and 50 px in
    # the ZED set, so anything under ~40 px is an artefact of tiling and
    # occlusion, not something the real ground truth would contain. The floor
    # sits just below both percentiles so the handful of genuinely tiny real
    # instances still have synthetic counterparts.
    "min_instance_area_px": 40,
    # Leaf occlusion splits a rendered blossom into crescents. The closing is
    # deliberately small: measured against the ZED labels, an unoccluded apple
    # blossom is a five-pointed star of solidity 0.70, and a human tracing one
    # keeps the notches between the petals. A radius that rounds them off also
    # reaches sideways far enough to merge the mask with the next blossom.
    "mask_close_frac": 0.04,
    "mask_close_radius_limits": (0, 2),
    # After closing, satellite pieces below this many pixels are dropped. The
    # threshold is absolute rather than a fraction of the largest piece,
    # because it is calibrated against what a human actually drew: the
    # smallest satellite in the ZED set is 23 px (median 282), while the
    # renderer emits 4 px slivers glimpsed through a leaf gap. A relative cut
    # at 15% of the largest piece would have deleted the 12.2% satellite that
    # does exist in the real set; 20 px sits below everything real.
    "mask_min_satellite_px": 20,
    # Tiles containing a blossom shattered into more pieces than this are
    # dropped outright. The real labels run 95.5% single-piece, 4.2% two,
    # 0.3% three, and never more: a four-piece mask is a label type the real
    # ground truth has no example of, so the tile teaches a shape that cannot
    # pay off. Two-piece masks are kept -- the real set contains those.
    "max_mask_fragments": 3,
    # Blossoms sliced by a tile boundary become strips that no full-image
    # annotation would ever contain, but deleting every sliced copy leaves
    # visible blossom pixels unlabelled in the tile that cut them, which
    # teaches the RPN and the classifier to call a real flower background --
    # the one failure mode worse than a ragged mask. So a sliced piece is kept
    # and only slivers go, under a floor of its own: 20 px rather than the
    # 40 px that whole instances face, because a cut blossom is legitimately
    # smaller than an uncut one and the alternative to a small label here is
    # no label at all.
    "drop_border_instances": True,
    "min_border_area_px": 20,
    # The real COCO files from both cameras use this single class name.
    "annotation_class_name": "appleflower",
    "hdri_dir": "assets/HDRIs",
    # The two camera domains were shot under different skies: the Basler
    # mapping frames on an overcast, drizzly day, the ZED pruning frames in
    # direct sun. Those are different lighting problems, not different
    # materials, so the pool is split by what each probe actually contains --
    # measured with scripts/analysis/classify_hdris.py, because Poly Haven's
    # own metadata does not predict it (charolettenbrunn_park lights a scene
    # with a hard sun at evs_cap 24, while several assets tagged "clear / high
    # contrast / sun" at evs_cap 27 are diffuse).
    #
    # "peak/mean" below is the upper hemisphere's peak luminance over its mean:
    # a sun disc runs hundreds to tens of thousands, an overcast sky under ~40.
    "hdri_sun": [
        "bloem_train_track_clear_4k.exr",   # 75798
        "stream_4k.exr",                    #  2019
        "charolettenbrunn_park_4k.exr",     #  1952
        "emmarentia_4k.exr",                #  1780
        "garden_nook_4k.exr",               #   272
    ],
    "hdri_hazy": [
        "lakeside_4k.exr",
        "je_gray_02_4k.exr",
        "bloem_field_sunrise_4k.exr",
        "alps_field_4k.exr",
    ],
    "hdri_diffuse": [
        "flower_hillside_4k.exr",
        "autumn_hill_view_4k.exr",
        "meadow_2_4k.exr",
        "dry_orchard_meadow_4k.exr",
        "wildflower_field_4k.exr",
        "sunflowers_4k.exr",
        "resting_place_4k.exr",
        "dreifaltigkeitsberg_4k.exr",
        "hilly_terrain_01_4k.exr",
        "sunny_rose_garden_4k.exr",
        "evening_meadow_4k.exr",
        "horn-koppe_spring_4k.exr",
        "killesberg_park_4k.exr",
        "river_alcove_4k.exr",
        "cloudy_netted_nursery_4k.exr",
        "farmland_overcast_4k.exr",
        "bryanston_park_sunrise_4k.exr",
    ],
    # diffuse | sun | mixed. Before the sun probes were added the pool held
    # exactly one, drawn 1 frame in 21, so a detector for the sunlit pruning
    # domain had effectively never seen direct light.
    "lighting": "mixed",
    # Blender 4.2 defaults to the AgX view transform, which rolls highlights off
    # smoothly and never reaches 255. Measured against the real evaluation
    # tiles, 9.4% of their pixels are clipped past 250 while our renders clipped
    # exactly 0.00% -- a real camera saturates constantly on sunlit white
    # petals, and at a 27 px blossom a blown white blob is much of what a real
    # flower looks like. "Standard" clips the way a camera does.
    "view_transform": "Standard",
    # Cameras do not hold one exposure across a field either; this jitters it so
    # some frames blow out more than others, the way an auto-exposing camera
    # does as it pans across sky and canopy.
    # Calibrated against the real evaluation tiles (mean L 145.4, 9.56% of
    # pixels clipped past 250) by re-exposing 120 already-rendered tiles offline
    # and measuring, rather than from a two- or three-pose probe. Those small
    # probes were badly unrepresentative -- one reported 53% clipping at an
    # exposure where the true figure over 120 tiles is under 1% -- because
    # sky-to-sky variance across the pool swamps a sample that size.
    #
    # Measured over 120 tiles, relative to a -0.8 EV render: +2.0 EV gives
    # L 135 / 8.4% clipped, +2.2 gives L 143 / 9.3%, +2.4 gives L 150 / 10.3%.
    # Brightness and clipping rise together and both hit target at +2.2, so an
    # earlier conclusion that the two could not be matched at once was an
    # artefact of the bad probe, not a property of the renderer.
    "exposure_range": (1.0, 1.8),
    "render_engine": "CYCLES",
    "samples": 64,
    "use_denoising": True,
    "enable_distance": True,
}

# The project targets two real camera domains, and they do not agree on what a
# label looks like. Measured on the annotations themselves -- 331 instances in
# 20 ZED frames at 1920x1200, 1166 instances in 4 Basler frames at 4608x5328:
#
#                        ZED      Basler
#   density           7.2 /MP    11.9 /MP
#   area p50            744 px      746 px
#   single-piece         95.5%       83.0%
#   fragments MAX            3           6
#   smallest satellite   23 px       11 px
#
# Flower pixel size is the same in both, which is why one render resolution
# serves them. Everything else differs: Basler resolves the leaf-occlusion gaps
# that ZED's lower resolution blurs shut, so its hand labels genuinely come
# apart into more pieces and smaller specks. Tuning one dataset to sit between
# the two produces masks that match neither, and the thresholds below were
# previously ZED's while the evaluation ran against Basler tiles.
#
# So a scenario switches the mask convention and the sky together, because the
# camera that determines one determines the other.
# The sky is not just the light. It is also most of what the camera sees past
# the canopy, and the HDRIs' own ground fills our backgrounds with whatever
# grows in them. Measured per sky over a 70-pose bare-canopy Basler render, the
# fraction of green-dominant pixels in a tile ranges from 0.013 to 0.498 across
# the seventeen "diffuse" skies -- a 38x spread set by the sky alone, against a
# real Basler figure of 0.072. For comparison, hiding every leaf object in the
# canopy moved the same figure only from 0.426 to 0.260. The background was the
# larger term all along.
#
# Brightness and clipping vary with it, and both matter: picking on greenness
# alone would take autumn_hill_view (0.013) and horn-koppe_spring (0.055),
# which blow out 24% and 41% of their pixels against the real tiles' 12%.
#
#      veg   lum50    clip   sky                     (real Basler: .072 130 .119)
#    0.019   148.9  0.0827   killesberg_park          kept
#    0.032   165.3  0.0300   river_alcove             kept
#    0.085   162.1  0.0123   dreifaltigkeitsberg      kept
#    0.109   132.1  0.0565   flower_hillside          kept
#    0.013   185.3  0.2368   autumn_hill_view         dropped, clips 2x too much
#    0.055   194.9  0.4093   horn-koppe_spring        dropped, clips 3.4x
#    0.153+    ...     ...   nine greener skies       dropped, 2-7x too green
#
# Four skies is thin for lighting variety, and that is a real cost of this
# selection rather than a free win. The sun pool is left alone: the ZED frames
# carry foliage, 0.305 green-dominant, and our ZED renders already sit at
# 0.281.
HDRI_POOLS = {
    # Selected on the greenness of what filled the background when the camera
    # was aimed at the trunk, which was the HDRI's own ground past the last
    # tree row. Correcting the aim replaced that background with sky and so
    # retired the criterion: measured under the corrected framing, two of these
    # four carry a sun that clips the blossoms while leaving the background
    # untouched, and one puts sky in 1.3% of its background pixels because the
    # probe was shot among trees.
    "basler": [
        "killesberg_park_4k.exr",
        "river_alcove_4k.exr",
        "dreifaltigkeitsberg_4k.exr",
        "flower_hillside_4k.exr",
    ],
    # Selected instead on the ordering the real frames show -- background
    # clipping 10.0% against 0.6% inside the petal masks, a bright ceiling
    # behind a white blossom -- which is one measurement on the probe itself
    # and needs no render: the radiance of the band 0-25 degrees above the
    # horizon, which is what the top tile rows see, over the cosine-weighted
    # irradiance of the whole upper hemisphere, which is what lights a petal.
    # The ratio is independent of the world strength the renderer applies,
    # since strength scales both.
    #
    # These four are every probe in the pool with no sun disc (peak over mean
    # under 200, the test classify_hdris.py uses) and a horizon band that is
    # actually sky rather than canopy. They span ratio 0.41 to 1.59, where the
    # old pool spanned 0.07 to 0.41 -- the whole old pool sits at or below the
    # bottom of this one.
    "basler_sky": [
        "wildflower_field_4k.exr",
        "farmland_overcast_4k.exr",
        "bryanston_park_sunrise_4k.exr",
        "killesberg_park_4k.exr",
    ],
    # Nine Poly Haven skies picked by eye against the real Basler frames,
    # which show blue sky and hard shadows in many tiles where both pools
    # above are overcast or sunless. Not selected on any measurement; they
    # span sky-band/ambient ratio 0.08 to 1.58 and include two with a sun
    # disc (whipple_creek_gazebo, lush_dirt_path).
    "basler_polyhaven": [
        "roof_garden_4k.exr",
        "whipple_creek_gazebo_4k.exr",
        "overcast_soil_puresky_4k.exr",
        "mud_road_puresky_4k.exr",
        "evening_road_01_puresky_4k.exr",
        "lush_dirt_path_4k.exr",
        "nature_reserve_forest_4k.exr",
        "river_walk_1_4k.exr",
        "monks_forest_4k.exr",
    ],
}

SCENARIOS = {
    "zed": {
        "max_mask_fragments": 3,
        "mask_min_satellite_px": 20,
        "lighting": "sun",
    },
    "basler": {
        "max_mask_fragments": 6,
        "mask_min_satellite_px": 10,
        "lighting": "diffuse",
        "hdri_pool": "basler",
        # The real Basler frames are 4608x5328 -- portrait. The default here is
        # the transpose of that, which was never deliberate, and with a 50 mm
        # lens it costs 5 degrees of the vertical field: BlenderProc fits the
        # 36 mm sensor to whichever axis is longer, so the long axis is 39.6
        # degrees and the short one 34.6 either way. Pixel scale is therefore
        # identical between the two and blossom sizes do not move, but the
        # landscape frame trades vertical field for horizontal -- on the one
        # axis whose content differs top to bottom, sky above and canopy below.
        # It also makes the tile grid 9 rows by 10 columns where the real one
        # is 10 by 9, so a comparison by tile row compared different rows.
        "full_resolution": (4608, 5328),
    },
    # The thinning arm's wrist camera (ZED X left eye, as the Isaac sim wrist
    # camera: 1920x1200, fx = fy = 741.6 px, about 105 x 78 degrees, pinhole).
    # It works 0.25-1.0 m from the canopy, so each pose is a close-up aimed at
    # one blossom from the alley side rather than a whole-row view, and the
    # frame is rendered whole as one tile. Mask convention follows the ZED.
    "wrist": {
        "max_mask_fragments": 0,  # flower masks are not the target here; keep every frame
        "mask_min_satellite_px": 20,
        "lighting": "sun",
        "full_resolution": (1920, 1200),
        "tile_size": 1920,
        "tile_overlap": 0,
        "camera_K": [[741.6, 0.0, 960.0], [0.0, 741.6, 600.0], [0.0, 0.0, 1.0]],
        "wrist_distance_range": (250.0, 1000.0),  # mm, camera to aimed blossom
    },
}



def _parse_args():
    """Parse optional command-line overrides passed after '--' in blenderproc run."""
    try:
        sep = sys.argv.index("--")
        script_args = sys.argv[sep + 1:]
    except ValueError:
        # BlenderProc doesn't keep '--' in sys.argv; fall back to all args.
        script_args = sys.argv[1:]

    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--orchard",    default=None)
    parser.add_argument("--output",     default=None)
    parser.add_argument("--num-images", type=int, default=None)
    parser.add_argument(
        "--seed", type=int, default=None,
        help="Seed camera poses, tile selection and HDRI choice. Two runs with "
             "the same seed see the orchard from identical viewpoints, which is "
             "what makes an A/B between two orchards a controlled comparison "
             "rather than two different samples of the canopy.",
    )
    parser.add_argument(
        "--orbit", action="store_true", default=False,
        help="360° azimuth orbit around the target tree (use for single-tree orchards)",
    )
    parser.add_argument(
        "--raw-masks", action="store_true", default=False,
        help="Skip the mask reshaping and the tile-edge/speck filters, writing "
             "the renderer's pixel-exact masks. Used to iterate on the "
             "reshaping parameters offline instead of re-rendering for each "
             "candidate: render once with this, then apply candidates to the "
             "saved masks.",
    )
    parser.add_argument(
        "--exposure", type=float, default=None,
        help="Fixed exposure in EV, overriding the jitter range. Used to "
             "calibrate against the real tiles' clipping rate before a build.",
    )
    parser.add_argument(
        "--exposure-range", type=float, nargs=2, metavar=("MIN", "MAX"),
        default=None,
        help="Exposure jitter range in EV, overriding the scenario default. A "
             "wide range turns one render into an exposure response curve, "
             "because the exposure of each pose is recorded per tile.",
    )
    parser.add_argument(
        "--aim-height", type=float, nargs=2, metavar=("MIN", "MAX"), default=None,
        help="Height range in mm the camera is pointed at, overriding the "
             "default 1000-1500. Decides how much of the frame sits above the "
             "canopy, and so how much sky the background holds.",
    )
    parser.add_argument(
        "--sepal-label", default="occluding", choices=["occluding", "all"],
        help="'occluding' labels a sepal pixel only where the flower's own "
             "petals lie behind it, which is how the real masks were traced: "
             "round the petals, taking in a sepal only where it crosses in "
             "front of one. 'all' labels every visible sepal pixel, as every "
             "build before this flag did.",
    )
    parser.add_argument(
        "--receptacle-label", default="flower", choices=["flower", "occluding", "none"],
        help="How the receptacle (hypanthium), the cup under the petals, is "
             "labelled. 'flower' puts it in the flower's mask, as every build "
             "before this flag did. 'occluding' treats it like a sepal under "
             "--sepal-label occluding: labelled only where it lies in front of "
             "its own flower's petals. 'none' leaves it out of the mask "
             "everywhere, like the pedicel.",
    )
    parser.add_argument(
        "--bark-library", default=None,
        help="Directory of bark texture sets (assets/bark_library/<name>/ "
             "with diffuse, normal, roughness, ao .jpg). Every camera pose "
             "gives each tree a random one of them or the beech bark, with a "
             "small hue / saturation / value jitter.",
    )
    parser.add_argument(
        "--sky-blowout", type=float, default=0.0, metavar="P",
        help="With probability P per camera pose, brighten the sky seen "
             "directly by the camera (not the light it casts) by a random "
             "SKY_BLOWOUT factor, so it clips to white as in the real frames.",
    )
    parser.add_argument(
        "--leaf-dr", action="store_true", default=False,
        help="Randomise the leaf material per tree and camera pose: hue, "
             "saturation, value (reflected and transmitted light alike) and "
             "a roughness scale (LEAF_DR).",
    )
    parser.add_argument(
        "--petal-texture-atlas", default=None,
        help="PNG atlas of real petal patches (scripts/build_petal_atlas.py), "
             "a square grid described by the JSON next to it. Each flower's "
             "petals take one random patch as their base colour, replacing "
             "the petal texture and every tint.",
    )
    parser.add_argument(
        "--petal-tint", default=None,
        help="JSON of per-stage petal chroma mixtures (scripts/analysis/"
             "fit_petal_tint.py). Each flower draws its own tint from its "
             "stage's mixture; without it every flower keeps its material's "
             "stage tint.",
    )
    parser.add_argument(
        "--full-resolution", type=int, nargs=2, metavar=("W", "H"), default=None,
        help="Virtual full image size, overriding the scenario's. 5328 4608 "
             "reproduces the landscape Basler frame every arm before the "
             "portrait fix was rendered with.",
    )
    parser.add_argument(
        "--view-transform", default=None,
        help="Blender view transform, overriding the default 'Standard'. "
             "'Standard' clips hard at 255 and was calibrated to match the "
             "real tiles' frame-wide clipping; measured inside the annotated "
             "masks it blows out 31%% of blossom pixels against the real 0.6%%. "
             "'AgX' keeps the highlight headroom instead, so the camera's own "
             "shoulder can be fitted offline rather than guessed at render "
             "time.",
    )
    parser.add_argument(
        "--hide-leaves", action="store_true", default=False,
        help="Diagnostic: exclude leaf objects from the render, to measure how "
             "much of the mask fragmentation they cause. Not for building "
             "training data.",
    )
    parser.add_argument(
        "--wood-masks", action="store_true", default=False,
        help="Also write wood_masks/<tile>.png: every pixel of a tree mesh "
             "(trunk, branches and twigs; leaves and flowers are separate "
             "objects), 255 = wood, 0 = other mesh, 127 = HDRI backdrop "
             "(unknown: ignore it in the loss). For the thinning arm's wood segmentation "
             "model; the flower annotations are unchanged.",
    )
    parser.add_argument(
        "--dump-segmaps", action="store_true", default=False,
        help="Diagnostic: also write the raw per-tile instance segmap and its "
             "attribute map, before harmonisation, so the occluder behind a "
             "fragmented blossom can be identified by name offline. Costs "
             "~400KB per tile, so use it on a probe-sized render.",
    )
    parser.add_argument(
        "--scenario", default=None, choices=sorted(SCENARIOS),
        help="Which real camera domain to build for. Sets the mask convention "
             "and the sky pool together: 'zed' caps masks at 3 pieces with a "
             "20px speck floor under sunlit skies, 'basler' at 6 pieces with a "
             "10px floor under overcast ones. Both are measured from the "
             "respective hand labels. Without this the defaults are ZED's, "
             "which is wrong for a Basler evaluation. An explicit --lighting "
             "or --raw-masks still overrides what the scenario sets.",
    )
    parser.add_argument(
        "--lighting", default=None, choices=["diffuse", "sun", "mixed"],
        help="Which sky to light the renders with. 'diffuse' matches the "
             "overcast Basler mapping images, 'sun' the sunlit ZED pruning "
             "images, 'mixed' draws from both.",
    )
    parser.add_argument(
        "--pose-range", type=int, nargs=2, default=None, metavar=("START", "END"),
        help="Render only poses START..END-1 of --num-images. Every pose is "
             "still drawn -- camera, sky, exposure, tile choice -- so the "
             "random stream and the poses rendered are exactly those of a "
             "full run, and slices merged with merge_render_chunks.py equal "
             "one. Exists because the artist scene leaks host memory per pose "
             "and a 70-pose run segfaults or hangs at 80 GB before it ends.",
    )
    parser.add_argument(
        "--hdri-pool", default=None, choices=sorted(HDRI_POOLS),
        help="Measured HDRI pool to draw from, overriding the scenario's. A "
             "pool is a named selection with a recorded criterion, so naming "
             "it here keeps an earlier build reproducible when the criterion "
             "changes.",
    )
    parser.add_argument(
        "--material-dr", action="store_true", default=False,
        help="Domain randomisation of the petal material: every flower draws "
             "its own roughness, subsurface, transmission, specular and sheen "
             "from wide ranges (MATERIAL_DR), instead of the one fixed petal "
             "shader. Tests whether variation can stand in for realism.",
    )
    parser.add_argument(
        "--hdri", default=None,
        help="Fixed HDRI filename to use for all poses (default: random from pool).",
    )
    parser.add_argument(
        "--transparent-bg", action="store_true", default=False,
        help="Render with transparent sky (alpha=0 where HDRI is). For later "
             "compositing over real background patches.",
    )
    args, _ = parser.parse_known_args(script_args)

    if args.orchard:
        CONFIG["orchard_file"] = args.orchard
    if args.output:
        CONFIG["output_dir"] = args.output
    if args.num_images is not None:
        CONFIG["num_images"] = args.num_images
    CONFIG["orbit"] = args.orbit
    CONFIG["seed"] = args.seed
    CONFIG["scenario"] = args.scenario
    CONFIG["hide_leaves"] = args.hide_leaves
    CONFIG["dump_segmaps"] = args.dump_segmaps
    CONFIG["wood_masks"] = args.wood_masks
    if args.scenario:
        CONFIG.update(SCENARIOS[args.scenario])
    if args.lighting:
        CONFIG["lighting"] = args.lighting
        CONFIG.pop("hdri_pool", None)
    if args.hdri_pool:
        CONFIG["hdri_pool"] = args.hdri_pool
    if args.pose_range:
        CONFIG["pose_range"] = tuple(args.pose_range)
    if args.raw_masks:
        CONFIG["mask_close_frac"] = 0.0
        CONFIG["mask_min_satellite_px"] = 0
        CONFIG["max_mask_fragments"] = 0
        CONFIG["drop_border_instances"] = False
        CONFIG["min_instance_area_px"] = 12
    if args.exposure is not None:
        CONFIG["exposure_range"] = (args.exposure, args.exposure)
    if args.exposure_range is not None:
        CONFIG["exposure_range"] = tuple(args.exposure_range)
    if args.view_transform is not None:
        CONFIG["view_transform"] = args.view_transform
    if args.aim_height is not None:
        CONFIG["aim_height_range"] = tuple(args.aim_height)
    if args.full_resolution is not None:
        CONFIG["full_resolution"] = tuple(args.full_resolution)
    CONFIG["petal_tint"] = args.petal_tint
    CONFIG["petal_texture_atlas"] = args.petal_texture_atlas
    CONFIG["bark_library"] = args.bark_library
    CONFIG["leaf_dr"] = args.leaf_dr
    CONFIG["sky_blowout"] = args.sky_blowout
    CONFIG["material_dr"] = args.material_dr
    CONFIG["sepal_label"] = args.sepal_label
    CONFIG["receptacle_label"] = args.receptacle_label
    if args.receptacle_label == "occluding" and args.sepal_label != "occluding":
        parser.error("--receptacle-label occluding needs --sepal-label occluding")
    CONFIG["fixed_hdri"] = args.hdri
    CONFIG["transparent_bg"] = args.transparent_bg


_parse_args()


def init_blenderproc():
    """Initialize BlenderProc and load the orchard blend file."""
    bproc.init()

    orchard_path = Path(CONFIG["orchard_file"])
    if not orchard_path.exists():
        raise FileNotFoundError(
            f"Orchard file not found: {orchard_path}\n"
            f"Please run generate_orchard.py first!",
        )

    print(f"Loading orchard: {orchard_path}")
    bproc.loader.load_blend(str(orchard_path))

    import bpy
    # Force evaluation of all matrix_world transformations after load.
    bpy.context.view_layer.update()

    if CONFIG.get("hide_leaves"):
        # Diagnostic only. Rendered blossoms arrive in several pieces far more
        # often than hand-labelled ones -- 55-63% single-piece against Basler's
        # 83%, 63-74% against ZED's 95.5% -- and that gap did not move when
        # flower count was cut 2.8x, which rules out flower-on-flower
        # occlusion. Hiding the leaves separates the two remaining candidates:
        # if fragmentation collapses toward the real figure the leaves are
        # responsible, and if it barely moves the cause is the branches or the
        # blossom's own five-petal shape, whose unoccluded solidity is only
        # 0.70.
        hidden = 0
        for obj in bpy.context.scene.objects:
            if obj.name.lower().startswith("leaves"):
                obj.hide_render = True
                hidden += 1
        print(f"  Diagnostic: hid {hidden} leaf objects from rendering")

    print("✓ BlenderProc initialized")
    print(f"✓ Orchard loaded: {orchard_path}")


def setup_rendering():
    """Configure rendering for tiled output at full virtual resolution."""
    bproc.renderer.set_render_devices(use_only_cpu=False)

    if CONFIG["render_engine"] == "CYCLES":
        bproc.renderer.set_max_amount_of_samples(CONFIG["samples"])
        if CONFIG["use_denoising"]:
            bproc.renderer.set_denoiser("OPTIX")
        else:
            bproc.renderer.set_denoiser(None)

    # Must match full_resolution so render borders crop at the right pixel scale.
    full_width, full_height = CONFIG["full_resolution"]
    bproc.camera.set_resolution(full_width, full_height)
    if CONFIG.get("camera_K"):
        bproc.camera.set_intrinsics_from_K_matrix(np.array(CONFIG["camera_K"]), full_width, full_height)

    import bpy
    for cam in bpy.data.cameras:
        cam.clip_start = 100.0    # 10cm
        cam.clip_end = 50000.0    # 50m

    # Transparent film: sky (HDRI) is rendered with alpha=0. Lighting from the
    # HDRI still drives shading, but the visible "world" can be composited over
    # a real-image background later.
    if CONFIG.get("transparent_bg"):
        bpy.context.scene.render.film_transparent = True
        bpy.context.scene.render.image_settings.color_mode = "RGBA"
        print("  ✓ Transparent background enabled (RGBA output)")

    print(f"✓ Rendering configured: {CONFIG['render_engine']}")
    print(f"  Full virtual resolution: {full_width}x{full_height}")
    print(f"  Tile size: {CONFIG['tile_size']}x{CONFIG['tile_size']}")
    print(f"  Samples: {CONFIG['samples']}")
    print(
        f"  Scenario: {CONFIG.get('scenario') or 'none (defaults)'}"
        f" | masks <= {CONFIG['max_mask_fragments']} pieces,"
        f" specks >= {CONFIG['mask_min_satellite_px']}px,"
        f" sky {CONFIG['lighting']}",
    )


# Mean luminance of each probe's upper hemisphere, measured once. These span
# 0.050 to 0.184 -- a 3.7x range -- because a sky with a sun concentrates its
# energy in a disc a few pixels across and carries less ambient than an evenly
# bright overcast one. Rendering them all at one exposure therefore under- or
# over-exposes most of them: the sun pool came out at mean L 62 where the
# diffuse pool sat at 140. Scaling world strength to equalise ambient is what
# lets a single exposure serve both, and it preserves each sun's intensity
# *relative* to its own sky, which is what actually clips highlights.
HDRI_SKY_MEAN = {
    "je_gray_02_4k.exr": 0.0499, "stream_4k.exr": 0.0511,
    "wildflower_field_4k.exr": 0.0538, "hilly_terrain_01_4k.exr": 0.0564,
    "killesberg_park_4k.exr": 0.0669, "garden_nook_4k.exr": 0.0791,
    "farmland_overcast_4k.exr": 0.0837, "evening_meadow_4k.exr": 0.0856,
    "flower_hillside_4k.exr": 0.0857, "emmarentia_4k.exr": 0.0890,
    "bloem_field_sunrise_4k.exr": 0.0898, "horn-koppe_spring_4k.exr": 0.0905,
    "bryanston_park_sunrise_4k.exr": 0.1027, "dry_orchard_meadow_4k.exr": 0.1027,
    "meadow_2_4k.exr": 0.1036, "autumn_hill_view_4k.exr": 0.1074,
    "resting_place_4k.exr": 0.1159, "bloem_train_track_clear_4k.exr": 0.1159,
    "lakeside_4k.exr": 0.1172, "river_alcove_4k.exr": 0.1244,
    "charolettenbrunn_park_4k.exr": 0.1264, "sunflowers_4k.exr": 0.1315,
    "cloudy_netted_nursery_4k.exr": 0.1515, "alps_field_4k.exr": 0.1562,
    "dreifaltigkeitsberg_4k.exr": 0.1675, "sunny_rose_garden_4k.exr": 0.1841,
}
# Roughly the median of the pool, so most skies keep a strength near 1.0.
TARGET_SKY_MEAN = 0.105

# The table above was measured with classify_hdris.sky_stats, which takes the
# first half of Blender's pixel buffer -- and Blender stores images bottom row
# first, so that half is the ground, not the sky. It equalises ground
# brightness. For the skies it was built on that was serviceable, but the
# puresky probes have a bright synthetic ground (mean 0.22-0.54 against
# 0.02-0.18) and would come out at strength ~0.2, about 8x darker than the
# rest. The skies below are therefore normalised on the true upper hemisphere,
# with the target set to the median effective sky brightness the 'basler'
# pool reaches under the old rule (killesberg 1.70, flower_hillside 1.38,
# river_alcove 1.12, dreifaltigkeitsberg 0.77), so the exposure range still
# fits. The old entries are left as they are to keep earlier arms comparable.
HDRI_SKY_UPPER_MEAN = {
    "roof_garden_4k.exr": 1.603, "whipple_creek_gazebo_4k.exr": 1.622,
    "overcast_soil_puresky_4k.exr": 1.437, "mud_road_puresky_4k.exr": 0.563,
    "evening_road_01_puresky_4k.exr": 1.028, "lush_dirt_path_4k.exr": 1.185,
    "nature_reserve_forest_4k.exr": 1.204, "river_walk_1_4k.exr": 1.658,
    "monks_forest_4k.exr": 0.594,
}
TARGET_SKY_UPPER_MEAN = 1.25


def setup_hdri(hdri_filename):
    """Set up HDRI environment lighting."""
    hdri_path = Path(CONFIG["hdri_dir"]) / hdri_filename

    if not hdri_path.exists():
        print(f"  ⚠️  HDRI not found: {hdri_path}")
        return False

    strength = 1.0
    mean = HDRI_SKY_MEAN.get(hdri_filename)
    if hdri_filename in HDRI_SKY_UPPER_MEAN:
        strength = TARGET_SKY_UPPER_MEAN / HDRI_SKY_UPPER_MEAN[hdri_filename]
    elif mean:
        strength = TARGET_SKY_MEAN / mean
    bproc.world.set_world_background_hdr_img(str(hdri_path), strength=strength)
    print(f"  ✓ HDRI: {hdri_filename} (strength {strength:.2f})")
    return True


# Real Basler tiles carry about twice the clipped-white area of the renders
# (7.5 % against 4.0 % of pixels at min channel >= 250; 12 % against 5 % of
# tiles over a fifth clipped): an auto-exposed camera looking up into a
# bright sky blows it out. Multiplying only the camera-ray sky reproduces
# that without changing the light on the tree.
SKY_BLOWOUT = (3.0, 12.0)  # log-uniform factor on the camera-ray sky


def set_sky_blowout(factor):
    """Scale the world background as seen by camera rays only (1 = off)."""
    import bpy

    nodes = bpy.context.scene.world.node_tree.nodes
    links = bpy.context.scene.world.node_tree.links
    bg = next(n for n in nodes if n.type == "BACKGROUND")
    lp = nodes.get("SkyBlowoutPath") or nodes.new("ShaderNodeLightPath")
    lp.name = "SkyBlowoutPath"
    mul = nodes.get("SkyBlowoutScale") or nodes.new("ShaderNodeMath")
    mul.name = "SkyBlowoutScale"
    mul.operation = "MULTIPLY_ADD"  # is_camera * (s * (f - 1)) + s
    s = bg.inputs["Strength"].default_value
    mul.inputs[1].default_value = s * (factor - 1.0)
    mul.inputs[2].default_value = s
    if not mul.inputs[0].is_linked:
        links.new(lp.outputs["Is Camera Ray"], mul.inputs[0])
    if factor == 1.0:
        for link in list(bg.inputs["Strength"].links):
            links.remove(link)
    elif not bg.inputs["Strength"].is_linked:
        links.new(mul.outputs["Value"], bg.inputs["Strength"])


def get_camera_pose_realistic(
    tree_position: np.ndarray,
    pose_idx: int = 0,
    num_poses: int = 1,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Return a randomized camera pose facing the given tree position, and its aim height.

    Default: row-perpendicular placement (camera on negative-Y side with small
    lateral offset) — correct for multi-row orchards.
    With --orbit: stratified 360° azimuth — the full circle is divided into
    num_poses equal sectors and pose_idx selects which sector to sample from,
    guaranteeing even angular coverage.
    Distance and height always drawn from CONFIG ranges.
    """
    distance = random.uniform(*CONFIG["camera_distance_range"])
    height = random.uniform(*CONFIG["camera_height_range"])

    if CONFIG.get("orbit"):
        sector = 2 * math.pi / max(num_poses, 1)
        azimuth = random.uniform(pose_idx * sector, (pose_idx + 1) * sector)
        cam_x = tree_position[0] + distance * math.sin(azimuth)
        cam_y = tree_position[1] - distance * math.cos(azimuth)
    else:
        lateral_offset = random.uniform(-500.0, 500.0)
        cam_x = tree_position[0] + lateral_offset
        cam_y = tree_position[1] - distance

    cam_z = height
    location = np.array([cam_x, cam_y, cam_z])

    target_height = random.uniform(*CONFIG["aim_height_range"])
    target = np.array([tree_position[0], tree_position[1], target_height])

    forward = target - location
    forward = forward / np.linalg.norm(forward)

    angle_rad = math.radians(random.uniform(-3.0, 3.0))

    rotation_matrix = bproc.camera.rotation_from_forward_vec(forward)

    cos_a = math.cos(angle_rad)
    sin_a = math.sin(angle_rad)
    z_rotation = np.array([[cos_a, -sin_a, 0], [sin_a, cos_a, 0], [0, 0, 1]])
    rotation_matrix = z_rotation @ rotation_matrix

    return location, rotation_matrix, target_height


def get_wrist_pose(tree_position, flowers):
    """Wrist-camera pose: aim at a random blossom of this tree from the alley.

    The camera sits wrist_distance_range from the blossom, off the alley
    direction (-Y) by up to 40 degrees in azimuth and -20..+30 degrees in
    elevation, as the arm reaches in from the alley. Returns the same triple as
    get_camera_pose_realistic, with the blossom's height as the aim height.
    """
    import bpy  # noqa: F401  (matrix_world needs a live scene)

    # Placed blossoms only: the Flower_NNN library variants sit unrendered
    # near the origin.
    flowers = [f for f in flowers if f.name.startswith("Flower_C")]
    near = [f for f in flowers
            if abs(f.matrix_world.translation.x - tree_position[0]) < 1000.0
            and abs(f.matrix_world.translation.y - tree_position[1]) < 1000.0]
    target = np.array((random.choice(near or flowers)).matrix_world.translation)
    distance = random.uniform(*CONFIG["wrist_distance_range"])
    az = math.radians(random.uniform(-40.0, 40.0))
    el = math.radians(random.uniform(-20.0, 30.0))
    direction = np.array([math.sin(az) * math.cos(el), -math.cos(az) * math.cos(el), math.sin(el)])
    location = target + distance * direction
    rotation = bproc.camera.rotation_from_forward_vec(target - location)
    roll = math.radians(random.uniform(-15.0, 15.0))  # the wrist is not held level
    c, s_ = math.cos(roll), math.sin(roll)
    rotation = rotation @ np.array([[c, -s_, 0], [s_, c, 0], [0, 0, 1]])
    return location, rotation, float(target[2])


def get_trees_in_orchard():
    """Return all AppleTree mesh objects from the loaded scene."""
    import bpy

    trees = []
    for obj in bpy.data.objects:
        if "AppleTree_" in obj.name and obj.type == "MESH":
            trees.append(
                {
                    "object": obj,
                    "position": np.array(obj.location),
                    "name": obj.name,
                },
            )

    print(f"✓ Found {len(trees)} trees in orchard")
    return trees


def get_closest_row_flowers(camera_location, all_flowers, trees):
    """Return only flowers that belong to the tree row closest to the camera."""
    if not trees:
        return all_flowers

    rows = {}
    for tree in trees:
        # Round to nearest metre to group trees into rows.
        row_y = round(tree["position"][1] / 1000.0) * 1000.0
        if row_y not in rows:
            rows[row_y] = []
        rows[row_y].append(tree)

    camera_y = camera_location[1]
    closest_row_y = min(rows.keys(), key=lambda y: abs(y - camera_y))
    closest_tree_names = {tree["name"] for tree in rows[closest_row_y]}

    filtered = []
    for flower in all_flowers:
        # Walk the parent chain to find the owning tree.
        parent = flower.parent
        while parent:
            if parent.name in closest_tree_names:
                filtered.append(flower)
                break
            parent = parent.parent

    print(f"    Closest row at Y={closest_row_y:.1f}mm: {len(filtered)} flowers")
    return filtered


def project_flowers_to_screen(flowers, scene, camera):
    """Project flower world positions to pixel coordinates for the current view.

    Flowers are EMPTY objects; their screen position is the average of their
    child mesh positions.

    Returns:
        list of (flower, x_pixel, y_pixel, depth)
    """
    from bpy_extras.object_utils import world_to_camera_view
    from mathutils import Vector

    full_width, full_height = CONFIG["full_resolution"]

    projections = []
    behind_camera = 0
    out_of_bounds = 0

    for flower in flowers:
        if len(flower.children) > 0:
            child_positions = [
                child.matrix_world.translation
                for child in flower.children
                if child.type == "MESH"
            ]
            if child_positions:
                world_pos = sum(child_positions, Vector()) / len(child_positions)
            else:
                world_pos = flower.matrix_world.translation
        else:
            world_pos = flower.matrix_world.translation

        co_2d = world_to_camera_view(scene, camera, world_pos)

        if co_2d.z <= 0:
            behind_camera += 1
            continue

        pixel_x = co_2d.x * full_width
        pixel_y = (1 - co_2d.y) * full_height  # flip Y: image top = screen bottom

        if 0 <= pixel_x < full_width and 0 <= pixel_y < full_height:
            projections.append((flower, pixel_x, pixel_y, co_2d.z))
        else:
            out_of_bounds += 1

    if len(flowers) > 0 and len(projections) == 0:
        if DEBUG:
            print(
                f"      DEBUG: Projection failed - {behind_camera} behind camera, {out_of_bounds} out of bounds",
            )
        if len(flowers) > 0:
            sample = flowers[0]

            if len(sample.children) > 0:
                child_positions = []
                mesh_count = 0
                for child in sample.children:
                    if child.type == "MESH":
                        mesh_count += 1
                        pos = child.matrix_world.translation
                        child_positions.append(pos)
                        if mesh_count <= 3:
                            if DEBUG:
                                print(
                                    f"      DEBUG: Child {mesh_count} pos: ({pos.x:.1f}, {pos.y:.1f}, {pos.z:.1f})",
                                )

                if DEBUG:
                    print(
                        f"      DEBUG: Found {mesh_count} mesh children out of {len(sample.children)} total",
                    )

                if child_positions:
                    world_pos = sum(child_positions, Vector()) / len(child_positions)
                    if DEBUG:
                        print(
                            f"      DEBUG: Calculated average from {len(child_positions)} positions",
                        )
                else:
                    world_pos = sample.matrix_world.translation
                    if DEBUG:
                        print("      DEBUG: No mesh children, using parent position")
            else:
                world_pos = sample.matrix_world.translation
                if DEBUG:
                    print("      DEBUG: No children at all")

            co_2d = world_to_camera_view(scene, camera, world_pos)
            if DEBUG:
                print(
                    f"      DEBUG: Final flower world pos: ({world_pos.x:.1f}, {world_pos.y:.1f}, {world_pos.z:.1f})",
                )
                print(
                    f"      DEBUG: Sample flower screen coords: ({co_2d.x:.3f}, {co_2d.y:.3f}, z={co_2d.z:.3f})",
                )
                print(
                    f"      DEBUG: Camera position: ({camera.matrix_world.translation.x:.1f}, {camera.matrix_world.translation.y:.1f}, {camera.matrix_world.translation.z:.1f})",
                )

    return projections


def calculate_tiles():
    """Return all tile boundaries for the full virtual resolution image.

    Returns:
        list of (tile_x, tile_y, x_start, y_start, x_end, y_end)
    """
    full_width, full_height = CONFIG["full_resolution"]
    tile_size = CONFIG["tile_size"]
    overlap = CONFIG["tile_overlap"]

    stride = tile_size - overlap

    tiles = []
    tile_y = 0
    y = 0
    y_end = 0

    while y < full_height:
        tile_x = 0
        x = 0

        while x < full_width:
            x_end = min(x + tile_size, full_width)
            y_end = min(y + tile_size, full_height)

            tiles.append((tile_x, tile_y, x, y, x_end, y_end))

            x += stride
            tile_x += 1

            if x_end == full_width:
                break

        y += stride
        tile_y += 1

        if y_end == full_height:
            break

    return tiles


def get_tiles_containing_flowers(flowers, scene, camera):
    """Return tiles that contain at least one flower, plus a sampled set of empty tiles.

    Empty tiles are included up to CONFIG["empty_tile_ratio"] of the total:
        E = ratio * N / (1 - ratio)  where N is the number of flower tiles.

    Returns:
        list of (tile_x, tile_y, x_start, y_start, x_end, y_end, flowers_in_tile)
    """
    projections = project_flowers_to_screen(flowers, scene, camera)

    if not projections:
        if DEBUG:
            print(f"      DEBUG: No flowers projected to screen (checked {len(flowers)} flowers)")
        return []

    if DEBUG:
        print(f"      DEBUG: Projected {len(projections)} flowers to screen")
    if len(projections) > 0:
        sample = projections[0]
        if DEBUG:
            print(f"      DEBUG: Sample projection: x={sample[1]:.1f}, y={sample[2]:.1f}, depth={sample[3]:.2f}")

    tiles = calculate_tiles()
    if DEBUG:
        print(f"      DEBUG: Checking {len(tiles)} tiles")

    tiles_with_flowers = []
    empty_tiles = []

    for tile_x, tile_y, x_start, y_start, x_end, y_end in tiles:
        flowers_in_tile = [
            flower
            for flower, px, py, _ in projections
            if x_start <= px < x_end and y_start <= py < y_end
        ]

        if len(flowers_in_tile) >= CONFIG["min_flowers_per_tile"]:
            tiles_with_flowers.append(
                (tile_x, tile_y, x_start, y_start, x_end, y_end, flowers_in_tile),
            )
        else:
            empty_tiles.append(
                (tile_x, tile_y, x_start, y_start, x_end, y_end, []),
            )

    num_flower_tiles = len(tiles_with_flowers)
    target_ratio = CONFIG.get("empty_tile_ratio", 0.35)

    if num_flower_tiles > 0 and target_ratio > 0:
        num_empty_needed = int(target_ratio * num_flower_tiles / (1 - target_ratio))
        num_empty_to_add = min(num_empty_needed, len(empty_tiles))

        if num_empty_to_add > 0:
            selected_empty = random.sample(empty_tiles, num_empty_to_add)
            tiles_with_flowers.extend(selected_empty)

            actual_ratio = num_empty_to_add / (num_flower_tiles + num_empty_to_add)
            print(
                f"      Added {num_empty_to_add} empty tiles (target ratio: {target_ratio:.0%}, actual: {actual_ratio:.0%})",
            )

    return tiles_with_flowers


def setup_camera_for_tile(x_start, y_start, x_end, y_end):
    """Configure the render border so only the given tile region is rendered.

    The render border crops the full virtual resolution image to exactly the
    tile's pixel range, producing output identical to slicing the full render.
    """
    import bpy

    full_width, full_height = CONFIG["full_resolution"]

    border_min_x = x_start / full_width
    border_max_x = x_end / full_width
    border_min_y = 1.0 - (y_end / full_height)   # Blender Y is flipped
    border_max_y = 1.0 - (y_start / full_height)

    scene = bpy.context.scene
    scene.render.use_border = True
    scene.render.use_crop_to_border = True
    scene.render.border_min_x = border_min_x
    scene.render.border_max_x = border_max_x
    scene.render.border_min_y = border_min_y
    scene.render.border_max_y = border_max_y


def get_all_flowers():
    """Return all flower cluster empty objects from the scene."""
    import bpy

    flowers = []
    for obj in bpy.data.objects:
        # Match flower cluster empties by the "Flower_C##_X" naming convention.
        if (
            obj.name.startswith("Flower_")
            and obj.type == "EMPTY"
            and len(obj.children) > 0
        ):
            obj.hide_set(False)  # FBX imports may leave objects hidden
            obj.hide_render = False
            flowers.append(obj)

            for child in obj.children:
                child.hide_set(False)
                child.hide_render = False

    print(f"✓ Found {len(flowers)} flowers in scene")
    return flowers


def _petal_stage_group(obj):
    """'bud' or 'open', read off the petal material the flower was built with.

    Both flower libraries pick the petal material by stage -- heavy for a pink
    bud, light or white once it opens -- so the material name carries the stage
    through the join, which drops every other trace of it.
    """
    for slot in obj.material_slots:
        if slot.material and slot.material.name.startswith("FlowerPetal_heavy"):
            return "bud"
    return "open"


def apply_petal_tints(flower_map, path, seed):
    """Give every flower its own petal tint, drawn from a measured distribution.

    The draw is an offset in (u, v) = (log R/G, log B/G), which is what a
    per-channel albedo multiplier moves regardless of the light. It is written
    as the log RGB factor the petal material reads, normalised to unit
    luminance so the tint changes hue and saturation and leaves brightness to
    the exposure.
    """
    import json

    spec = json.load(open(path))
    rng = np.random.default_rng(None if seed is None else seed + 7919)
    written = {"bud": [], "open": []}
    for name, flower in flower_map.items():
        obj = flower.blender_obj
        group = _petal_stage_group(obj)
        components = spec[group]["components"]
        weights = np.array([c["weight"] for c in components], float)
        pick = components[rng.choice(len(components), p=weights / weights.sum())]
        du, dv = rng.multivariate_normal(pick["mean"], pick["cov"])
        factor = np.exp([du, 0.0, dv])
        luminance = float(factor @ np.array([0.2126, 0.7152, 0.0722]))
        obj["petal_tint_log"] = [float(x) for x in np.array([du, 0.0, dv]) - np.log(luminance)]
        written[group].append((du, dv))
    for group, draws in written.items():
        if draws:
            d = np.array(draws)
            print(f"  ✓ Petal tints [{group}]: {len(d)} flowers, du {d[:, 0].mean():+.3f} "
                  f"sd {d[:, 0].std():.3f}, dv {d[:, 1].mean():+.3f} sd {d[:, 1].std():.3f}")


def apply_real_petal_textures(flower_map, atlas_path, seed):
    """Give every flower's petals a patch of real petal as base colour.

    The atlas holds a grid of patches cut from real training frames. Each
    petal material's base colour is rewired to a UV lookup into that atlas,
    shifted to the cell named by the flower object's `realtex_cell`, so all
    petals of one flower share a patch and flowers differ. Lighting and the
    rest of the shader stay as they are; the tints are bypassed because the
    patches carry real colour already.
    """
    import json

    import bpy

    grid = json.load(open(str(atlas_path).rsplit(".", 1)[0] + ".json"))["grid"]
    image = bpy.data.images.load(str(atlas_path))
    for mat in bpy.data.materials:
        if not (mat.use_nodes and mat.name.startswith("FlowerPetal")):
            continue
        nodes, links = mat.node_tree.nodes, mat.node_tree.links
        for bsdf in [n for n in nodes if n.type == "BSDF_PRINCIPLED"]:
            x, y = bsdf.location
            uv = nodes.new("ShaderNodeTexCoord")
            uv.location = (x - 1000, y + 400)
            cell = nodes.new("ShaderNodeAttribute")
            cell.attribute_type = "OBJECT"
            cell.attribute_name = "realtex_cell"
            cell.location = (x - 1000, y + 200)
            mapping = nodes.new("ShaderNodeMapping")
            mapping.vector_type = "POINT"
            mapping.inputs["Scale"].default_value = (0.94 / grid, 0.94 / grid, 1.0)
            mapping.location = (x - 800, y + 400)
            links.new(uv.outputs["UV"], mapping.inputs["Vector"])
            links.new(cell.outputs["Vector"], mapping.inputs["Location"])
            tex = nodes.new("ShaderNodeTexImage")
            tex.image = image
            tex.extension = "EXTEND"
            tex.location = (x - 600, y + 400)
            links.new(mapping.outputs["Vector"], tex.inputs["Vector"])
            for link in list(bsdf.inputs["Base Color"].links):
                links.remove(link)
            links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    rng = np.random.default_rng(None if seed is None else seed + 15485863)
    # Each lookup spans 94% of a cell, inset 3% per side, so bilinear
    # filtering never reaches the neighbouring patch.
    inset = 0.03 / grid
    for flower in flower_map.values():
        i, j = rng.integers(grid, size=2)
        flower.blender_obj["realtex_cell"] = [i / grid + inset, j / grid + inset, 0.0]
    print(f"  ✓ Real petal textures: {len(flower_map)} flowers from a {grid}x{grid} atlas")


# Uniform ranges for --leaf-dr and the --bark-library jitter. Hue is the Hue/
# Saturation/Value node's input, where 0.5 leaves the hue alone and +-0.05 is
# +-18 degrees: yellow-green young leaves to blue-green older ones.
LEAF_DR = {"hue": (0.45, 0.55), "sat": (0.6, 1.3), "val": (0.6, 1.4), "rough": (0.7, 1.3)}
BARK_JITTER = {"hue": (0.47, 0.53), "sat": (0.7, 1.2), "val": (0.6, 1.4)}


class SceneMaterialDR:
    """Bark library and leaf randomisation, redrawn for every camera pose.

    Shared materials read per-object properties through OBJECT attribute
    nodes, so one material serves every tree and the variation lives on the
    objects. Draws come from their own generator seeded by (seed, pose), so
    they neither disturb the module `random` that picks camera poses and
    tiles nor change when a render is split into pose ranges.
    """

    def __init__(self, bark_library, leaf_dr, seed):
        import bpy

        self.seed = 0 if seed is None else seed
        self.trees = [o for o in bpy.data.objects if o.name.startswith("AppleTree_") and o.type == "MESH"]
        self.leaves = [o for o in bpy.data.objects if o.name.startswith("leaves") and o.type == "MESH"]
        self.barks = []
        if bark_library:
            beech = Path(__file__).resolve().parents[1] / "assets" / "beech_bark_thspcaes_4k"
            sets = [("beech", {"diffuse": beech / "Beech_Bark_thspcaes_4K_BaseColor.jpg",
                               "normal": beech / "Beech_Bark_thspcaes_4K_Normal.jpg",
                               "roughness": beech / "Beech_Bark_thspcaes_4K_Roughness.jpg",
                               "ao": beech / "Beech_Bark_thspcaes_4K_AO.jpg"})]
            for d in sorted(Path(bark_library).iterdir()):
                if (d / "diffuse.jpg").exists():
                    sets.append((d.name, {k: d / f"{k}.jpg" for k in ("diffuse", "normal", "roughness", "ao")}))
            self.barks = [self._bark_material(name, tex) for name, tex in sets]
            print(f"  ✓ Bark library: {', '.join(n for n, _ in sets)}")
        self.leaf_dr = leaf_dr
        if leaf_dr:
            self._rewire_leaf_material()
            print(f"  ✓ Leaf material DR: {len(self.leaves)} leaf objects, {LEAF_DR}")

    @staticmethod
    def _attr(nodes, name, loc):
        a = nodes.new("ShaderNodeAttribute")
        a.attribute_type = "OBJECT"
        a.attribute_name = name
        a.location = loc
        return a

    def _hsv(self, nodes, links, colour_socket, prefix, loc):
        """A Hue/Saturation/Value node on colour_socket driven by <prefix>_hue/_sat/_val."""
        hsv = nodes.new("ShaderNodeHueSaturation")
        hsv.location = loc
        links.new(colour_socket, hsv.inputs["Color"])
        for i, (k, sock) in enumerate((("hue", "Hue"), ("sat", "Saturation"), ("val", "Value"))):
            a = self._attr(nodes, f"{prefix}_{k}", (loc[0] - 250, loc[1] - 120 * i))
            links.new(a.outputs["Fac"], hsv.inputs[sock])
        return hsv.outputs["Color"]

    def _bark_material(self, name, tex):
        import bpy

        mat = bpy.data.materials.new(f"BarkDR_{name}")
        mat.use_nodes = True
        nodes, links = mat.node_tree.nodes, mat.node_tree.links
        nodes.clear()
        out = nodes.new("ShaderNodeOutputMaterial")
        bsdf = nodes.new("ShaderNodeBsdfPrincipled")
        links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
        coord = nodes.new("ShaderNodeTexCoord")
        mapping = nodes.new("ShaderNodeMapping")
        mapping.inputs["Scale"].default_value = (4.0, 1.0, 1.0)  # as the beech bark material
        links.new(coord.outputs["UV"], mapping.inputs["Vector"])

        def image(key, colour):
            t = nodes.new("ShaderNodeTexImage")
            t.image = bpy.data.images.load(str(tex[key]), check_existing=True)
            t.image.colorspace_settings.name = "sRGB" if colour else "Non-Color"
            links.new(mapping.outputs["Vector"], t.inputs["Vector"])
            return t

        base = image("diffuse", True)
        ao = image("ao", False)
        mix = nodes.new("ShaderNodeMix")
        mix.data_type = "RGBA"
        mix.blend_type = "MULTIPLY"
        mix.inputs["Factor"].default_value = 0.5
        links.new(base.outputs["Color"], mix.inputs["A"])
        links.new(ao.outputs["Color"], mix.inputs["B"])
        links.new(self._hsv(nodes, links, mix.outputs["Result"], "bark", (-200, 300)), bsdf.inputs["Base Color"])
        links.new(image("roughness", False).outputs["Color"], bsdf.inputs["Roughness"])
        nmap = nodes.new("ShaderNodeNormalMap")
        links.new(image("normal", False).outputs["Color"], nmap.inputs["Color"])
        links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])
        return mat

    def _rewire_leaf_material(self):
        import bpy

        mat = bpy.data.materials.get("AppleLeaf_Material")
        if mat is None:
            return
        nodes, links = mat.node_tree.nodes, mat.node_tree.links
        bsdf = next(n for n in nodes if n.type == "BSDF_PRINCIPLED")
        translucent = next((n for n in nodes if n.type == "BSDF_TRANSLUCENT"), None)
        for target, loc in ((bsdf.inputs["Base Color"], (-150, 500)),
                            (translucent.inputs["Color"] if translucent else None, (-150, -500))):
            if target is None or not target.links:
                continue
            src = target.links[0].from_socket
            links.remove(target.links[0])
            links.new(self._hsv(nodes, links, src, "leaf", loc), target)
        rough = bsdf.inputs["Roughness"]
        if rough.links:
            src = rough.links[0].from_socket
            links.remove(rough.links[0])
            mul = nodes.new("ShaderNodeMath")
            mul.operation = "MULTIPLY"
            mul.use_clamp = True
            links.new(src, mul.inputs[0])
            links.new(self._attr(nodes, "leaf_rough", (-400, -150)).outputs["Fac"], mul.inputs[1])
            links.new(mul.outputs["Value"], rough)

    def draw(self, pose_idx):
        rng = np.random.default_rng([self.seed, pose_idx, 7919])
        for tree in self.trees:
            if self.barks:
                tree.material_slots[0].material = self.barks[rng.integers(len(self.barks))]
            for k, (lo, hi) in BARK_JITTER.items():
                tree[f"bark_{k}"] = float(rng.uniform(lo, hi))
        # The trees carry the leaf material in a second slot too; an unset
        # property reads as 0 (black), so they get the leaf draw as well.
        for leaf in self.leaves + self.trees:
            for k, (lo, hi) in LEAF_DR.items():
                leaf[f"leaf_{k}"] = float(rng.uniform(lo, hi)) if self.leaf_dr else (0.5 if k == "hue" else 1.0)


# Ranges each flower's petal shader draws from under --material-dr, uniform.
# The fixed petal shader sits at roughness from its texture, specular 0.5 and
# no subsurface, transmission or sheen; these span well past it both ways.
MATERIAL_DR = {
    "Roughness": (0.25, 1.0),
    "Subsurface Weight": (0.0, 0.6),
    "Transmission Weight": (0.0, 0.5),
    "Specular IOR Level": (0.05, 0.7),
    "Sheen Weight": (0.0, 0.6),
}


def randomize_petal_materials(flower_map, seed):
    """Drive the petal BSDF inputs in MATERIAL_DR from per-flower properties.

    The orchard .blend carries the petal materials already built, so each one
    is rewired here: every input listed gets an OBJECT attribute node reading
    `dr_<input>` off the joined flower object, which replaces whatever drove it.
    Each flower then gets its own draw. The materials are shared, so the
    rewiring happens once and the variation comes from the objects.
    """
    import bpy

    def prop(name):
        return "dr_" + name.lower().replace(" ", "_")

    for mat in bpy.data.materials:
        if not (mat.use_nodes and mat.name.startswith("FlowerPetal")):
            continue
        nodes, links = mat.node_tree.nodes, mat.node_tree.links
        for bsdf in [n for n in nodes if n.type == "BSDF_PRINCIPLED"]:
            for i, name in enumerate(MATERIAL_DR):
                socket = bsdf.inputs.get(name)
                if socket is None:
                    continue
                for link in list(socket.links):
                    links.remove(link)
                attribute = nodes.new("ShaderNodeAttribute")
                attribute.attribute_type = "OBJECT"
                attribute.attribute_name = prop(name)
                attribute.location = (bsdf.location[0] - 400, bsdf.location[1] - 120 * i)
                links.new(attribute.outputs["Fac"], socket)
    rng = np.random.default_rng(None if seed is None else seed + 104729)
    for flower in flower_map.values():
        for name, (lo, hi) in MATERIAL_DR.items():
            flower.blender_obj[prop(name)] = float(rng.uniform(lo, hi))
    print(f"  ✓ Petal material DR: {len(flower_map)} flowers, {', '.join(MATERIAL_DR)}")


# Joined sepal objects, one per flower, when sepals are labelled only where
# they occlude their own petals. They are background in every segmap and are
# hidden for the second segmentation pass that finds what lies behind them.
SEPAL_OBJECTS = []


def _join_parts(parts, join_scene, merged_away):
    """Join mesh parts into the first one, inside `join_scene`.

    The parts merged into the first stay linked to the main scene, so they are
    appended to `merged_away` for the caller to remove.
    """
    import bpy
    first = parts[0]
    if len(parts) > 1:
        for part in parts:
            join_scene.collection.objects.link(part)
        with bpy.context.temp_override(
            scene=join_scene, view_layer=join_scene.view_layers[0],
            object=first, active_object=first,
            selected_objects=parts, selected_editable_objects=parts,
        ):
            bpy.ops.object.join()
        join_scene.collection.objects.unlink(first)
        merged_away.extend(parts[1:])
    return bproc.types.MeshObject(first)


def _join_sepals(flower_empty, join_scene, merged_away):
    """Join one flower's sepals into a single background object of their own.

    Under --receptacle-label occluding the receptacle joins them, after the
    sepals so the joined object keeps a sepal's name, which is what the
    occluding-pixel pass keys on.
    """
    sepals = [
        child for child in flower_empty.children
        if child.type == "MESH" and "_Sepal" in child.name
    ]
    if sepals and CONFIG.get("receptacle_label") == "occluding":
        sepals += [
            child for child in flower_empty.children
            if child.type == "MESH" and "_Receptacle" in child.name
        ]
    if not sepals:
        return
    first = _join_parts(sepals, join_scene, merged_away)
    first.set_cp("category_id", 0)
    first.set_cp("flower_name", flower_empty.name)
    SEPAL_OBJECTS.append(first.blender_obj)


def _label_occluding_sepals(all_data, start, tiles):
    """Give each flower the sepal pixels that lie in front of its own petals.

    The real masks were traced round the petals: a sepal is inside the outline
    where it crosses in front of a petal, and outside it where its tip sticks
    out past the petals or hangs below the flower. Which of the two a visible
    sepal pixel is depends on what is behind it, which one render cannot say.
    So the pose's tiles are rendered again with every sepal hidden, at one
    sample since only the index pass is read, and a sepal pixel joins its
    flower's mask exactly where that second pass shows the same flower there.
    Sepals in front of another flower stay unlabelled, as they would be by
    hand.

    Hiding and showing the sepals forces a scene sync, so this runs once per
    pose over all of its tiles rather than once per tile.
    """
    import bpy

    for obj in SEPAL_OBJECTS:
        obj.hide_render = True
    bproc.renderer.set_max_amount_of_samples(1)
    bproc.renderer.set_denoiser(None)
    failed = 0
    moved = 0
    try:
        for offset, (x_start, y_start, x_end, y_end) in enumerate(tiles):
            setup_camera_for_tile(x_start, y_start, x_end, y_end)
            try:
                behind = bproc.renderer.render()
            except ValueError:
                failed += 1
                continue
            moved += _merge_sepal_pixels(
                all_data, start + offset,
                behind["instance_segmaps"][0], behind["instance_attribute_maps"][0],
            )
    finally:
        for obj in SEPAL_OBJECTS:
            obj.hide_render = False
        bproc.renderer.set_max_amount_of_samples(CONFIG["samples"])
        bproc.renderer.set_denoiser("OPTIX" if CONFIG["use_denoising"] else None)
        bpy.context.view_layer.update()
    return moved, failed


def _merge_sepal_pixels(all_data, index, behind_map, behind_attributes):
    """Reassign one tile's occluding sepal pixels to their flower's instance."""
    instance_map = all_data["instance_segmaps"][index]
    category_map = all_data["category_id_segmaps"][index]
    attributes = all_data["instance_attribute_maps"][index]

    body = {
        a["flower_name"]: a for a in attributes
        if a.get("flower_name") and "_Sepal" not in a["name"]
    }
    sepals = [
        a for a in attributes
        if "_Sepal" in a["name"] and a.get("flower_name") in body
    ]
    if not sepals:
        return 0

    codes = {name: i + 1 for i, name in enumerate(body)}
    lookup = np.zeros(int(behind_map.max()) + 1, dtype=np.int32)
    for a in behind_attributes:
        if a.get("flower_name") in codes and "_Sepal" not in a["name"]:
            lookup[a["idx"]] = codes[a["flower_name"]]
    behind_flower = lookup[behind_map]

    moved = 0
    for sepal in sepals:
        owner = body[sepal["flower_name"]]
        pixels = (instance_map == sepal["idx"]) & (behind_flower == codes[sepal["flower_name"]])
        count = int(pixels.sum())
        if count:
            instance_map[pixels] = owner["idx"]
            category_map[pixels] = owner["category_id"]
            moved += count
    return moved


def join_all_flower_petals():
    """Join each flower's petal meshes into a single mesh for segmentation.

    Must be called once before any rendering.  After joining, each flower is a
    single BlenderProc MeshObject so it gets one instance ID in the segmap.

    Returns:
        dict: Maps flower empty name to the joined BlenderProc MeshObject.
    """
    import bpy

    flower_map = {}  # flower_empty.name -> joined MeshObject

    # Placed flowers are named Flower_C<cluster>_<K|S>...; the Flower_NNN
    # empties in the FlowerVariants collection are the library each placement
    # was copied from. That collection is excluded from the view layer so the
    # variants never render, but joining them anyway would put unrenderable
    # objects in flower_map and let a variant name leak into the annotations.
    flower_empties = [
        obj
        for obj in bpy.data.objects
        if obj.name.startswith("Flower_C") and obj.type == "EMPTY"
    ]

    print(f"\n  Joining petals for {len(flower_empties)} flowers...")

    # Joining in the main scene costs ~1.4 s per flower on the procedural
    # orchard and far more on the 5 GB artist one, because the operator
    # rebuilds the whole scene's dependency graph each time. Joining in a
    # scene that holds only the parts being joined takes milliseconds; that
    # leaves the merged-away parts behind in the main scene, so they are
    # collected and removed in one batch at the end.
    join_scene = bpy.data.scenes.new("join_tmp")
    merged_away = []

    for flower_empty in flower_empties:
        # Everything except the pedicel (flower stem) is included in the mask:
        # petals, sepals, receptacle, stamens. This matches the real-image
        # convention where only the visible flower head is labelled (not the
        # connecting stem to the branch). Object names follow the pattern
        # "Flower_NNN_<Part>[_idx]".
        separate_sepals = CONFIG.get("sepal_label") == "occluding"
        keep_receptacle = CONFIG.get("receptacle_label", "flower") == "flower"
        petal_meshes = [
            child for child in flower_empty.children
            if child.type == "MESH" and "_Pedicel" not in child.name
            and not (separate_sepals and "_Sepal" in child.name)
            and (keep_receptacle or "_Receptacle" not in child.name)
        ]
        if separate_sepals:
            _join_sepals(flower_empty, join_scene, merged_away)

        if not petal_meshes:
            continue

        first_petal = _join_parts(petal_meshes, join_scene, merged_away)

        # Start as background (category_id=0); updated per camera pose.
        first_petal.set_cp("category_id", 0)
        first_petal.set_cp("flower_name", flower_empty.name)

        # Carried into the attribute maps so the saved dataset can say which
        # instances are buds; the colour fit needs the render's own stage
        # groups, and grouping render instances by size the way the real ones
        # must be grouped puts the large render buds among the open flowers.
        first_petal.set_cp("petal_group", _petal_stage_group(first_petal.blender_obj))
        flower_map[flower_empty.name] = first_petal

    bpy.data.batch_remove(merged_away)
    bpy.data.scenes.remove(join_scene)
    print(f"  ✓ Joined petals for {len(flower_map)} flowers")
    return flower_map


def set_flowers_to_annotate(flower_empties_to_annotate, flower_map):
    """Mark the given flowers as category_id=1; reset all others to 0."""
    for flower_mesh in flower_map.values():
        flower_mesh.set_cp("category_id", 0)

    annotated_count = 0
    for flower_empty in flower_empties_to_annotate:
        if flower_empty.name in flower_map:
            flower_map[flower_empty.name].set_cp("category_id", 1)
            annotated_count += 1

    return annotated_count


def _disk(radius):
    """Boolean disk structuring element of the given pixel radius."""
    import numpy as np

    span = np.arange(-radius, radius + 1)
    y, x = np.meshgrid(span, span, indexing="ij")
    return (x * x + y * y) <= radius * radius


def _reshape_mask(mask, close_frac, radius_limits, min_satellite_px):
    """Turn a pixel-exact render mask into the shape a human would have drawn.

    The renderer reports exactly the pixels of the blossom that reached the
    camera, so a flower seen through foliage comes back as several crescents
    with leaf-shaped bites out of it. Three operations close the gap to the
    hand-drawn convention, in order:

    1. A small morphological closing. The radius scales with sqrt(area)
       because "narrow enough to ignore" is relative to how big the blossom
       looks, and it is capped at 2 px: an apple blossom is genuinely a
       five-pointed star (solidity 0.70 measured on our own unoccluded
       renders), and the real labels are not rounder than the flower for any
       reason the mask logic should imitate. Larger radii were tested and
       reach far enough sideways to merge a mask with the blossom next to it.
    2. Interior holes are filled. A twig crossing the middle of a flower
       leaves a hole no annotator would have drawn around.
    3. Satellite pieces below an absolute pixel count are dropped -- slivers
       seen through a leaf gap. See the config note on why this is absolute.

    What this deliberately does NOT do is bridge a blossom that a branch has
    genuinely cut in two. It was tried: the justification was that real masks
    average 0.92 solidity and so must be drawn over occluders. That inference
    was wrong. Our own unoccluded buds measure 0.89 and open flowers 0.70, so
    the real figure is explained by that set being bud-heavy and only lightly
    occluded (7 flowers per megapixel against 27 here), with no drawing-over
    involved. The direct check agrees: of 331 real instances exactly one was
    left split with its largest piece under half the mask, so when a human met
    a flower cut in two, they labelled it cut in two. Masks that stay split
    are left split; the tile filter removes the ones that shatter.
    """
    import numpy as np
    from scipy import ndimage

    area = int(mask.sum())
    if area == 0:
        return mask

    low, high = radius_limits
    radius = int(np.clip(round(close_frac * np.sqrt(area)), low, high))
    reshaped = ndimage.binary_closing(mask, _disk(radius)) if radius >= 1 else mask.copy()
    reshaped = ndimage.binary_fill_holes(reshaped)

    return _drop_satellites(reshaped, min_satellite_px)


def _drop_satellites(mask, min_px):
    """Remove disconnected pieces smaller than `min_px`, keeping the largest."""
    import numpy as np
    from scipy import ndimage

    if min_px <= 0:
        return mask
    labels, count = ndimage.label(mask)
    if count <= 1:
        return mask
    sizes = ndimage.sum(mask, labels, range(1, count + 1))
    biggest = 1 + int(np.argmax(sizes))
    out = mask.copy()
    for piece, size in enumerate(sizes, start=1):
        if piece != biggest and size < min_px:
            out[labels == piece] = False
    return out


def _count_fragments(mask, min_piece_px=4):
    """Number of disconnected pieces, ignoring single stray pixels."""
    import numpy as np
    from scipy import ndimage

    labels, count = ndimage.label(mask)
    if count == 0:
        return 0
    sizes = ndimage.sum(mask, labels, range(1, count + 1))
    return int((sizes >= min_piece_px).sum())


def _touches_border(mask):
    """True if the mask reaches any edge of the tile."""
    return bool(
        mask[0, :].any() or mask[-1, :].any() or mask[:, 0].any() or mask[:, -1].any(),
    )


def harmonize_annotations(data, config):
    """Bring the rendered instance masks in line with the real annotation convention.

    A detector trained on masks that mean something different from the ones it
    is scored against loses recall for reasons no amount of texture work will
    fix, so this is applied before the COCO writer ever sees the data. Four
    differences were measured between the rendered segmaps and the two
    hand-annotated sets (Basler 4608x5328 and ZED 1920x1200):

    * **Class name.** The writer names the category after the first object
      carrying that category_id, which is why the earlier datasets are all
      labelled `Flower_0NN_Pedicel.00N` while both real files say
      `appleflower`. Renaming makes the two label spaces identical so they can
      be mixed or swapped without a mapping.
    * **Tile strips.** Blossoms sliced by a tile boundary have a 90th-percentile
      elongation of 7.85 against 1.66 for the real data. No full-image
      annotation contains such a shape. Only the slivers go, though: a sliced
      piece of at least `min_border_area_px` is kept, because deleting it
      would leave flower pixels with no label over them in the very tile that
      shows them, and an unlabelled flower costs more than a strip-shaped
      mask.
    * **Specks.** Tiling and occlusion leave instances of a few dozen pixels
      that nobody labels by hand.
    * **Fragmentation.** Half the rendered masks arrive in several disconnected
      pieces; see `_reshape_mask`. Those that shatter into more pieces than the
      real labels ever show take their whole tile out of the dataset, rather
      than being repaired into a shape the renderer never saw. Dropping the
      tile is what makes this safe: deleting just the instance would leave a
      white, flower-shaped region with no annotation over it, and an
      unlabelled flower is worse for training than a ragged mask -- it teaches
      the RPN and the classifier to call a real blossom background, whereas a
      ragged mask only degrades the mask head on an instance still found.

    Both the segmaps and the attribute maps are updated in place. Demoting an
    instance to category_id 0 is what the writer reads as background, so its
    pixels do not need to be cleared.
    """
    import numpy as np

    segmaps = data["instance_segmaps"]
    attr_maps = data["instance_attribute_maps"]

    min_area = config["min_instance_area_px"]
    close_frac = config["mask_close_frac"]
    radius_limits = config["mask_close_radius_limits"]
    min_satellite = config["mask_min_satellite_px"]
    max_fragments = config["max_mask_fragments"]
    drop_border = config["drop_border_instances"]
    min_border_area = config.get("min_border_area_px", min_area)
    class_name = config["annotation_class_name"]

    kept = dropped_small = dropped_border = reshaped_count = 0
    shattered_frames = []

    for frame, (segmap, attrs) in enumerate(zip(segmaps, attr_maps)):
        segmap = np.asarray(segmap)
        segmaps[frame] = segmap

        flowers = [a for a in attrs if a.get("category_id") == 1]
        # Pixels owned by another annotated flower are off limits, so closing
        # one mask can never eat into its neighbour.
        owned = np.isin(segmap, [a["idx"] for a in flowers])

        for attr in flowers:
            mask = segmap == attr["idx"]
            if not mask.any():
                attr["category_id"] = 0
                dropped_small += 1
                continue

            # Border status is read before reshaping, off the rendered mask:
            # closing can only grow a mask, so a piece that reaches the edge
            # afterwards may never have been sliced.
            at_border = drop_border and _touches_border(mask)

            reshaped = _reshape_mask(mask, close_frac, radius_limits, min_satellite)
            gained = reshaped & ~owned
            lost = mask & ~reshaped
            if gained.any() or lost.any():
                segmap[gained] = attr["idx"]
                segmap[lost] = 0
                owned |= gained
                reshaped_count += 1
                mask = (segmap == attr["idx"])

            # The satellite filter inside _reshape_mask runs before ownership
            # is applied. A bridge that crosses a neighbouring flower is only
            # partly granted, which can leave a sliver in the final mask that
            # the filter never saw -- the first run of this produced a 10 px
            # piece under a 20 px threshold. Re-run it on what was actually
            # written, which is the mask the COCO file will carry.
            cleaned = _drop_satellites(mask, min_satellite)
            stripped = mask & ~cleaned
            if stripped.any():
                segmap[stripped] = 0
                mask = cleaned

            floor = min_border_area if at_border else min_area
            if mask.sum() < floor:
                attr["category_id"] = 0
                if at_border:
                    dropped_border += 1
                else:
                    dropped_small += 1
            else:
                attr["name"] = class_name
                kept += 1
                if max_fragments and _count_fragments(mask) > max_fragments:
                    shattered_frames.append(frame)

    dropped_shattered = 0
    if shattered_frames:
        dropped_shattered = _drop_frames(data, set(shattered_frames), class_name)
        kept -= dropped_shattered

    total = kept + dropped_small + dropped_border + dropped_shattered
    print(
        f"  Annotation harmonisation: kept {kept} of {total} instances "
        f"(dropped {dropped_border} tile-edge slivers under {min_border_area}px, "
        f"{dropped_small} under {min_area}px); reshaped {reshaped_count}; "
        f"class -> '{class_name}'",
    )
    if shattered_frames:
        print(
            f"  Dropped {len(set(shattered_frames))} tiles holding a mask in "
            f"more than {max_fragments} pieces, taking {dropped_shattered} "
            f"instances with them; {len(data['instance_segmaps'])} tiles remain",
        )
    return kept


def _drop_frames(data, frames, class_name):
    """Remove whole tiles from every parallel list in `data`.

    The lists are index-aligned -- colors[i] is the image that segmap[i]
    annotates -- so a frame has to leave all of them together or the COCO
    writer pairs an image with another tile's masks.
    """
    reference = len(data["instance_segmaps"])
    survivors = [i for i in range(reference) if i not in frames]

    lost = 0
    for frame in frames:
        lost += sum(
            1 for attr in data["instance_attribute_maps"][frame]
            if attr.get("category_id") == 1 and attr.get("name") == class_name
        )

    for key, value in data.items():
        if isinstance(value, list) and len(value) == reference:
            data[key] = [value[i] for i in survivors]

    return lost


def generate_dataset():
    """Run the full tiled dataset generation workflow."""
    print("\n" + "=" * 70)
    print("BLENDERPROC DATASET GENERATION")
    print("=" * 70)

    # Camera poses, which tiles get kept and the HDRI pick all come from the
    # module-level `random`, so seeding it here is what lets two orchards be
    # rendered from the same viewpoints. Without it an A/B between two versions
    # of the geometry compares two different samples of the canopy, and
    # differences of a few percent in the mask statistics mean nothing.
    seed = CONFIG.get("seed")
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)
        print(f"  Seeded camera poses / tile selection / HDRI with {seed}")
    print("Orchard-aware, occlusion-aware instance segmentation")
    print("=" * 70 + "\n")

    init_blenderproc()
    setup_rendering()

    trees = get_trees_in_orchard()
    all_flowers = get_all_flowers()

    flower_map = join_all_flower_petals()
    if CONFIG.get("petal_tint"):
        apply_petal_tints(flower_map, CONFIG["petal_tint"], CONFIG.get("seed"))
    if CONFIG.get("material_dr"):
        randomize_petal_materials(flower_map, CONFIG.get("seed"))
    if CONFIG.get("petal_texture_atlas"):
        apply_real_petal_textures(flower_map, CONFIG["petal_texture_atlas"], CONFIG.get("seed"))
    scene_dr = None
    if CONFIG.get("bark_library") or CONFIG.get("leaf_dr"):
        scene_dr = SceneMaterialDR(CONFIG.get("bark_library"), CONFIG.get("leaf_dr"), CONFIG.get("seed"))

    # Pick the sky pool that matches the domain being rendered for. The old
    # flat "hdri_files" list is kept as the fallback so an older config still
    # runs, but it mixes both conditions and matches neither camera.
    lighting = CONFIG.get("lighting", "mixed")
    pool = CONFIG.get("hdri_pool")
    if pool and not CONFIG.get("fixed_hdri"):
        # A measured pool overrides the lighting category, which only ever
        # described the light and said nothing about what the sky puts behind
        # the tree. An explicit --lighting still selects a category instead.
        hdri_files = HDRI_POOLS[pool]
    elif lighting == "diffuse":
        hdri_files = CONFIG["hdri_diffuse"]
    elif lighting == "sun":
        hdri_files = CONFIG["hdri_sun"] + CONFIG["hdri_hazy"]
    else:
        hdri_files = (
            CONFIG["hdri_diffuse"] + CONFIG["hdri_hazy"] + CONFIG["hdri_sun"]
        )
    source = f"measured '{pool}' pool" if pool and not CONFIG.get("fixed_hdri") else lighting
    print(f"  Lighting: {source} ({len(hdri_files)} skies)")

    # flower_name carries the placement -- Flower_C<cluster>_<K|S> -- which the
    # object name does not. A placed blossom's child meshes keep the names of
    # the library variant they were stamped from, so two unrelated flowers both
    # come through as Flower_036_Petal_*, and nothing in the attribute map says
    # which blossom a petal belongs to without this.
    bproc.renderer.enable_segmentation_output(
        map_by=["category_id", "instance", "name", "flower_name", "petal_group"],
        default_values={
            "category_id": 0,  # background
            "name": "background",
            "flower_name": "",
            "petal_group": "",
        },
    )

    if CONFIG["enable_distance"]:
        bproc.renderer.enable_distance_output(activate_antialiasing=True)

    print(f"\n[1/2] Generating {CONFIG['num_images']} camera poses and rendering tiles...")

    import bpy

    scene = bpy.context.scene
    camera = scene.camera

    all_data = {
        "colors": [],
        "distance": [] if CONFIG["enable_distance"] else None,
        "category_id_segmaps": [],
        "instance_segmaps": [],
        "instance_attribute_maps": [],
        "tile_metadata": [],
    }

    total_tiles_rendered = 0
    skipped_tiles = []

    for pose_idx in range(CONFIG["num_images"]):
        tree_idx = pose_idx % len(trees)
        tree = trees[tree_idx]

        if CONFIG.get("wrist_distance_range"):
            location, rotation, aim_height = get_wrist_pose(tree["position"], all_flowers)
        else:
            location, rotation, aim_height = get_camera_pose_realistic(
                tree["position"], pose_idx=pose_idx, num_poses=CONFIG["num_images"],
            )

        print(f"\n  Camera pose {pose_idx + 1}/{CONFIG['num_images']}:")
        print(
            f"    Tree {tree_idx} | "
            f"Dist: {np.linalg.norm(location - tree['position']) / 1000:.2f}m | "
            f"Height: {location[2] / 1000:.2f}m",
        )

        closest_row_flowers = get_closest_row_flowers(location, all_flowers, trees)

        hdri = CONFIG.get("fixed_hdri") or random.choice(hdri_files)
        scene.view_settings.view_transform = CONFIG["view_transform"]
        exposure = random.uniform(*CONFIG["exposure_range"])
        scene.view_settings.exposure = exposure
        setup_hdri(hdri)
        if CONFIG.get("sky_blowout"):
            r = np.random.default_rng([CONFIG.get("seed") or 0, pose_idx, 4243])
            f = float(np.exp(r.uniform(*np.log(SKY_BLOWOUT)))) if r.random() < CONFIG["sky_blowout"] else 1.0
            set_sky_blowout(f)
            print(f"  ✓ Sky blowout x{f:.1f}")
        if scene_dr is not None:
            scene_dr.draw(pose_idx)

        cam2world = bproc.math.build_transformation_mat(location, rotation)
        bproc.camera.add_camera_pose(cam2world)

        # add_camera_pose inserts a keyframe but doesn't move the active camera;
        # set matrix_world directly so world_to_camera_view projections are correct.
        from mathutils import Matrix
        camera.matrix_world = Matrix(cam2world)

        num_annotated = set_flowers_to_annotate(closest_row_flowers, flower_map)
        print(f"    Annotating {num_annotated} flowers from closest row")

        tiles_with_flowers = get_tiles_containing_flowers(
            closest_row_flowers, scene, camera,
        )

        print(f"    Found {len(tiles_with_flowers)} tiles containing flowers")

        if not tiles_with_flowers:
            print("    Warning: No tiles with flowers, skipping this pose")
            bproc.utility.reset_keyframes()
            continue

        pose_range = CONFIG.get("pose_range")
        if pose_range and not pose_range[0] <= pose_idx < pose_range[1]:
            print(f"    Outside --pose-range {pose_range[0]}-{pose_range[1]}, not rendered")
            bproc.utility.reset_keyframes()
            continue

        pose_start = len(all_data["instance_segmaps"])
        pose_tiles = []
        for tile_idx, (
            tile_x, tile_y, x_start, y_start, x_end, y_end, flowers_in_tile,
        ) in enumerate(tiles_with_flowers):
            setup_camera_for_tile(x_start, y_start, x_end, y_end)

            # BlenderProc's segmap post-processing fails on a tile holding no
            # annotated geometry -- segmentation_mapping tests
            # `obj.pass_index in object_ids` and raises
            #   ValueError: input operand has more dimensions than allowed by
            #   the axis remapping
            # when object_ids comes back the wrong shape. The empty tiles this
            # script injects on purpose are exactly that case, and they are
            # appended last, so the failure lands near the end of a pose: the
            # zed/procedural build died at pose 45 of 140 having rendered
            # ~1500 tiles. One lost tile out of thousands costs nothing next to
            # losing the build, so the tile is skipped and counted.
            try:
                tile_data = bproc.renderer.render()
            except ValueError as exc:
                skipped_tiles.append((pose_idx, tile_idx, str(exc)))
                print(f"      Skipped tile {tile_idx} of pose {pose_idx}: {exc}")
                continue

            if DEBUG:
                print(f"      DEBUG: Render output keys: {list(tile_data.keys())}")

            all_data["colors"].extend(tile_data["colors"])
            if CONFIG["enable_distance"]:
                all_data["distance"].extend(tile_data["distance"])
            all_data["category_id_segmaps"].extend(tile_data["category_id_segmaps"])
            all_data["instance_segmaps"].extend(tile_data["instance_segmaps"])
            all_data["instance_attribute_maps"].extend(tile_data["instance_attribute_maps"])
            pose_tiles.append((x_start, y_start, x_end, y_end))

            all_data["tile_metadata"].append(
                {
                    "pose_idx": pose_idx,
                    "tile_idx": tile_idx,
                    "tile_x": tile_x,
                    "tile_y": tile_y,
                    "x_start": x_start,
                    "y_start": y_start,
                    "x_end": x_end,
                    "y_end": y_end,
                    "num_flowers": len(flowers_in_tile),
                    # Which sky lit this tile and at what exposure. Both are
                    # drawn per pose, and without them a render can only be
                    # measured as a whole -- which is how an exposure
                    # calibrated on frame-wide clipping came to blow out every
                    # blossom: the frame-wide number was right and the number
                    # that mattered, clipping inside the masks, was 50x off.
                    # Recorded per tile so a single wide-range render yields an
                    # exposure response curve instead of one point on it.
                    "hdri": Path(str(hdri)).name,
                    "exposure": float(exposure),
                    # Recorded for the same reason, and it is the stronger of
                    # the two: where the camera points decides how much sky the
                    # background holds, and a wide --aim-height range over one
                    # render gives the response to it without a render apiece.
                    "aim_height": float(aim_height),
                },
            )

            total_tiles_rendered += 1

            if (tile_idx + 1) % 10 == 0 or tile_idx == len(tiles_with_flowers) - 1:
                print(f"      Rendered {tile_idx + 1}/{len(tiles_with_flowers)} tiles")

        if CONFIG.get("sepal_label") == "occluding" and pose_tiles and SEPAL_OBJECTS:
            moved, failed = _label_occluding_sepals(all_data, pose_start, pose_tiles)
            print(f"      Sepals: {moved} px in front of own petals labelled"
                  + (f", {failed} tiles without a second pass" if failed else ""))

        bproc.utility.reset_keyframes()

    scene.render.use_border = False

    print(f"\n  ✓ Rendered {total_tiles_rendered} tiles from {CONFIG['num_images']} camera poses")

    data = all_data

    if DEBUG:
        print("\n  Debug: Segmentation data:")
    if "cp_inst_id_segmaps" in data and len(data["cp_inst_id_segmaps"]) > 0:
        segmap = data["cp_inst_id_segmaps"][0]
        unique_ids = np.unique(segmap)
        print(f"    Unique flower instance IDs in segmap: {unique_ids[:20]}")
        print(f"    Total unique flower instances: {len(unique_ids)}")
    if "instance_attribute_maps" in data and len(data["instance_attribute_maps"]) > 0:
        attrs = data["instance_attribute_maps"][0]
        print(f"    Instance attribute map entries: {len(attrs)}")
        for i, attr in enumerate(attrs[:5]):
            print(f"      Instance {i}: {attr}")

    if total_tiles_rendered == 0:
        print("\n⚠️  WARNING: No tiles were rendered!")
        print("   This usually means flowers are not visible in the camera view.")
        print("   Exiting without saving.")
        return

    print("\n[2/2] Saving dataset with COCO annotations...")

    output_dir = Path(CONFIG["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    import json

    if CONFIG["enable_distance"] and data["distance"]:
        distance_dir = output_dir / "distance"
        distance_dir.mkdir(exist_ok=True)

        for i, distance in enumerate(data["distance"]):
            np.save(str(distance_dir / f"{i:06d}.npy"), distance)  # preserves float precision

            from PIL import Image

            distance_normalized = (distance - distance.min()) / (
                distance.max() - distance.min() + 1e-6
            )
            distance_normalized = (distance_normalized * 255).astype(np.uint8)
            Image.fromarray(distance_normalized).save(str(distance_dir / f"{i:06d}_vis.png"))

        print(f"  Saved {len(data['distance'])} distance images to {distance_dir}/")
        print("    - *.npy: raw distance values (actual distance from camera)")
        print("    - *_vis.png: normalized distance for visualization")

    if "instance_segmaps" in data:
        from PIL import Image

        segmap = data["instance_segmaps"][0]
        unique_ids = np.unique(segmap)
        height, width = segmap.shape

        colored_segmap = np.zeros((height, width, 3), dtype=np.uint8)
        np.random.seed(42)  # reproducible debug colors
        for idx in unique_ids:
            if idx == 0:
                colored_segmap[segmap == idx] = [0, 0, 0]
            else:
                colored_segmap[segmap == idx] = np.random.randint(0, 255, 3)

        Image.fromarray(colored_segmap).save(str(output_dir / "debug_segmap_colored.png"))
        print(f"  Saved colored segmentation map: {output_dir}/debug_segmap_colored.png")

        category_segmap = np.zeros((height, width, 3), dtype=np.uint8)
        attrs_dict = {attr["idx"]: attr for attr in data["instance_attribute_maps"][0]}
        for idx in unique_ids:
            if idx == 0:
                category_segmap[segmap == idx] = [0, 0, 0]
            elif idx in attrs_dict and attrs_dict[idx].get("category_id") == 1:
                category_segmap[segmap == idx] = [255, 100, 255]  # flowers = pink
            else:
                category_segmap[segmap == idx] = [100, 255, 100]  # other = green

        Image.fromarray(category_segmap).save(str(output_dir / "debug_segmap_by_category.png"))
        print(f"  Saved category segmentation map: {output_dir}/debug_segmap_by_category.png")

    if skipped_tiles:
        print(
            f"  {len(skipped_tiles)} tiles skipped on render errors "
            f"(poses {sorted({p for p, _, _ in skipped_tiles})})",
        )

    print(f"  Writing COCO annotations for {len(data['instance_segmaps'])} frames")
    if data["instance_attribute_maps"]:
        print(f"  Sample attrs: {data['instance_attribute_maps'][0][:3]}")

    if CONFIG.get("dump_segmaps"):
        # Dumped before harmonisation, and keeping every object rather than the
        # flowers alone: the whole point is to see what sits in the gap between
        # two pieces of one blossom's mask, and harmonisation has already
        # closed some of those gaps and renamed everything to 'appleflower'.
        segmap_dir = output_dir / "segmaps"
        segmap_dir.mkdir(parents=True, exist_ok=True)
        for idx, (segmap, attrs) in enumerate(
            zip(data["instance_segmaps"], data["instance_attribute_maps"]),
        ):
            np.savez_compressed(
                str(segmap_dir / f"{idx:06d}.npz"),
                segmap=segmap.astype(np.int32),
                attrs=json.dumps(attrs),
            )
        print(f"  Dumped {len(data['instance_segmaps'])} raw segmaps to {segmap_dir}/")

    harmonize_annotations(data, CONFIG)

    # Written after harmonisation, not before: dropping a shattered tile removes
    # it from every parallel list in `data`, including tile_metadata, and
    # build_ab_batch matches the two positionally to recover which pose each
    # tile came from. Saving the pre-drop list left 1520 records against 690
    # COCO images, which that script refuses outright.
    tile_metadata_path = output_dir / "tile_metadata.json"
    with open(tile_metadata_path, "w") as f:
        json.dump(
            {
                "scenario": CONFIG.get("scenario"),
                "mask_convention": {
                    "max_mask_fragments": CONFIG["max_mask_fragments"],
                    "mask_min_satellite_px": CONFIG["mask_min_satellite_px"],
                    "min_instance_area_px": CONFIG["min_instance_area_px"],
                    "min_border_area_px": CONFIG.get("min_border_area_px"),
                    "lighting": CONFIG["lighting"],
                },
                "full_resolution": CONFIG["full_resolution"],
                "tile_size": CONFIG["tile_size"],
                "tile_overlap": CONFIG["tile_overlap"],
                "tiles": all_data["tile_metadata"],
            },
            f,
            indent=2,
        )
    print(f"  Saved tile metadata: {tile_metadata_path} "
          f"({len(all_data['tile_metadata'])} tiles)")

    # The COCO writer keeps nothing but category and mask, so the stage group
    # of each flower instance goes alongside, keyed by tile and bbox -- the
    # writer derives its bbox from the same instance mask.
    petal_groups = []
    for frame, (segmap, attrs) in enumerate(
        zip(data["instance_segmaps"], data["instance_attribute_maps"]),
    ):
        for attr in attrs:
            if attr.get("category_id") != 1 or not attr.get("petal_group"):
                continue
            ys, xs = np.nonzero(segmap == attr["idx"])
            if len(xs) == 0:
                continue
            petal_groups.append({
                "frame": frame,
                "bbox": [int(xs.min()), int(ys.min()),
                         int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)],
                "area": int(len(xs)),
                "petal_group": attr["petal_group"],
            })
    with open(output_dir / "petal_groups.json", "w") as f:
        json.dump(petal_groups, f)

    # The tree mesh (AppleTree_*) is bark only -- leaves are their own objects
    # and flowers are separate too -- so wood is every pixel of that instance.
    # Written from the harmonised, index-aligned lists, so wood_masks/<i>.png
    # pairs with the COCO writer's images/<i>.png.
    if CONFIG.get("wood_masks"):
        from PIL import Image

        wood_dir = output_dir / "wood_masks"
        wood_dir.mkdir(exist_ok=True)
        wood_px = 0
        for frame, (segmap, attrs) in enumerate(
            zip(data["instance_segmaps"], data["instance_attribute_maps"]),
        ):
            ids = [a["idx"] for a in attrs if str(a.get("name", "")).startswith("AppleTree_")]
            wood = np.isin(segmap, ids)
            wood_px += int(wood.sum())
            # The HDRI backdrop holds photographed trees whose wood is not
            # labelled: mark every pixel no mesh covers as unknown (127).
            objects = [a["idx"] for a in attrs if a.get("idx", 0) != 0]
            out = np.where(wood, 255, np.where(np.isin(segmap, objects), 0, 127)).astype(np.uint8)
            Image.fromarray(out).save(str(wood_dir / f"{frame:06d}.png"))
        total_px = sum(m.size for m in data["instance_segmaps"]) or 1
        print(f"  Saved {len(data['instance_segmaps'])} wood masks to {wood_dir}/ "
              f"({100 * wood_px / total_px:.1f} % of pixels wood)")

    # bproc COCO writer requires frame_start/frame_end to match the data length.
    scene.frame_start = 0
    scene.frame_end = len(data["colors"])

    bproc.writer.write_coco_annotations(
        output_dir=str(output_dir),
        instance_segmaps=data["instance_segmaps"],
        instance_attribute_maps=data["instance_attribute_maps"],
        colors=data["colors"],
        color_file_format="PNG",
        mask_encoding_format="rle",
        append_to_existing_output=False,
    )

    print(f"  ✓ Saved {len(data['colors'])} RGB images via COCO writer")

    print(f"\n✓ Dataset generated: {output_dir}")
    print(f"  Camera poses: {CONFIG['num_images']}")
    print(f"  Tiles rendered: {total_tiles_rendered}")
    print(f"  Tile size: {CONFIG['tile_size']}x{CONFIG['tile_size']}")
    print(
        f"  Stride: {CONFIG['tile_size'] - CONFIG['tile_overlap']}px (overlap: {CONFIG['tile_overlap']}px)",
    )
    print(f"  Empty tile ratio: {CONFIG.get('empty_tile_ratio', 0.35):.0%}")
    print(f"  Full virtual resolution: {CONFIG['full_resolution'][0]}x{CONFIG['full_resolution'][1]}")
    print("  Format: COCO instance segmentation (tiled)")
    print("  Annotated: ONLY flowers in closest row (background rows visible but not annotated)")
    print("  Occlusion-aware: Yes (only visible flowers annotated)")
    print("  Outputs:")
    print("    - RGB tile images: images/")
    print("    - Distance maps: distance/ (*.npy for raw values, *_vis.png for visualization)")
    print("    - COCO annotations: coco_annotations.json")
    print("    - Tile metadata: tile_metadata.json (contains tile positions)")
    print("    - Debug segmentations: debug_segmap_*.png")
    print(
        f"\n  Note: Each tile appears as if cropped from the full {CONFIG['full_resolution'][0]}x{CONFIG['full_resolution'][1]} image",
    )
    print("=" * 70)


if __name__ == "__main__":
    generate_dataset()
