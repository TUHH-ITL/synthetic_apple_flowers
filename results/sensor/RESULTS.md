# Sensor profiling: the first change that moved real AP

Scored on the interior real tiles (the padded edge tiles excluded), procedural
arm, 8000 iterations, batch 8, lr 0.0025 -- identical to the baseline in every
respect but the pixels of the training tiles.

```
                        bbox AP   AP50    segm AP   AP50
basler procedural base    11.08   31.49     15.60   37.73
basler procedural sensor  10.46   31.92     16.46   38.32
basler artist base         5.81   20.32     12.49   30.74
basler artist sensor       6.45   22.14     13.90   34.71
zed procedural base       12.40   39.58     21.43   49.61
zed procedural sensor     12.55   43.58     23.54   54.42
zed artist base            4.23   18.34     16.35   43.25
zed artist sensor          4.87   19.81     17.68   45.87
```

All four arms improve on segmentation AP: +0.87, +1.41, +2.12, +1.33, mean
+1.43. Four out of four is what makes this an effect rather than a single
lucky run; no one of these gains would carry that weight alone.

The procedural arm still wins both domains under realistic pixels -- by 2.6
and 5.9 segm AP, 4.0 and 7.7 bbox AP -- so the mesh conclusion is not an
artefact of having compared the two arms on renders that looked nothing like
photographs, which was the obvious worry once pixel realism turned out to be
the operative variable.

Four earlier experiments moved real AP by nothing: quadrupling the training
data, correcting the mask convention per camera, growing the evaluation set
ninefold, and lengthening the schedule. All four matched label statistics. This
one matched images, and it is the first to move.

The asymmetry follows the fitted profiles. The ZED renders were already
radiometrically correct on the interior tiles, so its profile is essentially the
noise correction, 3.14 to 7.56. The Basler profile is mostly a 0.68x gain, which
flattens highlights the render had already blown rather than restoring them, and
Basler's two largest remaining gaps are not sensor gaps at all:

* its canopy is a month too late in the season -- real tiles are not green
  (mean red 131.6 against mean green 130.4, 7.2% of pixels green-dominant)
  while ours are (153.6 / 161.8, 38.6%);
* its tiles vary too little within a frame (sd 27 against the real 59), a
  4608x5328 frame spanning dark canopy interior and open sky where our 640px
  renders are uniform.

One run per arm, no seed repeats, and the ZED evaluation is 79 tiles holding
515 instances. The 4.8 AP50 is large but not seed-validated.


## What the leaf measurement says

The Basler canopy is a month too late in the season, and the vegetation
fraction says how much of that is leaves:

```
                          vegetation   mean_r   mean_g
leaves present (c25)           0.295    150.7    157.3
leaves hidden (same render)    0.133    151.8    150.0
BASLER real (interior)         0.072    131.6    130.4
```

Hiding every leaf object takes the green-dominant pixel fraction from 29.5% to
13.3%, and the green dominance itself away entirely -- mean green falls below
mean red, as in the real tiles. It does not reach the real 7.2%, so about 13
points of our green come from the bark and ground materials rather than from
foliage, and those are the next thing to look at if a bare canopy is not
enough.

This also made the orchard rebuild unnecessary. --hide-leaves on the existing
Basler orchard is a bare canopy reached without re-drawing the seeded random
stream, so leaves are the only variable that changes -- where a rebuild with
--leaves 0 1 shifted the draw and moved the flower counts with it (336/345
against 338/335).

## The measured sky pool: localisation moves, masks do not

Same procedural meshes, same 70 poses, same seed; the only change is that the
Basler scenario draws its skies from the four measured on background rather
than from the seventeen the classifier called `diffuse`. Scored on the same
120 interior real tiles.

```
                        bbox AP   AP50    segm AP   AP50
basler procedural base    11.08   31.49     15.60   37.73
basler procedural sensor  10.46   31.92     16.46   38.32
basler sky base           13.07   36.79     15.59   39.12
basler sky sensor         12.58   36.75     16.69   40.27
```

The pool buys 2.0 bbox AP and 5.3 bbox AP50 on its own, and the same again on
top of the sensor profile (+2.1 bbox over the profiled baseline). Segmentation
AP does not move at all: 15.59 against 15.60, and 16.69 against 16.46, the
latter well inside what a single run can produce. Both AP50s rise by 1.4 to
2.0.

Read together with the exposure finding in PETAL_EXPOSURE.md, that split is
what one would expect. A less green, correctly exposed background makes
blossoms easier to find and to put a box around -- which is what bbox AP and
AP50 measure. It does nothing for the quality of the mask, because the
blossoms themselves are still rendered as blown white blobs: 27% of their
pixels are at 255 against the real 0.6%, so there is no internal gradient for
a mask head to learn an edge from. Fixing the background cannot fix that, and
the numbers say so.

One caveat on the comparison: the sky arm's training split holds 1821 tiles
against the baseline's 1827, a 0.3% difference left unmatched. One run per
arm, no seed repeats.

I expected the sensor arm to lose ground here, on the grounds that the old
profile's 0.68x gain had been accidentally fixing petal exposure (it drove
in-mask clipping to 0.000) while the refitted gain of 1.005 gives that up. It
did not lose ground; it gained 0.23 segm AP, which is to say it did not move.
The exposure the old gain was correcting is a render-time quantity, and the
profile was only ever able to darken already-clipped pixels, not restore them.

## Portrait framing with the ratio-selected pool: a regression, from the background

Three arms on one render (`ds_basler_framed`): portrait 4608x5328 frame, the
`basler_sky` pool chosen on sky-band/ambient ratio, aim height 1900-2200 mm,
exposure solved per sky on background clipping. They differ only in what is
applied to the pixels afterwards. Same 56 training poses and seed as the sky
arm, 2147 training tiles against its 1821.

```
                        bbox AP   AP50   AP75     segm AP   AP50   AP75
basler sky base           13.07   36.79   5.90      15.59   39.12   9.65
basler sky sensor         12.58   36.75   5.42      16.69   40.27  12.07
basler framed base        11.80   31.48   6.71       8.89   25.83   4.19
basler framed optics      12.96   34.20   6.85       9.45   27.09   4.26
basler framed sensor      11.53   31.89   5.26      10.60   29.14   5.68
```

Boxes hold, masks halve, in all three. Ruled out: blossom scale (instance area
p50 778 px against real 710 and sky 757), mask shape (mask/bbox fill p50 0.532
against sky 0.519) and box/mask consistency. What changed is visible in a
tile sheet: the framed tiles are mostly flat, near-white sky with a few sparse
twigs, where the real tiles are dense canopy and the sky arm's backgrounds
varied. Blossoms silhouetted against blank sky teach plausible boxes and
shrunken masks -- the prediction overlays show the framed models' masks sitting
inside the petals where the sky arm's reach the edges.

The selection matched a frame-wide statistic, the background sky fraction by
tile row, and the per-tile content went wrong while it did. Framing itself is
untested in isolation: it changed together with the pool, the aim height and
the exposure solve.

## Fair artist-vs-procedural rerun: the artist library still loses on real

Every earlier artist arm rendered an orchard built before the petal-material
and sepal-angle fixes (`5c5da08`), and opened its full-bloom petals to 72
degrees where the procedural ones lie about flat, so none of them tested the
artist library as it stands. This pair (`results/fair_v3/`) rebuilds both
orchards from scratch (1 tree, 70 clusters, 500 variants, seed 42) and renders
both on the sky arm's recipe (landscape frame, `basler` pool, default aim and
exposure, 70 poses, seed 42), with three changes applied to both arms:

* artist variants drawn from three variation tiers (80 % mild, 10 % medium,
  10 % extreme shape-key spread) with full bloom opened to a flat saucer;
* a per-flower petal tint drawn from the real Basler petal colour, fitted per
  arm against that arm's own untinted render, open flowers and buds separately,
  and refined against a tinted render. Final petal colour in (log R/G, log B/G),
  large open instances: real +0.43 / -0.33, procedural +0.42 / -0.34, artist
  +0.44 / -0.35. Buds: real +1.06 / -0.31, procedural +1.22 / -0.13, artist
  +0.97 / -0.13 -- both left 0.18 too blue in v, where further albedo cuts
  stopped moving it;
* sepals labelled only where they lie in front of their own flower's petals,
  found by a second, sepal-hidden segmentation pass per pose. On a 2-pose
  check this drops sepal tips poking between petals and round buds: total mask
  area -2.6 %.

Training sets matched at 1830 tiles (artist 27556 instances, procedural 22210).

```
                        bbox AP   AP50   AP75     segm AP   AP50   AP75   val bbox/segm
basler sky base           13.07   36.79   5.90      15.59   39.12   9.65
fair procedural           12.04   34.34   5.09      17.12   41.43  12.52    43.4 / 52.0
fair artist                7.41   23.91   2.57      12.19   31.18   8.15    52.7 / 62.2
old scen procedural       11.08   31.49   4.57      15.60   37.73  11.09
old scen artist            5.81      -      -       12.49      -      -
```

The artist arm gained 1.6 bbox AP over its pre-fix version and nothing on
masks; the procedural arm gained 1.0 / 1.5. The gap is as wide as before, and
the pattern is the old one: the artist model is the better model on its own
synthetic validation set by ten points and the worse one on real tiles by
five. Whatever the artist flowers teach does not transfer; the comparison is
now fair on materials, opening angle, colour and mask convention, so it is
not any of those.

The fair procedural arm sets the best Basler segm AP so far, 17.12, mostly in
AP75 (12.52 against the sky arm's 9.65): tighter masks. It differs from the sky
arm in three ways at once -- fixed materials, tints, the sepal rule -- so
which of them moved it is not separated, and every number here is a single
seed.

Unchanged in both arms: buds are 35-40 % of rendered instances against about
12 % of the real ones.

The artist run first crashed at its first evaluation with CUDA OOM: detectron2
synchronises the default device during evaluation, which was cuda:0 and busy
with the procedural run. It was rerun under `CUDA_VISIBLE_DEVICES=1`.
