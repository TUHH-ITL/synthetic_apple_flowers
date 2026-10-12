# The clipping target was measured on the wrong pixels

The render exposure and the `Standard` view transform were both calibrated to
match the real tiles' *frame-wide* clipping, about 10% of pixels at luminance
250 or above. Both hit that number. Measured inside the annotated blossom
masks, where the detector's targets actually are, the two cameras turn out to
sit at opposite ends of the scale and our renders match neither:

```
                   petal_clip  bg_clip  petal_val  bg_val  petal_sat
BASLER real             0.006    0.100      165.6   141.3       86.9
bas syn old             0.310    0.085      215.3   164.6       48.0
bas syn old+sensor      0.000    0.000      179.3   136.0       50.8
bas syn sky             0.352    0.046      219.7   148.2       48.0
bas syn sky+sensor      0.267    0.042      215.3   143.1       51.3

ZED real                0.219    0.008      213.1   147.2       36.7
zed syn                 0.339    0.034      216.5   137.9       61.1
zed syn+sensor          0.213    0.022      218.4   144.5       59.1
```

`petal_clip` is the fraction of pixels inside the masks at luminance >= 250,
`bg_clip` the same outside every mask. Measured over 120 Basler and 79 ZED
interior tiles, 60 render tiles per build.

The two real cameras are mirror images, and physically they should be:

* **Basler** is overcast at full bloom. The sky is a bright uniform source, so
  a camera exposing for the canopy blows the background out -- 10% of
  background pixels, 45% at the 90th percentile of tiles, 89% at the worst --
  while the blossoms themselves hold detail at value 166 and clip on 0.6% of
  their pixels. Only 2 of 120 tiles have more than 5% of their petal pixels
  clipped.
* **ZED** is direct sun at pruning season. The background is correctly exposed
  at 0.8% clipped and the sunlit petals are gone: 22% of petal pixels at 255,
  and 65 of 79 tiles over the 5% mark.

Our Basler renders have it backwards. They clip the blossoms like the sunlit
ZED camera (0.31) and the background less than the real overcast one. The frame
as a whole still clips the right amount, which is why the earlier calibration
accepted it.

That this is not a labelling artefact is checked directly: if labellers had
simply avoided blown flowers, the blown pixels would still be there outside the
masks. In the Basler tiles the outside-mask clipping is 10.0% against the
in-mask 0.6%, so the blown pixels are real and they are sky, not flowers.

## Not fixable by choosing skies

Measured per sky over the 17-sky render, with tiles sampled at random within
each pose (taking them in order favours the top row of each frame, which is
sky-heavy, and inflates every clipping figure):

```
sky                                   veg  petal_clip  bg_clip  petal_val
killesberg_park                     0.136       0.310    0.115      238.2
river_alcove                        0.224       0.230    0.003      189.9
dreifaltigkeitsberg                 0.275       0.205    0.002      192.0
flower_hillside                     0.287       0.310    0.023      238.9
cloudy_netted_nursery               0.477       0.033    0.005      203.2
hilly_terrain_01                    0.465       0.614    0.268      248.9
BASLER real (interior)              0.072       0.006    0.100      165.6
```

Sixteen of the seventeen blow out between 11% and 64% of their petal pixels.
The exception, `cloudy_netted_nursery`, is the one genuinely overcast sky in
the pool, and it lands petal clipping at 0.033 by sitting the whole frame at
luminance 100 instead of 130 -- and it is the greenest sky of the seventeen, so
it fails the background test the pool was selected on. No sky in the pool
satisfies both.

This also re-measures the four skies the Basler pool was selected on. That
selection used a leafless render and took tiles in order; with leaves present
and tiles sampled at random the absolute vegetation numbers are all higher and
two of the four (`dreifaltigkeitsberg`, `flower_hillside`) are no longer among
the lowest four. The ranking that drove the choice broadly holds and the pool
does cut vegetation at the render level, 0.426 to 0.202, but the per-sky
numbers quoted in that commit belong to the leafless render, not to this one.

## Why a gain cannot do it, and what can

The real Basler frames sit at luminance 130 at the median with their blossoms
at 166: a ratio of 1.7 in light-linear terms. Our renders sit at 141 and 220, a
ratio of 2.7. A gain moves both together, so landing the median leaves the
flowers 50% too bright and landing the flowers takes the frame down with them.
This is the same residual the sensor profile reported as "the real tiles are
darker on average *and* blow out more often" -- it is one effect, not two, and
it is a missing highlight shoulder.

`scripts/sensor_profile.py` now has that stage: above a fitted knee, light
linear values are rolled off exponentially towards white, so midtones pass
through unchanged while highlights compress. A camera's response does this, and
`Standard` does not -- it is a hard clip, chosen precisely because AgX never
reached 255.

Fitted against the Basler interior tiles on the existing renders, the knee goes
straight to its bound and still misses:

```
                    real    render  profiled
  petal_lum       145.02    189.18    160.62
  petal_clip      0.0012    0.3133    0.0000
  bg_clip         0.0885    0.0197    0.0000
```

which is the expected answer and the reason it is not the whole fix: 31% of our
petal pixels are already at 255 in an 8-bit PNG. The information is gone, and no
curve recovers it. The shoulder has to act on a render that still has highlight
headroom.

Hence the probe now rendering: the same orchard and sky under `AgX`, which
never clips, with the exposure swept from 0 to +3 EV across 12 poses. Each
tile's sky and exposure are now recorded in `tile_metadata.json`, so one render
yields an exposure response curve rather than one point on it, and the shoulder
can be fitted offline to land all four numbers -- petal value, petal clipping,
background clipping and frame median -- instead of the one that was measured.
