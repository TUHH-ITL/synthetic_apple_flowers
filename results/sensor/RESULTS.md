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
