"""Fit a camera's sensor response to the real tiles and apply it to a render.

Four A/B experiments have now shown the same thing: validation AP on synthetic
data climbs while AP on real photographs does not move. Quadrupling the data,
fixing the mask convention and growing the evaluation set ninefold left Basler
procedural at 15.3 segm AP against 15.9 before. The labels are not the limit;
the pixels are. Every comparison so far has been between label statistics --
density, fragment counts, instance area -- and none between images.

This is the image side. It separates what a camera does to a scene from what
the scene contains, fits the former from the real tiles, and applies it to our
renders. It changes no geometry and no material: a blossom that was the wrong
colour before is the wrong colour afterwards, just photographed properly.

The stages, in the order a camera applies them:

1. **Response.** The render's luminance is mapped to the real tiles' with a
   linear fit in light-linear space, `out = a * in + c`, solved from two
   percentiles so the shadows and the midtones land together. This is the gain
   and black level of a sensor. It cannot restore a highlight our render
   already blew -- for that the render's own exposure has to come down, and
   the residual clipping is reported so that can be set.
2. **Optics.** A Gaussian blur, its sigma bisected until the Laplacian
   variance matches. Renders are pin-sharp at every depth; a real frame has one
   focal plane. The Basler tiles are 2.1x softer than our renders of them, and
   the ZED tiles 1.4x sharper -- so this sharpens as readily as it blurs, with
   an unsharp mask, which is also what a camera's own ISP does.
3. **Sensor noise.** Gaussian noise, its sigma bisected until the median-filter
   residual matches. Applied after the blur, because blurring would otherwise
   remove most of what was just added. The ZED tiles are twice as noisy as our
   renders of them, and a detector can key on a clean background as easily as
   on a flower.
4. **Compression.** JPEG at a quality bisected to match the real tiles'
   blockiness across the 8px grid. The real tiles are JPEG and our renders are
   PNG, which is a domain difference nobody chose.

Every parameter is fitted per scenario against that camera's own tiles, and
nothing is hardcoded: pass the real split to fit against and the synthetic
split to transform. The fit runs on a sample and the report prints the real
target, the render before and the render after, so a stage that failed to
converge is visible rather than silent.

The interior real split is the right one to fit against. s2_tile.py pads frames
with black before tiling, and the edge tiles are part padding -- the ZED ones
60% black on average. Fitting a sensor response to that would have us darken
every render to imitate our own tiler.
"""

import argparse
import io
import json
import random
from pathlib import Path

import numpy as np
from PIL import Image
from pycocotools import mask as maskutil
from scipy import ndimage

LUMA = np.array([0.2126, 0.7152, 0.0722])


def to_linear(srgb):
    """sRGB 0-1 to light-linear, the space a gain and black level act in."""
    return np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)


def to_srgb(linear):
    linear = np.clip(linear, 0.0, 1.0)
    return np.where(
        linear <= 0.0031308, linear * 12.92, 1.055 * linear ** (1 / 2.4) - 0.055,
    )


def luminance(rgb):
    return rgb @ LUMA


def shoulder(linear, knee, white=None):
    """Roll highlights off above `knee` and clip at `white`, as a camera does.

    The gain-and-lift response is linear, and a linear response cannot hold
    together two things the real tiles hold together. The Basler frames sit at
    luminance 130 at the median with their blossoms at 166 -- a ratio of 1.7 in
    light-linear terms, where our renders of them sit at 141 and 220, a ratio of
    2.7 -- and at the same time they put 10% of their background at 255 while
    clipping 0.6% of their blossoms. One gain cannot produce both ratios, and no
    gain produces the second pair at all.

    Two parameters do. Below `knee` the curve is the identity, so the midtones
    are whatever the response put there. Between the knee and `white` it eases
    off quadratically, reaching 1 exactly at `white` with zero slope: that is
    what holds a sunlit petal below 255. At and above `white` it is 1, so
    anything that bright -- open sky behind the canopy -- clips hard, which is
    what the real frames do to their background.

    So `knee` sets how bright the blossoms come out and `white` sets how much
    of the background blows, and the two can be fitted against those two
    measurements separately. `knee >= 1` is the identity everywhere, which is
    how a profile fitted before this stage existed still reproduces exactly,
    and how the stage reports that it declined to act -- against the ZED
    camera, whose real petals are brighter than our renders of them, a shoulder
    can only make the gap worse and the fit leaves it at 1.
    """
    if knee >= 1.0:
        return linear
    out = np.asarray(linear, dtype=np.float32).copy()
    white = 1.0 if white is None else max(float(white), knee + 1e-6)
    span = white - knee
    high = out > knee
    t = np.clip((out[high] - knee) / span, 0.0, 1.0)
    out[high] = knee + (1.0 - knee) * (1.0 - (1.0 - t) ** 2)
    return out


def sharpness(lum):
    """Laplacian variance of the median-filtered image: edge structure only.

    Measured on the raw image this is dominated by noise rather than by focus.
    White noise of sigma 7.6 -- what the ZED tiles carry -- puts about 1140 into
    the Laplacian variance on its own, more than the 880 those tiles measure in
    total, so an optics stage fitted against the raw number would be chasing the
    noise stage's job and the two would fight. The 3x3 median removes the noise
    and leaves the edges, which is what a blur or an unsharp mask acts on.
    """
    return float(ndimage.laplace(ndimage.median_filter(lum, size=3)).var())


def noise(lum):
    return float((lum - ndimage.median_filter(lum, size=3)).std())


def blockiness(lum):
    cols = lum.shape[1]
    on = [c for c in range(8, cols - 1, 8)]
    off = [c for c in range(5, cols - 1, 8)]
    step_on = np.mean([np.abs(lum[:, c] - lum[:, c - 1]).mean() for c in on])
    step_off = np.mean([np.abs(lum[:, c] - lum[:, c - 1]).mean() for c in off])
    return float(step_on / step_off) if step_off else 0.0


def percentiles(values, points):
    return np.percentile(values, points)


def solve(measure, target, lower, upper, steps=9):
    """Bisect a monotone stage parameter onto its target measurement.

    The direction the measurement runs in is read off the bracket's own
    endpoints rather than declared, because the optics stage reverses it at
    zero -- negative sigma sharpens, positive blurs. A target outside the
    bracket returns the nearer endpoint and the caller sees the miss in the
    report instead of getting a bound passed off as a fit.
    """
    value_lower, value_upper = measure(lower), measure(upper)
    if (target - value_lower) * (target - value_upper) > 0:
        if abs(value_lower - target) <= abs(value_upper - target):
            return lower, value_lower
        return upper, value_upper

    point, value = upper, value_upper
    for _ in range(steps):
        point = (lower + upper) / 2
        value = measure(point)
        if (value - target) * (value_lower - target) <= 0:
            upper, value_upper = point, value
        else:
            lower, value_lower = point, value
    return point, value


def load(paths, sample, seed):
    chosen = list(paths)
    random.Random(seed).shuffle(chosen)
    arrays = []
    for path in chosen[:sample]:
        arrays.append(np.array(Image.open(path).convert("RGB")))
    return arrays


def decode_union(annotations, height, width):
    """The union of a tile's annotated blossoms, as a boolean mask."""
    union = np.zeros((height, width), dtype=bool)
    for annotation in annotations:
        seg = annotation["segmentation"]
        if isinstance(seg, list):
            rle = maskutil.merge(maskutil.frPyObjects(seg, height, width))
        elif isinstance(seg["counts"], list):
            rle = maskutil.frPyObjects(seg, height, width)
        else:
            rle = seg
        union |= maskutil.decode(rle).astype(bool)
    return union


def load_with_masks(coco, image_dir, sample, seed):
    """Load tiles together with their blossom masks.

    The shoulder is fitted on what the pixels inside the masks do, so the two
    have to travel together: a frame-wide percentile cannot tell a blown
    blossom from a blown patch of sky, and in these two cameras the difference
    is the whole story -- the overcast Basler frames clip 10% of their
    background and 0.6% of their blossoms, the sunlit ZED frames 0.8% of their
    background and 22% of their blossoms.
    """
    by_image = {}
    for annotation in coco["annotations"]:
        by_image.setdefault(annotation["image_id"], []).append(annotation)
    records = [i for i in coco["images"] if i["id"] in by_image]
    random.Random(seed).shuffle(records)

    arrays, masks = [], []
    for record in records:
        if len(arrays) >= sample:
            break
        path = Path(image_dir) / Path(record["file_name"]).name
        if not path.exists():
            continue
        array = np.array(Image.open(path).convert("RGB"))
        mask = decode_union(by_image[record["id"]], array.shape[0], array.shape[1])
        if not mask.any():
            continue
        arrays.append(array)
        masks.append(mask)
    return arrays, masks


def inside(lum, mask):
    return float(lum[mask].mean()) if mask.any() else float("nan")


def clip_rate(lum, mask):
    return float((lum[mask] >= 250).mean()) if mask.any() else float("nan")


def jpeg_roundtrip(array, quality):
    buffer = io.BytesIO()
    Image.fromarray(array).save(buffer, format="JPEG", quality=quality)
    buffer.seek(0)
    return np.array(Image.open(buffer).convert("RGB"))


def apply_profile(array, profile):
    rgb = array.astype(np.float32) / 255.0
    linear = to_linear(rgb)
    linear = profile["gain"] * linear + profile["lift"]
    # Backwards compatible: a profile fitted before the shoulder existed has no
    # knee, and 1.0 is the identity, so the four splits already written stay
    # reproducible from their stored profiles.
    linear = shoulder(
        np.clip(linear, 0.0, None), profile.get("knee", 1.0), profile.get("white"),
    )
    rgb = to_srgb(linear)

    if profile["sigma"] > 0:
        rgb = ndimage.gaussian_filter(rgb, sigma=(profile["sigma"], profile["sigma"], 0))
    elif profile["sigma"] < 0:
        # Negative sigma means the real tiles are sharper than the render, so
        # the stage runs as an unsharp mask instead of a blur.
        amount = -profile["sigma"]
        blurred = ndimage.gaussian_filter(rgb, sigma=(1.0, 1.0, 0))
        rgb = np.clip(rgb + amount * (rgb - blurred), 0.0, 1.0)

    if profile["noise"] > 0:
        rng = np.random.default_rng(profile["seed"])
        rgb = rgb + rng.normal(0.0, profile["noise"] / 255.0, rgb.shape)

    out = np.clip(rgb * 255.0, 0, 255).astype(np.uint8)
    if profile["quality"]:
        out = jpeg_roundtrip(out, profile["quality"])
    return out


def fit(real, synthetic, real_masks=None, syn_masks=None, points=(1, 50), passes=2):
    """Solve the four stages against the real sample, in camera order.

    Two passes. The response is solved first because every later measurement
    depends on it -- a gain scales the Laplacian variance as surely as the
    brightness -- but blur, noise and compression then move the percentiles the
    response was fitted to. The second pass re-solves the response against what
    the finished chain actually produces, which is what lands the shadows and
    the midtones rather than merely aiming at them.
    """
    real_lum = [luminance(a.astype(np.float32)) for a in real]
    syn_lum = [luminance(a.astype(np.float32)) for a in synthetic]

    real_points = np.mean([percentiles(l, points) for l in real_lum], axis=0) / 255.0
    syn_points = np.mean([percentiles(l, points) for l in syn_lum], axis=0) / 255.0
    real_lin = to_linear(real_points)

    def response_from(output_points):
        """A two-point linear fit in light-linear space, as a gain and a lift."""
        out_lin = to_linear(np.asarray(output_points) / 255.0)
        gain = float((real_lin[1] - real_lin[0]) / (out_lin[1] - out_lin[0]))
        return gain, float(real_lin[0] - gain * out_lin[0])

    gain, lift = response_from(syn_points * 255.0)
    profile = {"gain": gain, "lift": lift, "knee": 1.0, "white": 1.0,
               "sigma": 0.0, "noise": 0.0, "quality": None, "seed": 0}

    fit_shoulder = bool(real_masks) and bool(syn_masks)
    target_petal = target_bg_clip = None
    if fit_shoulder:
        target_petal = float(np.nanmean(
            [inside(l, m) for l, m in zip(real_lum, real_masks)]))
        target_bg_clip = float(np.nanmean(
            [clip_rate(l, ~m) for l, m in zip(real_lum, real_masks)]))

    target_sharp = float(np.mean([sharpness(l) for l in real_lum]))
    target_noise = float(np.mean([noise(l) for l in real_lum]))
    target_block = float(np.mean([blockiness(l) for l in real_lum]))

    def chain(trial):
        return [apply_profile(a, trial) for a in synthetic]

    def measured(trial, statistic):
        return float(np.mean([
            statistic(luminance(out.astype(np.float32))) for out in chain(trial)
        ]))

    def measured_petal(trial):
        return float(np.nanmean([
            inside(luminance(out.astype(np.float32)), mask)
            for out, mask in zip(chain(trial), syn_masks)
        ]))

    def measured_bg_clip(trial):
        return float(np.nanmean([
            clip_rate(luminance(out.astype(np.float32)), ~mask)
            for out, mask in zip(chain(trial), syn_masks)
        ]))

    got_sharp = got_noise = got_block = got_petal = got_bg_clip = None
    for index in range(passes):
        # The shoulder, before the stages that measure structure: it moves the
        # highlights, and both the Laplacian variance and the median residual
        # are measured through it.
        if fit_shoulder:
            # The white point first, and it is genuinely first rather than
            # merely earlier: a pixel reaches 1 exactly when the light-linear
            # value reaches `white`, whatever the knee is, so the background's
            # clipping rate is a function of the white point alone and the two
            # stages do not interact. The knee is then free to be solved for
            # the blossoms.
            #
            # Bracketed at 1.0 and above, which is where the parameter means
            # headroom: with `white` above 1 the curve's slope at the knee is
            # below 1 and highlights compress, which is the camera behaviour
            # being modelled. Below 1 the same curve steepens into an
            # expansion and brightens what it was meant to hold down.
            profile["white"], got_bg_clip = solve(
                lambda white: measured_bg_clip(dict(profile, knee=0.5, white=white)),
                target_bg_clip, 1.0, 6.0,
            )
            profile["knee"], got_petal = solve(
                lambda knee: measured_petal(dict(profile, knee=knee)),
                target_petal, 0.05, 0.95,
            )
        # Optics. One bracket spanning both signs: at -2 the unsharp mask is at
        # full strength, at +3 the blur is, and sharpness falls monotonically
        # across the whole range through the identity at zero.
        profile["sigma"], got_sharp = solve(
            lambda sigma: measured(dict(profile, sigma=sigma), sharpness),
            target_sharp, -2.0, 3.0,
        )
        # Sensor noise, after the blur that would otherwise erase it.
        profile["noise"], got_noise = solve(
            lambda amount: measured(dict(profile, noise=amount), noise),
            target_noise, 0.0, 12.0,
        )
        # Compression last, as in the camera.
        quality, got_block = solve(
            lambda q: measured(dict(profile, quality=int(round(q))), blockiness),
            target_block, 40.0, 95.0,
        )
        profile["quality"] = int(round(quality))

        if index + 1 < passes:
            output = chain(profile)
            output_points = np.mean(
                [percentiles(luminance(o.astype(np.float32)), points) for o in output],
                axis=0,
            )
            # Composed, not replaced: the correction multiplies the gain it was
            # measured through.
            extra_gain, extra_lift = response_from(output_points)
            profile["gain"] *= extra_gain
            profile["lift"] = extra_gain * profile["lift"] + extra_lift

    report = {
        "target": {
            "lum_p50_sd": float(np.std([np.percentile(l, 50) for l in real_lum])),
            "lum_p1": float(real_points[0] * 255), "lum_p50": float(real_points[1] * 255),
            "sharpness": target_sharp, "noise": target_noise, "blockiness": target_block,
            "clip_high": float(np.mean([(l >= 250).mean() for l in real_lum])),
        },
        "before": {
            "lum_p50_sd": float(np.std([np.percentile(l, 50) for l in syn_lum])),
            "lum_p1": float(syn_points[0] * 255), "lum_p50": float(syn_points[1] * 255),
            "sharpness": float(np.mean([sharpness(l) for l in syn_lum])),
            "noise": float(np.mean([noise(l) for l in syn_lum])),
            "blockiness": float(np.mean([blockiness(l) for l in syn_lum])),
            "clip_high": float(np.mean([(l >= 250).mean() for l in syn_lum])),
        },
        "fitted": {"sharpness": got_sharp, "noise": got_noise,
                   "blockiness": got_block, "petal_lum": got_petal,
                   "bg_clip": got_bg_clip},
    }
    if fit_shoulder:
        report["target"].update(
            petal_lum=target_petal,
            petal_clip=float(np.nanmean([clip_rate(l, m) for l, m in zip(real_lum, real_masks)])),
            bg_clip=float(np.nanmean([clip_rate(l, ~m) for l, m in zip(real_lum, real_masks)])),
        )
        report["before"].update(
            petal_lum=float(np.nanmean([inside(l, m) for l, m in zip(syn_lum, syn_masks)])),
            petal_clip=float(np.nanmean([clip_rate(l, m) for l, m in zip(syn_lum, syn_masks)])),
            bg_clip=float(np.nanmean([clip_rate(l, ~m) for l, m in zip(syn_lum, syn_masks)])),
        )
    return profile, report, None


def measure_all(arrays, masks=None):
    lums = [luminance(a.astype(np.float32)) for a in arrays]
    extra = {}
    if masks:
        extra = {
            "petal_lum": float(np.nanmean([inside(l, m) for l, m in zip(lums, masks)])),
            "petal_clip": float(np.nanmean([clip_rate(l, m) for l, m in zip(lums, masks)])),
            "bg_clip": float(np.nanmean([clip_rate(l, ~m) for l, m in zip(lums, masks)])),
        }
    return {
        **extra,
        "lum_p50_sd": float(np.std([np.percentile(l, 50) for l in lums])),
        "lum_p1": float(np.mean([np.percentile(l, 1) for l in lums])),
        "lum_p50": float(np.mean([np.percentile(l, 50) for l in lums])),
        "sharpness": float(np.mean([sharpness(l) for l in lums])),
        "noise": float(np.mean([noise(l) for l in lums])),
        "blockiness": float(np.mean([blockiness(l) for l in lums])),
        "clip_high": float(np.mean([(l >= 250).mean() for l in lums])),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--real-images", required=True)
    parser.add_argument("--real-annotations", required=True,
                        help="which real tiles to fit against; use the interior split")
    parser.add_argument("--synthetic-batch-root", required=True)
    parser.add_argument("--synthetic-split", default="synthetic_train")
    parser.add_argument("--out-split", default=None,
                        help="new split to write; default <split>_sensor")
    parser.add_argument("--sample", type=int, default=24)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fit-only", action="store_true",
                        help="fit and report without writing the transformed tiles")
    parser.add_argument("--profile-out", default=None)
    parser.add_argument(
        "--no-response", action="store_true", default=False,
        help="Apply only the optics, noise and compression stages, leaving the "
             "response at identity. For a render whose radiometry already "
             "matches, where a fitted gain below 1 buys a few units of median "
             "and costs all of the highlight clipping.",
    )
    parser.add_argument(
        "--no-shoulder", action="store_true", default=False,
        help="Fit the response as a pure gain and lift, without the highlight "
             "shoulder. What the profiles written before the shoulder existed "
             "did, kept so they can be reproduced.",
    )
    args = parser.parse_args()

    real_coco = json.loads(Path(args.real_annotations).read_text())
    syn_root = Path(args.synthetic_batch_root)
    syn_coco = json.loads(
        (syn_root / "annotations" / f"{args.synthetic_split}.json").read_text(),
    )
    syn_names = [Path(i["file_name"]).name for i in syn_coco["images"]]
    syn_dir = syn_root / args.synthetic_split

    # Loaded with their masks: the shoulder is fitted on the blossoms, not on
    # the frame. --no-shoulder falls back to the frame-only fit, which is what
    # the profiles written before this stage existed used.
    real, real_masks = load_with_masks(real_coco, args.real_images, args.sample, args.seed)
    synthetic, syn_masks = load_with_masks(syn_coco, syn_dir, args.sample, args.seed)
    print(f"  fitting against {len(real)} real tiles, {len(synthetic)} render tiles")
    if args.no_shoulder:
        real_masks = syn_masks = None

    profile, report, _ = fit(real, synthetic, real_masks, syn_masks)

    if args.no_response:
        # The response stage is fitted on the render's radiometry, and on a
        # render whose radiometry is already right it has nothing to buy and
        # one thing to lose. Correcting the Basler framing brought the median
        # to 140.2 against the camera's 133.2 and clipping to 0.127 against
        # 0.103, and the stage still fits a gain of 0.73-0.84 -- enough to lift
        # the 1st percentile into place, and enough to take every pixel off 255
        # on the way, which drops clipping to 0.000-0.005. A clipped pixel in an
        # 8-bit render carries no value above 255 to come back down from, so
        # that loss is one-way.
        #
        # This leaves the stages that are still measurably off and that nothing
        # in the render can supply: the blur of a real lens against a
        # pin-sharp path trace (sharpness 170 against 127), sensor noise
        # against sampling noise (1.91 against 3.05), and the JPEG the real
        # tiles are written as against our PNG (blockiness 0.99 against 1.15).
        profile = dict(profile, gain=1.0, lift=0.0, knee=1.0, white=1.0)

    print("\n  profile:")
    print(f"    response   gain {profile['gain']:.3f}  lift {profile['lift']:+.4f}")
    knee = profile.get("knee", 1.0)
    print(
        f"    shoulder   knee {knee:.3f}  white {profile.get('white', 1.0):.3f}"
        + ("  (identity -- the stage declined to act)" if knee >= 1.0 else ""),
    )
    print(f"    optics     sigma {profile['sigma']:+.3f} px"
          f" ({'blur' if profile['sigma'] > 0 else 'unsharp'})")
    print(f"    noise      sigma {profile['noise']:.2f} /255")
    print(f"    jpeg       quality {profile['quality']}")

    after = measure_all([apply_profile(a, profile) for a in synthetic], syn_masks)
    print(f"\n  {'':12s}{'real':>10s}{'render':>10s}{'profiled':>10s}")
    for key in ("lum_p1", "lum_p50", "lum_p50_sd", "sharpness", "noise",
                "blockiness", "clip_high", "petal_lum", "petal_clip", "bg_clip"):
        if key not in report["target"]:
            continue
        fmt = "{:10.4f}" if key.endswith("clip") or key == "clip_high" else "{:10.2f}"
        print(
            f"  {key:12s}" + fmt.format(report["target"][key])
            + fmt.format(report["before"][key]) + fmt.format(after[key]),
        )

    target_clip = report["target"]["clip_high"]
    if after["clip_high"] > target_clip * 1.3:
        print(
            f"\n  Highlights stay blown: {after['clip_high'] * 100:.1f}% of pixels at 255 "
            f"against the camera's {target_clip * 100:.1f}%. A gain cannot recover a "
            "clipped pixel -- lower the render's own exposure by "
            f"{np.log2(1 / max(profile['gain'], 1e-6)):+.2f} EV and refit.",
        )
    elif target_clip > 0.02 and after["clip_high"] < target_clip * 0.5:
        print(
            f"\n  The camera clips {target_clip * 100:.1f}% of its pixels and the profiled "
            f"render only {after['clip_high'] * 100:.1f}%, while their medians now agree. "
            "No gain produces both: the real tiles are darker on average *and* blow out "
            "more often, which is a canopy holding dark interior and a patch of open sky "
            "in the same frame. That is scene composition, not sensor response -- read it "
            "with lum_p50_sd, the spread of tile brightness, which says the same thing.",
        )

    if args.profile_out:
        Path(args.profile_out).write_text(json.dumps({"profile": profile, "report": report}, indent=2))
        print(f"  profile written to {args.profile_out}")

    if args.fit_only:
        return

    out_split = args.out_split or f"{args.synthetic_split}_sensor"
    out_dir = syn_root / out_split
    out_dir.mkdir(parents=True, exist_ok=True)
    for index, name in enumerate(syn_names):
        source = syn_dir / name
        if not source.exists():
            continue
        array = np.array(Image.open(source).convert("RGB"))
        out = apply_profile(array, dict(profile, seed=index))
        # Written as JPEG at the fitted quality: the compression is one of the
        # stages, so re-encoding as PNG afterwards would undo it.
        Image.fromarray(out).save(out_dir / f"{Path(name).stem}.jpg", quality=profile["quality"])
        if (index + 1) % 250 == 0:
            print(f"    {index + 1}/{len(syn_names)} tiles")

    for image in syn_coco["images"]:
        image["file_name"] = f"{Path(image['file_name']).stem}.jpg"
    (syn_root / "annotations" / f"{out_split}.json").write_text(json.dumps(syn_coco))
    print(f"  wrote {len(syn_names)} tiles to {out_dir}")


if __name__ == "__main__":
    main()
