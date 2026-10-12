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


def jpeg_roundtrip(array, quality):
    buffer = io.BytesIO()
    Image.fromarray(array).save(buffer, format="JPEG", quality=quality)
    buffer.seek(0)
    return np.array(Image.open(buffer).convert("RGB"))


def apply_profile(array, profile):
    rgb = array.astype(np.float32) / 255.0
    linear = to_linear(rgb)
    linear = profile["gain"] * linear + profile["lift"]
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


def fit(real, synthetic, points=(1, 50), passes=2):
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
    profile = {"gain": gain, "lift": lift, "sigma": 0.0, "noise": 0.0,
               "quality": None, "seed": 0}

    target_sharp = float(np.mean([sharpness(l) for l in real_lum]))
    target_noise = float(np.mean([noise(l) for l in real_lum]))
    target_block = float(np.mean([blockiness(l) for l in real_lum]))

    def chain(trial):
        return [apply_profile(a, trial) for a in synthetic]

    def measured(trial, statistic):
        return float(np.mean([
            statistic(luminance(out.astype(np.float32))) for out in chain(trial)
        ]))

    got_sharp = got_noise = got_block = None
    for index in range(passes):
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
        "fitted": {"sharpness": got_sharp, "noise": got_noise, "blockiness": got_block},
    }
    return profile, report, None


def measure_all(arrays):
    lums = [luminance(a.astype(np.float32)) for a in arrays]
    return {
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
    args = parser.parse_args()

    real_coco = json.loads(Path(args.real_annotations).read_text())
    real_paths = [
        Path(args.real_images) / Path(i["file_name"]).name for i in real_coco["images"]
    ]
    real_paths = [p for p in real_paths if p.exists()]

    syn_root = Path(args.synthetic_batch_root)
    syn_coco = json.loads(
        (syn_root / "annotations" / f"{args.synthetic_split}.json").read_text(),
    )
    syn_names = [Path(i["file_name"]).name for i in syn_coco["images"]]
    syn_dir = syn_root / args.synthetic_split
    syn_paths = [syn_dir / n for n in syn_names if (syn_dir / n).exists()]

    print(f"  fitting against {len(real_paths)} real tiles, {len(syn_paths)} render tiles")
    real = load(real_paths, args.sample, args.seed)
    synthetic = load(syn_paths, args.sample, args.seed)

    profile, report, _ = fit(real, synthetic)

    print("\n  profile:")
    print(f"    response   gain {profile['gain']:.3f}  lift {profile['lift']:+.4f}")
    print(f"    optics     sigma {profile['sigma']:+.3f} px"
          f" ({'blur' if profile['sigma'] > 0 else 'unsharp'})")
    print(f"    noise      sigma {profile['noise']:.2f} /255")
    print(f"    jpeg       quality {profile['quality']}")

    after = measure_all([apply_profile(a, profile) for a in synthetic])
    print(f"\n  {'':12s}{'real':>10s}{'render':>10s}{'profiled':>10s}")
    for key in ("lum_p1", "lum_p50", "lum_p50_sd", "sharpness", "noise",
                "blockiness", "clip_high"):
        fmt = "{:10.4f}" if key == "clip_high" else "{:10.2f}"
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
