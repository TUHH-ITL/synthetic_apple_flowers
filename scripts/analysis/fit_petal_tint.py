"""Fit the per-flower petal tint distribution the renderer draws from.

Takes two outputs of petal_colour_distribution.py -- the real instances and a
render made with no per-flower tint -- and writes the JSON that
generate_dataset.py --petal-tint reads.

Each population is modelled as a Gaussian mixture in (u, v) = (log R/G,
log B/G), because the real ones are not one blob:

* open flowers, the instances at or above the median area, are an 87/13 mix of
  white flowers and a pinker tail;
* the small instances hold three things, petal fragments of open flowers,
  buds, and a component with a huge spread in v that is the purple/blue
  fringing of sub-20 px specks against sky, not a petal colour at all. The bud
  is the reddest component once that fringe component is set aside.

A tint moves (u, v) additively, so the offset a flower needs is the real
component's mean minus the render's group mean. The spread is subtracted the
same way: the render already varies flower to flower through light and
shading, and drawing the full real covariance on top would count that twice.
What is drawn per flower is the real component's covariance minus the
render's within-group covariance, floored so it stays a valid covariance.

    python scripts/analysis/fit_petal_tint.py \\
        --real results/colour/real_basler.json \\
        --render results/colour/probe_untinted.json \\
        --out results/colour/petal_tint_basler.json
"""

import argparse
import json

import numpy as np
from sklearn.mixture import GaussianMixture


def uv_rows(result):
    rows = result["rows"]
    area = np.array([r["area"] for r in rows])
    uv = np.array([[r["u"], r["v"]] for r in rows])
    return area, uv


def mixture(uv, k, seed=0):
    g = GaussianMixture(k, covariance_type="full", random_state=seed, n_init=5).fit(uv)
    return [
        {"weight": float(w), "mean": m.tolist(), "cov": c.tolist()}
        for w, m, c in zip(g.weights_, g.means_, g.covariances_)
    ]


def bud_component(components):
    """Reddest component, after dropping the one with the widest v spread."""
    fringe = max(range(len(components)), key=lambda i: components[i]["cov"][1][1])
    rest = [c for i, c in enumerate(components) if i != fringe]
    return max(rest, key=lambda c: c["mean"][0]), components[fringe]


def floor_psd(cov, floor):
    values, vectors = np.linalg.eigh(np.asarray(cov))
    values = np.maximum(values, floor)
    return (vectors * values) @ vectors.T


def groups(area, uv, small_quantile, open_quantile, bud_k):
    open_uv = uv[area >= np.quantile(area, open_quantile)]
    small_uv = uv[area <= np.quantile(area, small_quantile)]
    bud, fringe = bud_component(mixture(small_uv, bud_k))
    return open_uv, bud, fringe


def refine(args):
    """Close the gap a first round of tints leaves.

    The tint is an albedo multiplier, so it moves (u, v) additively only where
    nothing else limits the colour. Saturated bud pixels clip, and sepals
    lying over a bud stay in its mask, so a first round reaches only part of
    the bud offset. A second round adds the remaining gap between the real
    target and what the tinted render measured, per stage group.
    """
    spec = json.load(open(args.out))
    rows = json.load(open(args.refine))["rows"]
    area = np.array([r["area"] for r in rows])
    uv = np.array([[r["u"], r["v"]] for r in rows])
    stage = np.array([r.get("petal_group", "") for r in rows])
    measured = {
        "open": uv[(stage == "open") & (area >= np.quantile(area, args.open_quantile))].mean(axis=0),
        "bud": uv[stage == "bud"].mean(axis=0),
    }
    for name, got in measured.items():
        comps = spec[name]["components"]
        target = sum(c["weight"] * np.array(c["target_mean"]) for c in comps)
        gap = target - got
        for c in comps:
            c["mean"] = (np.array(c["mean"]) + gap).tolist()
        print(f"{name:4s} target u {target[0]:+.3f} v {target[1]:+.3f}   tinted render u {got[0]:+.3f} v {got[1]:+.3f}"
              f"   offsets moved by du {gap[0]:+.3f} dv {gap[1]:+.3f}")
    spec.setdefault("refined_with", []).append(args.refine)
    json.dump(spec, open(args.out, "w"), indent=1)
    print("saved", args.out)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--real", required=True)
    parser.add_argument("--render", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--open-k", type=int, default=2)
    parser.add_argument("--bud-k", type=int, default=3)
    parser.add_argument("--small-quantile", type=float, default=0.3)
    parser.add_argument("--open-quantile", type=float, default=0.5)
    parser.add_argument("--var-floor", type=float, default=0.0004,
                        help="Smallest variance kept per axis after the subtraction (sd 0.02).")
    parser.add_argument("--refine", default=None,
                        help="Measurement of a render made WITH the tints in --out. The "
                             "offsets there are corrected by what that render still "
                             "misses, and --out is rewritten; --render is then unused.")
    args = parser.parse_args()
    if args.refine:
        refine(args)
        return

    real_area, real_uv = uv_rows(json.load(open(args.real)))
    syn_area, syn_uv = uv_rows(json.load(open(args.render)))

    real_open, real_bud, real_fringe = groups(real_area, real_uv, args.small_quantile, args.open_quantile, args.bud_k)
    syn_rows = json.load(open(args.render))["rows"]
    syn_stage = np.array([r.get("petal_group", "") for r in syn_rows])
    if (syn_stage != "").mean() > 0.9:
        # The render knows each flower's stage, so its groups are taken as
        # they are; only the real ones need inferring from size and colour.
        # Open keeps the size cut the real open group has, so both sides are
        # measured on blossoms equally far from being specks.
        is_open = (syn_stage == "open") & (syn_area >= np.quantile(syn_area, args.open_quantile))
        syn_open = syn_uv[is_open]
        buds = syn_uv[syn_stage == "bud"]
        syn_bud = {"mean": buds.mean(axis=0).tolist(), "cov": np.cov(buds.T).tolist()}
        print(f"render groups from stage labels: open {len(syn_open)}, bud {len(buds)}")
    else:
        syn_open, syn_bud, _ = groups(syn_area, syn_uv, args.small_quantile, args.open_quantile, args.bud_k)

    syn_open_mean = syn_open.mean(axis=0)
    syn_open_cov = np.cov(syn_open.T)
    open_components = []
    for c in mixture(real_open, args.open_k):
        open_components.append({
            "weight": c["weight"],
            "mean": (np.array(c["mean"]) - syn_open_mean).tolist(),
            "cov": floor_psd(np.array(c["cov"]) - syn_open_cov, args.var_floor).tolist(),
            "target_mean": c["mean"],
        })
    bud_components = [{
        "weight": 1.0,
        "mean": (np.array(real_bud["mean"]) - np.array(syn_bud["mean"])).tolist(),
        "cov": floor_psd(np.array(real_bud["cov"]) - np.array(syn_bud["cov"]), args.var_floor).tolist(),
        "target_mean": real_bud["mean"],
    }]

    out = {
        "space": "offsets in (log R/G, log B/G), added to the render's own chroma",
        "real": args.real,
        "render": args.render,
        "render_open_mean": syn_open_mean.tolist(),
        "render_bud_mean": syn_bud["mean"],
        "real_fringe_excluded": real_fringe,
        "open": {"components": open_components},
        "bud": {"components": bud_components},
    }
    json.dump(out, open(args.out, "w"), indent=1)

    def show(name, comps):
        for c in comps:
            sd = np.sqrt(np.diag(c["cov"]))
            print(f"  {name:4s} w {c['weight']:.2f}  target u {c['target_mean'][0]:+.3f} v {c['target_mean'][1]:+.3f}"
                  f"   offset du {c['mean'][0]:+.3f} dv {c['mean'][1]:+.3f}   draw sd {sd[0]:.3f} {sd[1]:.3f}")
    print(f"render open u {syn_open_mean[0]:+.3f} v {syn_open_mean[1]:+.3f}   "
          f"render bud u {syn_bud['mean'][0]:+.3f} v {syn_bud['mean'][1]:+.3f}")
    show("open", open_components)
    show("bud", bud_components)
    print("saved", args.out)


if __name__ == "__main__":
    main()
