"""Name the object that splits a blossom's mask in two.

Fragmentation is the largest unmatched statistic between our masks and the hand
labels: 55-63% of our instances are a single piece against Basler's 83% and
ZED's 95.5%. Three candidate causes have been eliminated by subtraction --
flower-on-flower occlusion (cutting the flower count 2.8x left fragmentation
unchanged), the petal Alpha bug (fixed; an unoccluded blossom is now one piece),
and leaves (hiding every leaf object moved the single-piece rate by one point).
Subtraction has run out of candidates, so this reads the answer off the render
instead of inferring it.

The method: for every flower instance that comes out in two or more pieces,
grow the mask by morphological closing until the pieces join. The pixels the
closing adds are the bridges -- the thin regions that would have connected the
blossom had something not been drawn in front of them. Each bridge pixel is
then looked up in the same tile's instance segmap, which covers every object in
the scene rather than the flowers alone, and the owning object's name is
tallied.

What the tally means:

* a leaf, branch or another flower taking most of the bridge pixels names a
  real occluder, and the fix is geometric -- fewer or smaller occluders, or a
  camera that sees past them;
* **background** taking most of them means nothing occludes the blossom at all:
  the gap is sky, the petals genuinely do not touch in the projection, and the
  fix is the flower model itself (petal overlap at the base, or a corolla that
  is not a ring of separated cards);
* the blossom's own sibling parts -- sepals, stamens, a receptacle rendered as
  separate objects -- taking them means our instance is under-segmented
  relative to the hand labels, where a human draws one polygon around the whole
  flower including whatever of it sits in front.

Reads the `segmaps/` directory that `generate_dataset.py --dump-segmaps`
writes, which holds the raw pre-harmonisation segmap so the gaps are still open.
"""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy import ndimage


def disk(radius):
    span = np.arange(-radius, radius + 1)
    yy, xx = np.meshgrid(span, span, indexing="ij")
    return (yy ** 2 + xx ** 2) <= radius ** 2


def pieces(mask, min_piece_px):
    labels, count = ndimage.label(mask)
    if count <= 1:
        return count
    sizes = ndimage.sum(mask, labels, range(1, count + 1))
    return int((sizes >= min_piece_px).sum())


def bridge(mask, max_radius):
    """Pixels a closing has to add before the mask becomes one piece.

    Returned as a boolean mask, or None if the pieces stay apart even at
    `max_radius` -- a blossom scattered that far is a different phenomenon from
    one cut by a twig, and averaging the two would hide both.
    """
    for radius in range(1, max_radius + 1):
        closed = ndimage.binary_closing(mask, structure=disk(radius))
        if pieces(closed, 4) <= 1:
            return closed & ~mask, radius
    return None, None


def flower_id(name):
    """The Flower_NNN prefix, which names the *library variant* -- not the blossom.

    This is a trap worth marking. Placed flowers are empties named
    Flower_C<cluster>_<K|S>, but their child meshes keep the names they were
    copied from, so two unrelated blossoms stamped from the same variant both
    carry Flower_036_Petal_*. Grouping by this prefix therefore looks like one
    flower split across several instances, and it is not: measured over 60
    tiles, instances sharing a prefix sit a median of 2.9 instance widths
    apart, and only 17% within one width. Returned here so the bucketing can
    say so rather than quietly mislabel the pair.
    """
    if not name.startswith("Flower_"):
        return None
    parts = name.split("_")
    return "_".join(parts[:2]) if len(parts) >= 2 else None


def bucket(name, own_name):
    """Group an object name into the classes the fix would differ between."""
    if name == "background":
        return "background (sky)"
    lowered = name.lower()
    if name == own_name:
        return "same object"
    if "_pedicel" in lowered:
        # The flower stem, left out of the mask on purpose to match the real
        # labelling convention, which draws the flower head alone. A blossom's
        # own pedicel crossing the gap between two of its petals is therefore
        # not an occluder from another plant but a hole we chose to leave, and
        # counting it as "other flower" overstated that class.
        return "pedicel (unlabelled by design)"
    if lowered.startswith("leaves") or "leaf" in lowered:
        return "leaf"
    if "branch" in lowered or "twig" in lowered or "trunk" in lowered:
        return "branch"
    if "sepal" in lowered:
        return "sepal"
    if "stamen" in lowered or "anther" in lowered or "filament" in lowered:
        return "stamen"
    if "petal" in lowered or "flower" in lowered or "blossom" in lowered:
        return "other flower"
    if lowered.startswith("appletree"):
        # The tree mesh: trunk, scaffold and shoots, all one object per tree.
        return "branch (tree mesh)"
    return f"other: {name.split('.')[0]}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, help="a --dump-segmaps output dir")
    parser.add_argument("--min-piece-px", type=int, default=4)
    parser.add_argument(
        "--max-radius", type=int, default=25,
        help="largest closing radius tried before a mask counts as scattered "
             "rather than cut",
    )
    parser.add_argument("--limit", type=int, default=None, help="tiles to read")
    args = parser.parse_args()

    files = sorted((Path(args.dataset) / "segmaps").glob("*.npz"))
    if args.limit:
        files = files[: args.limit]
    if not files:
        raise SystemExit(f"no segmaps under {args.dataset}/segmaps")

    bridge_px = Counter()
    bridge_instances = Counter()
    raw_names = Counter()
    radii = Counter()
    frag_hist = Counter()
    scattered = 0
    examined = 0

    for path in files:
        with np.load(path) as payload:
            segmap = payload["segmap"]
            attrs = json.loads(str(payload["attrs"]))

        names = {int(a["idx"]): a.get("name", "unknown") for a in attrs}
        flowers = [a for a in attrs if int(a.get("category_id", 0)) == 1]

        for attr in flowers:
            idx = int(attr["idx"])
            mask = segmap == idx
            if not mask.any():
                continue
            count = pieces(mask, args.min_piece_px)
            frag_hist[count] += 1
            if count < 2:
                continue
            examined += 1
            gap, radius = bridge(mask, args.max_radius)
            if gap is None:
                scattered += 1
                continue
            radii[radius] += 1

            owners = segmap[gap]
            own_name = names.get(idx, "unknown")
            seen = set()
            for owner, pixels in zip(*np.unique(owners, return_counts=True)):
                name = names.get(int(owner), "background" if owner == 0 else "unknown")
                raw_names[name] += int(pixels)
                key = bucket(name, own_name)
                bridge_px[key] += int(pixels)
                seen.add(key)
            for key in seen:
                bridge_instances[key] += 1

    total_instances = sum(frag_hist.values()) or 1
    print(f"\n{args.dataset}: {len(files)} tiles, {total_instances} flower instances")
    spread = "  ".join(
        f"{k}:{v / total_instances * 100:.0f}%" for k, v in sorted(frag_hist.items())
    )
    print(f"  fragments {spread}")
    print(
        f"  {examined} multi-piece instances examined, "
        f"{scattered} too scattered to bridge within {args.max_radius}px",
    )
    if radii:
        print(
            "  closing radius needed: "
            + "  ".join(f"{r}px:{n}" for r, n in sorted(radii.items())),
        )

    total_px = sum(bridge_px.values()) or 1
    bridged = examined - scattered or 1
    print(f"\n  what sits in the gap ({total_px} bridge pixels):")
    for key, pixels in bridge_px.most_common():
        print(
            f"    {key:24s} {pixels / total_px * 100:5.1f}% of pixels"
            f"   present in {bridge_instances[key] / bridged * 100:5.1f}% of cases",
        )

    print("\n  top object names in the gaps:")
    for name, pixels in raw_names.most_common(12):
        print(f"    {name:40s} {pixels / total_px * 100:5.1f}%")


if __name__ == "__main__":
    main()
