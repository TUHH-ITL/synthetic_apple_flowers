"""Refit the petal tint per k-fold fold, from that fold's training frames only.

results/colour/petal_tint_basler.json, the tint every Basler render so far
used, was fitted on the real_test_interior tiles, i.e. on the four frames of
k-fold fold 0's test split. That leaks fold 0's test colours into the renders
(folds 1 and 2 never saw their test frames in it). This redoes the fit per
fold from the fold's training frames alone.

The original tint came out of two steps: fit_petal_tint.py on the real colours
against an untinted render, then hand refinement against tinted renders that
corrected what the tint cannot reach (clipped bud pixels, sepals inside bud
masks). That correction is a property of the renderer, not of the real data,
so it is carried over: the refined offsets minus the plain fit's offsets, both
on the original real data, is added to each fold's plain fit.

    real colours (fold train frames, interior non-augmented tiles)
      -> fit_petal_tint.py against probe_untinted.json      (plain fit)
      -> + (petal_tint_basler.json - plain fit on real_basler.json)
      -> results/colour/petal_tint_basler_fold{k}.json

--variant artist does the same for the artist library's tint
(petal_tint_basler_artist.json, probe_untinted_artist.json), writing
petal_tint_basler_artist_fold{k}.json.
"""
import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PY = sys.executable
KFOLD = ROOT / "data/processed/basler_kfold"
COLOUR = ROOT / "results/colour"
FRAME_W, FRAME_H, TILE, STRIDE = 4608, 5328, 640, 512


def run(*args):
    print("+", " ".join(map(str, args)), flush=True)
    subprocess.run([PY, *map(str, args)], check=True, cwd=ROOT)


def interior_plain(src, dst):
    """train_all without augmented copies and without tiles over the padding,
    the same tile population real_test_interior had."""
    coco = json.load(open(src))
    keep = set()
    for im in coco["images"]:
        m = re.search(r"_col(\d+)_row(\d+)\.\w+$", im["file_name"])
        if m and "_aug" not in im["file_name"]:
            x, y = int(m.group(1)) * STRIDE, int(m.group(2)) * STRIDE
            if x + TILE <= FRAME_W and y + TILE <= FRAME_H:
                keep.add(im["id"])
    coco["images"] = [im for im in coco["images"] if im["id"] in keep]
    coco["annotations"] = [a for a in coco["annotations"] if a["image_id"] in keep]
    json.dump(coco, open(dst, "w"))
    return len(keep), len(coco["annotations"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", choices=["procedural", "artist"], default="procedural")
    suffix = "" if ap.parse_args().variant == "procedural" else "_artist"
    probe = COLOUR / f"probe_untinted{suffix}.json"
    plain_orig = COLOUR / f"petal_tint_basler{suffix}_plainfit.json"
    run("scripts/analysis/fit_petal_tint.py", "--real", COLOUR / "real_basler.json",
        "--render", probe, "--out", plain_orig)
    refined, plain = json.load(open(COLOUR / f"petal_tint_basler{suffix}.json")), json.load(open(plain_orig))
    correction = {}
    for group in ("open", "bud"):
        a = [np.array(c["mean"]) for c in refined[group]["components"]]
        b = [np.array(c["mean"]) for c in plain[group]["components"]]
        assert len(a) == len(b), group
        correction[group] = [(x - y).tolist() for x, y in zip(a, b)]
    print("refinement carried over:", json.dumps(correction))

    for k in range(3):
        coco = KFOLD / f"fold{k}/annotations/train_plain_interior.json"
        print(f"fold{k}: {interior_plain(KFOLD / f'fold{k}/annotations/train_all.json', coco)} tiles/instances")
        real = COLOUR / f"real_basler_fold{k}_train.json"
        if not real.exists():
            run("scripts/analysis/petal_colour_distribution.py", "--coco", coco,
                "--images", KFOLD / f"fold{k}/train_all", "--out", real)
        out = COLOUR / f"petal_tint_basler{suffix}_fold{k}.json"
        run("scripts/analysis/fit_petal_tint.py", "--real", real, "--render", probe,
            "--out", out)
        spec = json.load(open(out))
        for group in ("open", "bud"):
            comps = spec[group]["components"]
            if len(comps) != len(correction[group]):
                # Mixture sizes differ: shift every component by the mean correction.
                shift = [np.mean(correction[group], axis=0).tolist()] * len(comps)
            else:
                # Pair components in the same order fit_petal_tint emits them (by mixture fit),
                # matched here by u so white pairs with white and pink with pink.
                order_new = np.argsort([c["mean"][0] for c in comps])
                order_old = np.argsort([c["mean"][0] for c in plain[group]["components"]])
                shift = [None] * len(comps)
                for i, j in zip(order_new, order_old):
                    shift[i] = correction[group][j]
            for c, s in zip(comps, shift):
                c["mean"] = (np.array(c["mean"]) + np.array(s)).tolist()
        spec["refined_with"] = [f"refinement of petal_tint_basler{suffix}.json carried over: {correction}"]
        spec["fitted_on"] = f"k-fold fold{k} training frames only"
        json.dump(spec, open(out, "w"), indent=1)
        for group in ("open", "bud"):
            m = sum(c["weight"] * np.array(c["mean"]) for c in spec[group]["components"])
            o = sum(c["weight"] * np.array(c["mean"]) for c in refined[group]["components"])
            print(f"fold{k} {group}: offset u {m[0]:+.3f} v {m[1]:+.3f}  (original u {o[0]:+.3f} v {o[1]:+.3f})")


if __name__ == "__main__":
    main()
