"""Assemble a short demo video from frame sequences and stills, following a cut list.

Each shot is a frame range of a PNG sequence, resampled evenly to its on-screen
duration, or a still held for its duration. Shots are letterboxed onto the
output canvas (stills and plots keep their aspect) and joined with short
cross-fades. No text is drawn.

    python scripts/demo_cut_video.py CUTS.json --out video.mp4

CUTS.json: [{"seq": DIR, "start": 20, "end": 140, "secs": 5}, {"still": PNG, "secs": 6}, ...]
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def fit(img, w, h, bg):
    s = min(w / img.shape[1], h / img.shape[0])
    im = cv2.resize(img, (round(img.shape[1] * s), round(img.shape[0] * s)), interpolation=cv2.INTER_AREA)
    out = np.full((h, w, 3), bg, np.uint8)
    y, x = (h - im.shape[0]) // 2, (w - im.shape[1]) // 2
    out[y:y + im.shape[0], x:x + im.shape[1]] = im
    return out


def shot_frames(shot, fps, w, h):
    n = max(1, round(shot["secs"] * fps))
    if "still" in shot:
        bg = 255 if shot.get("white", True) else 0
        im = fit(cv2.imread(shot["still"]), w, h, bg)
        return [im] * n
    files = sorted(Path(shot["seq"]).glob("frame_*.png"))[shot["start"]:shot["end"] + 1]
    idx = np.linspace(0, len(files) - 1, n).round().astype(int)
    cache = {}
    out = []
    for i in idx:
        if i not in cache:
            cache = {i: fit(cv2.imread(str(files[i])), w, h, 0)}
        out.append(cache[i])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cuts", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--size", type=int, nargs=2, default=(1920, 1080))
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--fade", type=float, default=0.4, help="cross-fade seconds between shots")
    a = ap.parse_args()

    w, h = a.size
    vw = cv2.VideoWriter(str(a.out), cv2.VideoWriter_fourcc(*"mp4v"), a.fps, (w, h))
    nf = round(a.fade * a.fps)
    tail = []
    total = 0
    for k, shot in enumerate(json.load(open(a.cuts))):
        fr = shot_frames(shot, a.fps, w, h)
        if tail:  # blend the held-back end of the previous shot into this one's start
            for i, (p, q) in enumerate(zip(tail, fr[:nf])):
                t = (i + 1) / (nf + 1)
                vw.write(cv2.addWeighted(p, 1 - t, q, t, 0))
            fr = fr[len(tail):]
            total += len(tail)
        tail = fr[-nf:] if nf and len(fr) > 2 * nf else []
        for f in fr[:len(fr) - len(tail)]:
            vw.write(f)
        total += len(fr) - len(tail)
        print(f"shot {k + 1}: {shot.get('seq', shot.get('still'))} {shot['secs']} s")
    for f in tail:
        vw.write(f)
    total += len(tail)
    vw.release()
    print(f"-> {a.out}: {total / a.fps:.1f} s")


if __name__ == "__main__":
    main()
