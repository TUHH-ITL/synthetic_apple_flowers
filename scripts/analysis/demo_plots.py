"""Slide plots for the 2026-12-16 lab visit (English labels, 16:9 PNG).

1. flower_ap_vs_frames.png: segm AP on held-out real Basler photos vs number of
   real training photos, per start (COCO only, procedural synthetic, mix4
   synthetic). Values from results/VACATION_SUMMARY.md (mean of 3 folds x seeds;
   the two 1- and 3-photo subsets are averaged).
2. wood_iou_folds.png: wood IoU on held-out real Basler crops, synthetic-only
   wood model vs fine-tuned on the 12-14 hand-labelled frames outside each fold.

    python scripts/analysis/demo_plots.py --out results/demo_2026-12-16/plots
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"

# x = real photos used for fine-tuning ("all" = the ~10 photos outside the test fold)
X = [0, 1, 3, 6, 10]
AP = {
    "COCO only (no synthetic)": [None, (17.7 + 18.6) / 2, (30.9 + 27.4) / 2, 32.3, 34.2],
    "Synthetic: procedural": [16.5, (21.7 + 22.9) / 2, (33.0 + 30.0) / 2, 33.7, 35.4],
    "Synthetic: mix4": [17.5, (23.0 + 24.3) / 2, (34.5 + 31.2) / 2, 34.9, 36.5],
}


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(TEXT2)
    ax.tick_params(colors=TEXT2, labelsize=15)
    ax.grid(axis="y", color=GRID, linewidth=1)
    ax.set_axisbelow(True)


def flower(out):
    fig, ax = plt.subplots(figsize=(12.8, 7.2), dpi=150)
    style(ax)
    for (name, ys), c in zip(AP.items(), (BLUE, ORANGE, AQUA)):
        pts = [(x, y) for x, y in zip(X, ys) if y is not None]
        ax.plot(*zip(*pts), color=c, linewidth=2.5, marker="o", markersize=9,
                markeredgecolor="white", markeredgewidth=2, label=name, zorder=3)
        ax.annotate(f"{pts[-1][1]:.1f}", pts[-1], xytext=(10, 0), textcoords="offset points",
                    va="center", fontsize=14, color=TEXT)
    ax.set_xticks(X, ["0", "1", "3", "6", "all (~10)"])
    ax.set_xlim(-0.4, 11.2)
    ax.set_ylim(10, 40)
    ax.set_xlabel("Labelled real photos in training", fontsize=16, color=TEXT)
    ax.set_ylabel("Flower segmentation, mask AP (%)", fontsize=16, color=TEXT)
    ax.legend(frameon=False, fontsize=15, loc="lower right", labelcolor=TEXT)
    fig.tight_layout()
    fig.savefig(out / "flower_ap_vs_frames.png")
    plt.close(fig)


def wood(out):
    folds = []
    for k in range(3):
        m = {}
        for arm in ("base", "ft"):
            log = ROOT / f"results/wood/real_basler/{arm}_fold{k}/metrics.json"
            m[arm] = json.load(open(log))["real_wood_iou"]
        folds.append(m)
    fig, ax = plt.subplots(figsize=(12.8, 7.2), dpi=150)
    style(ax)
    w = 0.36
    for i, (arm, name, c) in enumerate((("base", "Simulation only", ORANGE),
                                        ("ft", "+ 12–14 real images fine-tuned", BLUE))):
        xs = [k + (i - 0.5) * (w + 0.02) for k in range(3)]
        ys = [f[arm] for f in folds]
        ax.bar(xs, ys, width=w, color=c, label=name, zorder=3)
        for x, y in zip(xs, ys):
            ax.text(x, y + 0.01, f"{y:.2f}", ha="center", va="bottom", fontsize=15, color=TEXT)
    ax.set_xticks(range(3), [f"Test split {k + 1}" for k in range(3)])
    ax.set_ylim(0, 1)
    ax.set_ylabel("Wood segmentation IoU, unseen real images", fontsize=15, color=TEXT)
    ax.legend(frameon=False, fontsize=15, loc="upper left", labelcolor=TEXT, ncol=2)
    fig.tight_layout()
    fig.savefig(out / "wood_iou_folds.png")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=ROOT / "results/demo_2026-12-16/plots")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    flower(a.out)
    wood(a.out)
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
