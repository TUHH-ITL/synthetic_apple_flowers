"""Slide plots for the 2026-12-16 lab visit (English labels, 16:9 PNG).

1. flower_ap_vs_frames.png: segm AP on held-out real Basler photos vs number of
   real training photos, per start (COCO only, procedural synthetic, mix4
   synthetic). Read from the k-fold test_metrics.json (mean of 3 folds x seeds;
   the two 1- and 3-photo subsets are averaged); drawn for AP and AP50.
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
SUBSETS = [["train_1f_a", "train_1f_b"], ["train_3f", "train_3f_b"], ["train_6f"], ["train_all"]]
STARTS = {"COCO only (no synthetic)": "coco", "Synthetic: procedural": "procedural", "Synthetic: mix4": "mix4"}


def segm(path, metric):
    try:
        return json.load(open(path))["results"]["segm"][metric]
    except (OSError, KeyError, ValueError):
        return None


def curve(init, metric):
    """Mean over folds x seeds per subset; the two 1- and two 3-photo subsets averaged."""
    R, kf = ROOT / "results", ROOT / "results/real_kfold"
    zs = {"procedural": [kf / f"fold{k}_procedural_zeroshot" for k in range(3)],
          "mix4": [R / f"mix4/test_fold{k}_real_test_interior" for k in range(3)]}.get(init, [])
    z = [v for v in (segm((d / "test_real_test_interior" if "zeroshot" in d.name else d) / "test_metrics.json",
                          metric) for d in zs) if v is not None]
    ys = [sum(z) / len(z) if z else None]
    for subs in SUBSETS:
        means = []
        for sub in subs:
            v = [segm(kf / f"fold{k}_{init}_{sub}{sd}/test_real_test_interior/test_metrics.json", metric)
                 for k in range(3) for sd in ("", "_s43", "_s44", "_s45", "_s46")]
            v = [x for x in v if x is not None]
            if v:
                means.append(sum(v) / len(v))
        ys.append(sum(means) / len(means) if means else None)
    return ys


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(TEXT2)
    ax.tick_params(colors=TEXT2, labelsize=15)
    ax.grid(axis="y", color=GRID, linewidth=1)
    ax.set_axisbelow(True)


def flower(out, metric, fname, ylabel, ylim):
    fig, ax = plt.subplots(figsize=(12.8, 7.2), dpi=150)
    style(ax)
    ends = []
    for (name, init), c in zip(STARTS.items(), (BLUE, ORANGE, AQUA)):
        pts = [(x, y) for x, y in zip(X, curve(init, metric)) if y is not None]
        ax.plot(*zip(*pts), color=c, linewidth=2.5, marker="o", markersize=9,
                markeredgecolor="white", markeredgewidth=2, label=name, zorder=3)
        ends.append(pts[-1])
    # end-of-line values, pushed apart so close lines don't print on top of each other
    gap = 0.04 * (ylim[1] - ylim[0])
    placed = []
    for x, y in sorted(ends, key=lambda p: p[1]):
        ty = max(y, placed[-1] + gap) if placed else y
        placed.append(ty)
        ax.annotate(f"{y:.1f}", (x, y), xytext=(x + 0.25, ty), textcoords="data",
                    va="center", fontsize=14, color=TEXT)
    ax.set_xticks(X, ["0", "1", "3", "6", "all (~10)"])
    ax.set_xlim(-0.4, 11.2)
    ax.set_ylim(*ylim)
    ax.set_xlabel("Labelled real photos in training", fontsize=16, color=TEXT)
    ax.set_ylabel(ylabel, fontsize=16, color=TEXT)
    ax.legend(frameon=False, fontsize=15, loc="lower right", labelcolor=TEXT)
    fig.tight_layout()
    fig.savefig(out / fname)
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
    flower(a.out, "AP", "flower_ap_vs_frames.png", "Flower segmentation, mask AP (%)", (10, 40))
    flower(a.out, "AP50", "flower_ap50_vs_frames.png", "Flower segmentation, mask AP50 (%)", (30, 75))
    wood(a.out)
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
