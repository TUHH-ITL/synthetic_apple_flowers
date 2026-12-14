"""Collect every result of the vacation queue into one Markdown page.

Reads the test_metrics.json files the queued runs write and lays them out as
the questions they answer: real-data k-fold curves per start (Mask R-CNN and
Mask2Former), the synthetic models untouched, seed spread of the synthetic
arms, and queue progress. Safe to run at any time; missing runs show as '-'.

    python scripts/analysis/summarize_vacation.py   # -> results/VACATION_SUMMARY.md
"""
import json
import re
import statistics
import subprocess
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/VACATION_SUMMARY.md"
SUBSETS = ["train_1f_a", "train_1f_b", "train_3f", "train_3f_b", "train_6f", "train_all"]
FRAMES = {"train_1f_a": "1", "train_1f_b": "1", "train_3f": "3", "train_3f_b": "3", "train_6f": "6", "train_all": "all"}


def segm(path):
    try:
        return json.load(open(path))["results"]["segm"]["AP"]
    except (OSError, KeyError, ValueError):
        return None


def fmt(values):
    values = [v for v in values if v is not None]
    if not values:
        return "-"
    if len(values) == 1:
        return f"{values[0]:.1f}"
    return f"{statistics.mean(values):.1f} ±{statistics.stdev(values):.1f} (n={len(values)})"


def kfold_table(root, inits, zeroshot, seeds=("", "_s43", "_s44", "_s45", "_s46")):
    """Rows: start; columns: training subset; cell: mean over folds (and seeds)."""
    lines = ["| start | 0 frames | " + " | ".join(f"{s.replace('train_', '')} ({FRAMES[s]})" for s in SUBSETS) + " |",
             "|---" * (len(SUBSETS) + 2) + "|"]
    for init in inits:
        zs = [segm(p) for p in zeroshot(init)] if zeroshot(init) else []
        cells = []
        for subset in SUBSETS:
            vals = [segm(root / f"fold{k}_{init}_{subset}{s}/test_real_test_interior/test_metrics.json")
                    for k in range(3) for s in seeds]
            cells.append(fmt(vals))
        lines.append(f"| {init} | {fmt(zs)} | " + " | ".join(cells) + " |")
    return lines


def per_fold(root, inits, subset):
    lines = [f"| start | fold 0 | fold 1 | fold 2 |", "|---|---|---|---|"]
    for init in inits:
        lines.append(f"| {init} | " + " | ".join(
            fmt([segm(root / f"fold{k}_{init}_{subset}{s}/test_real_test_interior/test_metrics.json")
                 for s in ("", "_s43", "_s44", "_s45", "_s46")]) for k in range(3)) + " |")
    return lines


def main():
    R = ROOT / "results"
    kf = R / "real_kfold"
    zs = {
        "coco": lambda i: [],
        "procedural": lambda i: [kf / f"fold{k}_procedural_zeroshot/test_real_test_interior/test_metrics.json" for k in range(3)],
        "artist": lambda i: [kf / f"fold{k}_artist_zeroshot/test_real_test_interior/test_metrics.json" for k in range(3)],
        "tintart": lambda i: [R / f"tintfold_artist/fold{k}/test_real_test_interior/test_metrics.json" for k in range(3)],
        "tint": lambda i: [R / f"tintfold/fold{k}/test_real_test_interior/test_metrics.json" for k in range(3)],
        "scale2": lambda i: [R / f"scale/x2/test_fold{k}_real_test_interior/test_metrics.json" for k in range(3)],
        "scale4": lambda i: [R / f"scale/x4/test_fold{k}_real_test_interior/test_metrics.json" for k in range(3)],
        "dr": lambda i: [R / f"dr/test_fold{k}_real_test_interior/test_metrics.json" for k in range(3)],
        "cut": lambda i: [R / f"cut/fold{k}/test_real_test_interior/test_metrics.json" for k in range(3)],
        "joint": lambda i: [], "jointbal": lambda i: [],
    }
    for v in ("mix", "mix4", "scenedr", "treedr", "scenedr_tinted", "treedr_tinted"):
        zs[v] = lambda i, v=v: [R / f"{v}/test_fold{k}_real_test_interior/test_metrics.json" for k in range(3)]
    for v in ("realtex", "realbg", "realbg_tinted"):
        zs[v] = lambda i, v=v: [R / f"{v}/fold{k}/test_real_test_interior/test_metrics.json" for k in range(3)]
    out = [f"# Vacation queue results", "",
           f"Updated {datetime.now():%Y-%m-%d %H:%M}. Segm AP on each fold's real_test_interior, mean over the "
           "3 time-block folds (and over seeds where a run was repeated), ± sample sd. '0 frames' is the synthetic "
           "model untouched. Folds: 0 = 004973-005037 (old test frames), 1 = 003550-003637, 2 = 003663-003717 + "
           "005849/005907.", "",
           "## Mask R-CNN: real frames needed, per start", ""]
    out += kfold_table(kf, list(zs), lambda i: zs[i](i))
    out += ["", "Joint rows train on synthetic and real at once (no fine-tuning step); 'jointbal' repeats the real "
            "tiles to match the synthetic count.", "", "### Per fold, single frame (1f_a)", ""]
    out += per_fold(kf, list(zs), "train_1f_a")
    ar = R / "archres"
    out += ["", "## Resolution and backbone (Mask R-CNN), COCO vs synthetic start", "",
            "Segm AP as above; last column is inference speed on the fold test tiles (tiles/s, single 4090).", ""]
    for v in ("r50_1024", "r50_1280", "r101", "x101"):
        out += [f"### {v}", ""]
        out += kfold_table(ar, [f"{v}_coco", f"{v}_syn"],
                           lambda i: [] if i.endswith("coco") else
                           [ar / f"{v}_syn_pretrain/test_fold{k}_real_test_interior/test_metrics.json"
                            for k in range(3)], seeds=("",))
        fps = []
        for p in ar.glob(f"fold*_{v}_*/test_real_test_interior/test_metrics.json"):
            try:
                fps.append(json.load(open(p))["system_metrics"]["fps"])
            except (OSError, KeyError, ValueError):
                pass
        out += ["", f"speed: {fmt(fps)} tiles/s", ""]
    m2 = R / "m2f_kfold"
    out += ["", "## Mask2Former (Swin-B): same question", ""]
    out += kfold_table(m2, ["coco", "procedural", "artist"],
                       lambda i: [] if i == "coco" else
                       [m2 / f"pretrain_{i}/test_fold{k}_real_test_interior/test_metrics.json" for k in range(3)],
                       seeds=("",))
    out += ["", "## Synthetic arms, seed spread (no real data)", "",
            "| arm | old test split (s42 = original run) | k-fold folds, mean |", "|---|---|---|"]
    originals = {"fair_procedural": "fair_basler_procedural", "fair_artist": "fair_basler_artist",
                 "fair4_A_procedural": "fair4_basler_A_procedural", "fair4_A_artist": "fair4_basler_A_artist",
                 "fair4_B_procedural": "fair4_basler_B_procedural", "fair4_B_artist": "fair4_basler_B_artist",
                 "fair_procedural_recnone": "fair_basler_procedural_recnone",
                 "fair_procedural_recoccluding": "fair_basler_procedural_recoccluding",
                 "fair_artist_recnone": "fair_basler_artist_recnone",
                 "fair_artist_recoccluding": "fair_basler_artist_recoccluding"}
    for arm, orig in originals.items():
        old = [segm(R / orig / "test_on_real_interior/test_metrics.json")]
        old += [segm(R / f"seeds/{arm}_s{s}/test_basler_interior/test_metrics.json") for s in (43, 44)]
        folds = [segm(R / f"seeds/{arm}_s{s}/test_kfold{k}_interior/test_metrics.json")
                 for s in (43, 44) for k in range(3)]
        out.append(f"| {arm} | {fmt(old)} | {fmt(folds)} |")
    try:
        status = subprocess.run(["python3", "/home/workstation/gpuq/gpuq.py", "status"], capture_output=True,
                                text=True, timeout=60).stdout
        queued = re.findall(r"^\s+\d+ gpu=0\s+synthetic_flowers", status, re.M)
        failed = re.findall(r"FAILED (\S+)", status)
        out += ["", "## Queue", "", f"{len(queued)} of my jobs still waiting; failed: {', '.join(failed) or 'none'}.",
                "", "```", status.strip(), "```"]
    except Exception as e:  # the summary must not die on the queue
        out += ["", f"queue status unavailable: {e}"]
    OUT.write_text("\n".join(out) + "\n")
    print(f"-> {OUT}")


if __name__ == "__main__":
    main()
