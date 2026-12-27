"""Few-shot curve table from results/fruitlet/kshot/<arm>_k<k>_r<r>/ (sf99_003-005).

Per arm and k: FEM segm AP and AP50, CMU segm R50, blossom FPs (5 ZED frames, conf >= 0.5 and >= 0.25),
each as mean +- sample std over the draws r that are finished.

    python3 scripts/kshot_table.py [--root results/fruitlet/kshot]
"""
import argparse
import json
import re
import statistics as st
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = re.compile(r"^(\w+?)_k(\d+)_r(\d+)$")


def ms(v):
    if not v:
        return "-"
    return f"{st.mean(v):.1f}" + (f" +- {st.stdev(v):.1f}" if len(v) > 1 else "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=ROOT / "results/fruitlet/kshot")
    a = ap.parse_args()
    rows = defaultdict(lambda: defaultdict(list))
    for d in sorted(a.root.iterdir()):
        m = RUN.match(d.name)
        if not m or not (d / "blossom_fp.json").exists():
            continue
        key = (m.group(1), int(m.group(2)))
        fem = json.load(open(d / "test_fem/metrics.json"))["segm"]
        cmu = json.load(open(d / "test_cmu/metrics.json"))["segm"]
        b = json.load(open(d / "blossom_fp.json"))
        for name, v in (("ap", fem["AP"]), ("ap50", fem["AP50"]), ("r50", cmu["R50"]),
                        ("fp50", b["total_conf050"]), ("fp25", b["total_conf025"])):
            rows[key][name].append(v)
    print("| start | k | n | FEM AP | FEM AP50 | CMU R50 | blossom FP >=0.5 | >=0.25 |")
    print("|---|---|---|---|---|---|---|---|")
    for (arm, k) in sorted(rows, key=lambda x: (x[1], x[0])):
        r = rows[(arm, k)]
        print(f"| {arm} | {k} | {len(r['ap'])} | {ms(r['ap'])} | {ms(r['ap50'])} | {ms(r['r50'])} | {ms(r['fp50'])} | {ms(r['fp25'])} |")


if __name__ == "__main__":
    main()
