"""Put the two mesh arms' scores side by side, with the existing baseline.

`test.py` writes COCO metrics per arm; this reads both and prints the
difference, which is the number the experiment was run to get. It also carries
the caveats into the output, because a 15-tile test set will happily report a
difference that a rerun would not reproduce.
"""

import argparse
import json
from pathlib import Path

# Segmentation AP is the headline, but at a 27 px median blossom the mask
# boundary is only a few pixels wide, so bbox AP and AP50 say more about
# whether the detector found the flower at all.
KEYS = [
    ("segm", "AP", "mask AP"),
    ("segm", "AP50", "mask AP50"),
    ("segm", "AP75", "mask AP75"),
    ("bbox", "AP", "box AP"),
    ("bbox", "AP50", "box AP50"),
]


def load(path):
    path = Path(path)
    if not path.exists():
        return None
    data = json.loads(path.read_text())
    # test.py nests the COCOEvaluator output under "results".
    data = data.get("results", data)
    flat = {}
    for task in ("segm", "bbox"):
        block = data.get(task) or data.get(task.upper()) or {}
        if isinstance(block, dict):
            for key, value in block.items():
                flat[(task, key)] = value
    # Some writers flatten to "segm/AP"; accept that too.
    for key, value in data.items():
        if isinstance(value, (int, float)) and "/" in key:
            task, metric = key.split("/", 1)
            flat[(task, metric)] = value
    return flat


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--procedural", required=True)
    parser.add_argument("--artist", required=True)
    args = parser.parse_args()

    proc, art = load(args.procedural), load(args.artist)
    if proc is None or art is None:
        missing = args.procedural if proc is None else args.artist
        raise SystemExit(f"no metrics at {missing}")

    print(f"{'metric':<14}{'procedural':>12}{'artist':>10}{'diff':>10}")
    print("-" * 46)
    for task, key, label in KEYS:
        a, b = proc.get((task, key)), art.get((task, key))
        if a is None or b is None:
            continue
        print(f"{label:<14}{a:>12.2f}{b:>10.2f}{b - a:>+10.2f}")

    print(
        "\nTest set: real_batch/real_test, 15 Basler tiles / 299 instances.\n"
        "Both arms: 8000 iter, batch 8, lr 0.0025, seed 42, no augmentation,\n"
        "identical orchard seed, camera poses and diffuse sky pool.\n"
        "A 15-tile test set is small: treat a difference under a couple of AP\n"
        "points as unresolved rather than as a result.",
    )


if __name__ == "__main__":
    main()
