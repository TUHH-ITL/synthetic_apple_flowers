"""Queue the vacation training series on the shared GPU queue (gpuq, GPU0).

One gpuq job per training run, so a crash costs at most one run and another
session can be handed GPU0 between any two runs. Priorities, lowest first:

  10  real k-fold, seed 42, first-round subsets (1f_a, 1f_b, 3f, all)
  20  synthetic arms retrained with seeds 43 and 44 (error bars)
  30  real k-fold, seed 42, second-round subsets (3f_b, 6f)
  40  real k-fold, seed 43, every subset
  50  per-fold refitted petal tint: render, train, score, fine-tune (--series tint)
  60  synthetic volume x2 / x4: render in 70-pose slices, train, score,
      fine-tune (--series scale)
  70  joint synthetic + real training, plain and real-balanced (--series joint)
  75  input resolution 1024/1280 and R101/X101 backbones, COCO vs synthetic
      start each (--series archres)
  76  domain randomisation: render with --material-dr and wide tint, train,
      score, fine-tune (--series dr)
  77  CUT synthetic-to-real translation per fold: train CUT, translate, train,
      score, fine-tune (--series cut)
  80  Mask2Former: synthetic pretrain, then the k-fold fine-tunes (--series m2f)
  85  per-fold refitted tint for the artist arm (v4 B): 10-pose render slices
      (57 GB each, only with 80 GB free), train, score, fine-tune (--series tintart)
  90  filler, more seeds: seed 44 for coco/procedural/artist, seed 43 for the
      tint, tintart and scale starts (--series seeds)
  93  fine-tuning recipe sweep: lr 1e-3 / 5e-3, 2x iterations, freeze_at 0 / 5,
      COCO and procedural starts (--series sweep)
  95  last filler: seeds 45 and 46 for coco/procedural/artist (--series seeds2)

Within a priority the job name orders the runs (zero-padded counter), so the
cheap single-frame runs come first and a partial series is still a complete
slice. Jobs whose outputs already exist finish in seconds.
"""
import argparse
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GPUQ = "/home/workstation/gpuq/gpuq.py"
STAGE = Path("/home/workstation/gpuq/staging/synthetic_flowers")
KF = "experiments/configs/real_kfold"
SD = "experiments/configs/seeds"

# Light jobs may run on GPU1 too, but only once diss_mk has released it
# (hold/gpu1-released, see /home/workstation/gpuq/gpuq.py); renders stay on GPU0.
HEADER = """#!/bin/bash
# gpuq-gpu: {gpu}
# gpuq-prio: {prio}
# gpuq-owner: synthetic_flowers
# gpuq-ram: {ram}
# gpuq-restart: yes
# gpuq-after: {after}
# gpuq-blockedby: {blockedby}
source {root}/scripts/gpuq_jobs/lib.sh
"""


def kfold_job(name):
    tests = " ".join(f"{KF}/test_{name}_{s}.yaml" for s in ("real_test_interior", "real_test"))
    return f"train_and_test {KF}/train_{name}.yaml {tests}\n"


def seed_job(name):
    tests = " ".join(f"{SD}/test_{name}_{t}.yaml" for t in
                     ("basler_interior", "kfold0_interior", "kfold1_interior", "kfold2_interior"))
    return f"train_and_test {SD}/train_{name}.yaml {tests}\n"


def render_job(out, tint, batch):
    """Render v3 procedural with another tint, then build the batch at v3's size."""
    return f"""render_dataset {out} --orchard results/fair_v3/orchard_procedural.blend --num-images 70 --seed 42 \\
    --scenario basler --full-resolution 5328 4608 --petal-tint {tint}
build_batch {out} {batch} 1830
"""


def tint_series():
    jobs = []
    for k in range(3):
        render = f"tint_render_fold{k}"
        jobs.append((50, render, render_job(f"results/tintfold/ds_fold{k}", f"results/colour/petal_tint_basler_fold{k}.json",
                                            f"data/processed/tintfold{k}_procedural"), {"ram": 50, "blockedby": "bigram"}))
        train = f"tint_train_fold{k}"
        tests = " ".join(f"experiments/configs/tintfold/test_fold{k}_{s}.yaml" for s in ("real_test_interior", "real_test"))
        jobs.append((50, train, f"train_and_test experiments/configs/tintfold/train_fold{k}.yaml {tests}\n",
                     {"after": render}))
        for subset in ["train_1f_a", "train_1f_b", "train_3f", "train_3f_b", "train_6f", "train_all"]:
            jobs.append((50, f"kf_{k}_tint_{subset}", kfold_job(f"fold{k}_tint_{subset}"), {"after": train}))
    return jobs


def series():
    inits = ["coco", "procedural", "artist"]
    jobs = []
    for subset in ["train_1f_a", "train_1f_b", "train_3f", "train_all"]:
        for f in range(3):
            for i in inits:
                jobs.append((10, f"kf_{f}_{i}_{subset}", kfold_job(f"fold{f}_{i}_{subset}"), {}))
    for seed in [43, 44]:
        for arm in ["fair_procedural", "fair_artist", "fair4_B_procedural", "fair4_B_artist",
                    "fair_procedural_recnone", "fair_procedural_recoccluding", "fair4_A_procedural",
                    "fair4_A_artist"]:
            jobs.append((20, f"seed_{arm}_s{seed}", seed_job(f"{arm}_s{seed}"), {}))
    for subset in ["train_3f_b", "train_6f"]:
        for f in range(3):
            for i in inits:
                jobs.append((30, f"kf_{f}_{i}_{subset}", kfold_job(f"fold{f}_{i}_{subset}"), {}))
    for subset in ["train_1f_a", "train_1f_b", "train_3f", "train_3f_b", "train_6f", "train_all"]:
        for f in range(3):
            for i in inits:
                jobs.append((40, f"kf_{f}_{i}_{subset}_s43", kfold_job(f"fold{f}_{i}_{subset}_s43"), {}))
    return jobs


def scale_series():
    jobs = []
    for s in (2, 4):
        poses, out = 70 * s, f"results/scale/ds_x{s}"
        chunks = []
        for start in range(0, poses, 70):
            name = f"scale{s}_render_p{start:03d}"
            chunks.append(name)
            jobs.append((60, name, f"""render_dataset {out}_chunks/p{start:03d} --orchard results/fair_v3/orchard_procedural.blend \\
    --num-images {poses} --pose-range {start} {start + 70} --seed 42 --scenario basler --full-resolution 5328 4608 \\
    --petal-tint results/colour/petal_tint_basler.json
""", {"ram": 50, "blockedby": "bigram"}))
        merge = f"scale{s}_merge"
        chunk_dirs = " ".join(f"{out}_chunks/p{st:03d}" for st in range(0, poses, 70))
        jobs.append((60, merge, f"""[ -f {out}/coco_annotations.json ] || $PY scripts/merge_render_chunks.py --out {out} {chunk_dirs}
$PY scripts/analysis/find_redless_tiles.py {out}
[ -d data/processed/scale{s}_procedural/annotations ] || $PY scripts/build_ab_batch.py --dataset {out} --out data/processed/scale{s}_procedural
""", {"after": " ".join(chunks)}))
        train = f"scale{s}_train"
        tests = " ".join(f"experiments/configs/scale/test_x{s}_fold{k}_{sp}.yaml" for k in range(3)
                         for sp in ("real_test_interior", "real_test"))
        jobs.append((60, train, f"train_and_test experiments/configs/scale/train_x{s}.yaml {tests}\n", {"after": merge}))
        for subset in ["train_1f_a", "train_1f_b", "train_3f", "train_all"]:
            for k in range(3):
                jobs.append((60, f"kf_{k}_scale{s}_{subset}", kfold_job(f"fold{k}_scale{s}_{subset}"), {"after": train}))
    return jobs


def joint_series():
    return [(70, f"kf_{k}_{v}_{subset}", kfold_job(f"fold{k}_{v}_{subset}"), {})
            for subset in ["train_1f_a", "train_1f_b", "train_3f", "train_all"]
            for v in ("joint", "jointbal") for k in range(3)]


def m2f_series():
    C = "experiments/configs/m2f_kfold"
    jobs = []
    for arm in ("procedural", "artist"):
        tests = " ".join(f"{C}/test_pretrain_{arm}_fold{k}_{s}.yaml" for k in range(3)
                         for s in ("real_test_interior", "real_test"))
        jobs.append((80, f"m2f_pretrain_{arm}", f"m2f_train_and_test {C}/train_pretrain_{arm}.yaml {tests}\n", {}))
    for subset in ["train_1f_a", "train_1f_b", "train_3f", "train_all"]:
        for k in range(3):
            for init in ("coco", "procedural", "artist"):
                name = f"fold{k}_{init}_{subset}"
                tests = " ".join(f"{C}/test_{name}_{s}.yaml" for s in ("real_test_interior", "real_test"))
                after = {} if init == "coco" else {"after": f"m2f_pretrain_{init}"}
                jobs.append((80, f"m2f_{name}", f"m2f_train_and_test {C}/train_{name}.yaml {tests}\n", after))
    return jobs


def tintart_series():
    jobs = []
    for k in range(3):
        out, chunks = f"results/tintfold_artist/ds_fold{k}", []
        for start in range(0, 70, 10):
            name = f"tintart_render_fold{k}_p{start:02d}"
            chunks.append(name)
            jobs.append((85, name, f"""render_dataset {out}_chunks/p{start:02d} --orchard results/fair_v4/orchard_artist.blend \\
    --num-images 70 --pose-range {start} {start + 10} --seed 42 --scenario basler --full-resolution 5328 4608 \\
    --hdri-pool basler_polyhaven --petal-tint results/colour/petal_tint_basler_artist_fold{k}.json
""", {"ram": 80, "blockedby": "bigram"}))
        merge = f"tintart_merge_fold{k}"
        dirs = " ".join(f"{out}_chunks/p{st:02d}" for st in range(0, 70, 10))
        jobs.append((85, merge, f"""[ -f {out}/coco_annotations.json ] || $PY scripts/merge_render_chunks.py --out {out} {dirs}
$PY scripts/analysis/find_redless_tiles.py {out}
build_batch {out} data/processed/tintfold{k}_artist 1606
""", {"after": " ".join(chunks)}))
        train = f"tintart_train_fold{k}"
        tests = " ".join(f"experiments/configs/tintfold/test_fold{k}_artist_{sp}.yaml"
                         for sp in ("real_test_interior", "real_test"))
        jobs.append((85, train, f"train_and_test experiments/configs/tintfold/train_fold{k}_artist.yaml {tests}\n",
                     {"after": merge}))
        for subset in ["train_1f_a", "train_1f_b", "train_3f", "train_3f_b", "train_6f", "train_all"]:
            jobs.append((85, f"kf_{k}_tintart_{subset}", kfold_job(f"fold{k}_tintart_{subset}"), {"after": train}))
    return jobs


def seeds_series():
    jobs = []
    for subset in ["train_1f_a", "train_1f_b", "train_3f", "train_3f_b", "train_6f", "train_all"]:
        for k in range(3):
            for i in ("coco", "procedural", "artist"):
                jobs.append((90, f"kf_{k}_{i}_{subset}_s44", kfold_job(f"fold{k}_{i}_{subset}_s44"), {}))
    # These starts are trained by other series; wait for those jobs by their queue names.
    start_job = {"tint": (tint_series, "tint_train_fold{k}"), "tintart": (tintart_series, "tintart_train_fold{k}"),
                 "scale2": (scale_series, "scale2_train"), "scale4": (scale_series, "scale4_train")}
    for subset in ["train_1f_a", "train_1f_b", "train_3f", "train_all"]:
        for k in range(3):
            for i, (fn, job) in start_job.items():
                jobs.append((92, f"kf_{k}_{i}_{subset}_s43", kfold_job(f"fold{k}_{i}_{subset}_s43"),
                             {"after_external": full_names(fn)[job.format(k=k)]}))
    return jobs


def seeds2_series():
    return [(95, f"kf_{k}_{i}_{subset}_s{seed}", kfold_job(f"fold{k}_{i}_{subset}_s{seed}"), {})
            for seed in (45, 46)
            for subset in ["train_1f_a", "train_1f_b", "train_3f", "train_3f_b", "train_6f", "train_all"]
            for k in range(3) for i in ("coco", "procedural", "artist")]


def sweep_series():
    return [(93, f"kf_{k}_{i}_{subset}_{v}", kfold_job(f"fold{k}_{i}_{subset}_{v}"), {})
            for v in ("lr1e3", "lr5e3", "it2x", "frz0", "frz5")
            for subset in ["train_1f_a", "train_1f_b", "train_3f", "train_3f_b", "train_6f", "train_all"]
            for k in range(3) for i in ("coco", "procedural")]


def archres_series():
    C = "experiments/configs/archres"
    jobs = []
    for v in ("r50_1024", "r101", "r50_1280", "x101"):
        pre = f"{v}_syn_pretrain"
        tests = " ".join(f"{C}/test_{pre}_fold{k}_{s}.yaml" for k in range(3) for s in ("real_test_interior", "real_test"))
        jobs.append((75, f"archres_{pre}", f"train_and_test {C}/train_{pre}.yaml {tests}\n", {}))
        for subset in ["train_1f_a", "train_1f_b", "train_3f", "train_all"]:
            for k in range(3):
                for init in ("coco", "syn"):
                    name = f"fold{k}_{v}_{init}_{subset}"
                    tests = " ".join(f"{C}/test_{name}_{s}.yaml" for s in ("real_test_interior", "real_test"))
                    jobs.append((75, f"archres_{name}", f"train_and_test {C}/train_{name}.yaml {tests}\n",
                                 {"after": f"archres_{pre}"} if init == "syn" else {}))
    return jobs


def dr_series():
    out = "results/dr/ds"
    render = f"""render_dataset {out} --orchard results/fair_v3/orchard_procedural.blend --num-images 70 --seed 42 \\
    --scenario basler --full-resolution 5328 4608 --petal-tint results/colour/petal_tint_dr.json --material-dr \\
    --hdri-pool basler_polyhaven --exposure-range 0.7 2.2
build_batch {out} data/processed/dr_procedural 1830
"""
    tests = " ".join(f"experiments/configs/dr/test_fold{k}_{s}.yaml" for k in range(3)
                     for s in ("real_test_interior", "real_test"))
    jobs = [(76, "dr_render", render, {"ram": 50, "blockedby": "bigram", "after_external": "sf03_smoke_dr"}),
            (76, "dr_train", f"train_and_test experiments/configs/dr/train.yaml {tests}\n", {"after": "dr_render"})]
    for subset in ["train_1f_a", "train_1f_b", "train_3f", "train_3f_b", "train_6f", "train_all"]:
        for k in range(3):
            jobs.append((76, f"kf_{k}_dr_{subset}", kfold_job(f"fold{k}_dr_{subset}"), {"after": "dr_train"}))
    return jobs


def cut_series():
    jobs = []
    for k in range(3):
        tests = " ".join(f"experiments/configs/cut/test_fold{k}_{s}.yaml" for s in ("real_test_interior", "real_test"))
        jobs.append((77, f"cut_translate_fold{k}", f"cut_fold {k}\n", {"after_external": "sf04_smoke_cut"}))
        jobs.append((77, f"cut_train_fold{k}", f"train_and_test experiments/configs/cut/train_fold{k}.yaml {tests}\n",
                     {"after": f"cut_translate_fold{k}"}))
        for subset in ["train_1f_a", "train_1f_b", "train_3f", "train_3f_b", "train_6f", "train_all"]:
            jobs.append((77, f"kf_{k}_cut_{subset}", kfold_job(f"fold{k}_cut_{subset}"), {"after": f"cut_train_fold{k}"}))
    return jobs


def realtex_series():
    jobs = []
    for k in range(3):
        render = f"realtex_render_fold{k}"
        jobs.append((5, render, f"""render_dataset results/realtex/ds_fold{k} --orchard results/fair_v3/orchard_procedural.blend \\
    --num-images 70 --seed 42 --scenario basler --full-resolution 5328 4608 \\
    --petal-texture-atlas results/realtex/atlas_fold{k}.png
build_batch results/realtex/ds_fold{k} data/processed/realtex{k}_procedural 1830
""", {"ram": 50, "blockedby": "bigram", "after_external": "sf01_smoke_realtex"}))
        train = f"realtex_train_fold{k}"
        tests = " ".join(f"experiments/configs/realtex/test_fold{k}_{s}.yaml" for s in ("real_test_interior", "real_test"))
        jobs.append((5, train, f"train_and_test experiments/configs/realtex/train_fold{k}.yaml {tests}\n",
                     {"after": render}))
        for seed in ("", "_s43"):
            for subset in ["train_1f_a", "train_1f_b", "train_3f", "train_3f_b", "train_6f", "train_all"]:
                jobs.append((5, f"kf_{k}_realtex_{subset}{seed}", kfold_job(f"fold{k}_realtex_{subset}{seed}"),
                             {"after": train}))
    return jobs


TINT = "--petal-tint results/colour/petal_tint_basler.json"


def scenedr_series(arm="scenedr", tint="", prio=5):
    """v3 procedural with a random bark per tree and pose and randomised leaves."""
    jobs = [(prio, f"{arm}_render", f"""render_dataset results/{arm}/ds --orchard results/fair_v3/orchard_procedural.blend \\
    --num-images 70 --seed 42 --scenario basler --full-resolution 5328 4608 \\
    --bark-library assets/bark_library --leaf-dr {tint}
build_batch results/{arm}/ds data/processed/{arm}_procedural 1830
""", {"ram": 50, "blockedby": "bigram", "after_external": "sf01_smoke_scenedr"})]
    jobs += mix_series(arm, prio=prio)
    jobs[1] = (*jobs[1][:3], {"after": f"{arm}_render"})
    return jobs


def treedr_series(arm="treedr", tint="", prio=5):
    """Gnarlier trees (--tree-dr) with blown-out skies on 20 % of poses: real
    tiles clip 7.5 % of pixels against 4 % synthetic, and a smoke pose at x11
    clipped 30 %, so 40 % of poses overshot the real share.

    Eight trees, built as four 1x2 orchards (tree-shape offsets 0/2/4/6): one
    8-tree scene with 70 clusters per tree takes Blender hours to build, as
    object creation slows with the object count. The 70 baseline poses are
    split over the four orchards and the chunks merged."""
    cuts = [0, 18, 35, 53, 70]
    jobs, chunks = [], []
    for i, off in enumerate((0, 2, 4, 6)):
        name = f"{arm}_render_o{off}"
        chunks.append(name)
        jobs.append((prio, name, f"""render_dataset results/{arm}/ds_chunks/o{off} --orchard results/treedr/orchard_o{off}.blend \\
    --num-images 70 --pose-range {cuts[i]} {cuts[i + 1]} --seed 42 --scenario basler --full-resolution 5328 4608 --sky-blowout 0.2 {tint}
""", {"ram": 50, "blockedby": "bigram", "after_external": "sf01_smoke_treedr"}))
    chunk_dirs = " ".join(f"results/{arm}/ds_chunks/o{off}" for off in (0, 2, 4, 6))
    jobs.append((prio, f"{arm}_merge", f"""[ -f results/{arm}/ds/coco_annotations.json ] || $PY scripts/merge_render_chunks.py --out results/{arm}/ds {chunk_dirs}
build_batch results/{arm}/ds data/processed/{arm}_procedural 1830
""", {"ram": 20, "after": " ".join(chunks)}))
    first = len(jobs)
    jobs += mix_series(arm, prio=prio)
    jobs[first] = (*jobs[first][:3], {"after": f"{arm}_merge"})
    return jobs


def realbg_series(arm="realbg", tint="", prio=5):
    """v3 procedural rendered with a transparent sky, composited per fold over
    that fold's inpainted real training tiles (scripts/real_backgrounds.py)."""
    jobs = [(prio, f"{arm}_render", f"""render_dataset results/{arm}/ds --orchard results/fair_v3/orchard_procedural.blend \\
    --num-images 70 --seed 42 --scenario basler --full-resolution 5328 4608 --transparent-bg {tint}
""", {"ram": 50, "blockedby": "bigram", "after_external": "sf01_smoke_realbg"})]
    for k in range(3):
        build = f"{arm}_build_fold{k}"
        jobs.append((prio, build, f"""[ -f results/{arm}/ds_fold{k}/.done ] || {{ rm -rf results/{arm}/ds_fold{k} && \\
  $PY scripts/real_backgrounds.py composite --render results/{arm}/ds --backgrounds results/realbg/bg_fold{k} \\
    --out results/{arm}/ds_fold{k} --seed {k} && touch results/{arm}/ds_fold{k}/.done; }}
build_batch results/{arm}/ds_fold{k} data/processed/{arm}{k}_procedural 1830
""", {"ram": 20, "after": f"{arm}_render"}))
        train = f"{arm}_train_fold{k}"
        tests = " ".join(f"experiments/configs/{arm}/test_fold{k}_{s}.yaml" for s in ("real_test_interior", "real_test"))
        jobs.append((prio, train, f"train_and_test experiments/configs/{arm}/train_fold{k}.yaml {tests}\n",
                     {"after": build}))
        for seed in ("", "_s43"):
            for subset in ["train_1f_a", "train_1f_b", "train_3f", "train_3f_b", "train_6f", "train_all"]:
                jobs.append((prio, f"kf_{k}_{arm}_{subset}{seed}", kfold_job(f"fold{k}_{arm}_{subset}{seed}"),
                             {"after": train}))
    return jobs


def mix_series(arm="mix", prio=6):
    tests = " ".join(f"experiments/configs/{arm}/test_fold{k}_{s}.yaml" for k in range(3)
                     for s in ("real_test_interior", "real_test"))
    jobs = [(prio, f"{arm}_train", f"train_and_test experiments/configs/{arm}/train.yaml {tests}\n", {})]
    for seed in ("", "_s43"):
        for subset in ["train_1f_a", "train_1f_b", "train_3f", "train_3f_b", "train_6f", "train_all"]:
            for k in range(3):
                jobs.append((prio, f"kf_{k}_{arm}_{subset}{seed}", kfold_job(f"fold{k}_{arm}_{subset}{seed}"),
                             {"after": f"{arm}_train"}))
    return jobs


def mix4_series():
    """4x procedural + both artist batches, against the 4x procedural scale arm."""
    return mix_series("mix4", prio=4)


def orin_series():
    """R50 at 1024 px from the 4x synthetic start, plain and PointRend mask head."""
    C = "experiments/configs/archres"
    jobs = []
    for v, inits in (("r50_1024_s4", ("syn",)), ("pr_1024_s4", ("coco", "syn"))):
        pre = f"{v}_syn_pretrain"
        tests = " ".join(f"{C}/test_{pre}_fold{k}_{s}.yaml" for k in range(3) for s in ("real_test_interior", "real_test"))
        jobs.append((7, f"archres_{pre}", f"train_and_test {C}/train_{pre}.yaml {tests}\n",
                     {"after_external": "sf01_smoke_pointrend"}))
        for subset in ["train_1f_a", "train_1f_b", "train_3f", "train_all"]:
            for k in range(3):
                for init in inits:
                    name = f"fold{k}_{v}_{init}_{subset}"
                    tests = " ".join(f"{C}/test_{name}_{s}.yaml" for s in ("real_test_interior", "real_test"))
                    jobs.append((7, f"archres_{name}", f"train_and_test {C}/train_{name}.yaml {tests}\n",
                                 {"after": f"archres_{pre}"} if init == "syn" else
                                 {"after_external": "sf01_smoke_pointrend"}))
    return jobs


def full_names(fn):
    return {name: f"sf{prio:02d}_{n:03d}_{name}" for n, (prio, name, _, _) in enumerate(fn())}


SERIES = {"treedr": treedr_series, "realbg": realbg_series, "scenedr": scenedr_series, "realtex": realtex_series, "mix": mix_series, "mix4": mix4_series, "orin": orin_series, "training": series, "m2f": m2f_series, "tintart": tintart_series, "seeds": seeds_series, "seeds2": seeds2_series, "sweep": sweep_series, "archres": archres_series, "dr": dr_series, "cut": cut_series, "tint": tint_series, "scale": scale_series, "joint": joint_series,
          # The first scenedr/realbg/treedr renders left out the petal tint every other
          # arm uses (magenta buds); these rerun them with it, behind the wood model.
          "scenedr_tinted": lambda: scenedr_series("scenedr_tinted", TINT, prio=6),
          "realbg_tinted": lambda: realbg_series("realbg_tinted", TINT, prio=6),
          "treedr_tinted": lambda: treedr_series("treedr_tinted", TINT, prio=6)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--series", choices=sorted(SERIES), default="training")
    args = ap.parse_args()
    STAGE.mkdir(parents=True, exist_ok=True)
    jobs = SERIES[args.series]()
    full = full_names(SERIES[args.series])
    for prio, name, body, opts in jobs:
        after = " ".join([full[a] for a in opts.get("after", "").split()] + opts.get("after_external", "").split())
        path = STAGE / f"{full[name]}.sh"
        ram = opts.get("ram", 20)
        path.write_text(HEADER.format(prio=prio, root=ROOT, ram=ram, gpu="any" if ram <= 20 else 0, after=after,
                                      blockedby=opts.get("blockedby", "")) + body)
        name = full[name]
        if args.dry_run:
            print(prio, name)
        else:
            subprocess.run(["python3", GPUQ, "submit", str(path)], check=False)


if __name__ == "__main__":
    main()
