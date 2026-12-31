"""Train a binary wood (trunk + branches + twigs) segmenter for the thinning arm.

The arm's obstacle map is built from the wrist depth camera; only wood is a
hard obstacle, so the map keeps the pixels this model calls wood. Training data
is a `generate_dataset.py --scenario wrist --wood-masks` render: images/<i>.png
next to wood_masks/<i>.png (255 = wood). Validation is split off by camera pose
(tile_metadata.json), so near-duplicate frames never straddle the split.

Model: SegFormer (HF transformers), ADE20K-pretrained, 2 labels. Thin, long
structures suit dense semantic segmentation better than instance masks. Loss is
cross-entropy plus soft Dice on the wood class, computed at full input size.

The output dir holds the save_pretrained weights, wood_segformer.yaml (the
oskar_detection model file: preprocessing the inference side must repeat) and
metrics.json.

    python scripts/train_wood_segformer.py --data DS [DS ...] --out DIR [--iters 20000]

Real frames (build_real_wood_masks.py: images/ + wood_masks/, 255 wood, 0 not
wood, 128 ignored) can be added with --real, repeated --real-repeat times per
epoch. With --real-folds K --fold k the real frames are split by source frame
(the Basler crops of one photo stay together) and fold k is the validation set;
the checkpoint is then picked on real validation IoU. --init starts from an
earlier model's weights instead of the ADE20K checkpoint.

--classes obstacle trains the 4-class obstacle segmenter (0 background, 1 wood,
2 post, 3 wire): renders from generate_dataset.py --obstacle-masks
(obstacle_masks/, 255 = HDRI backdrop) and real frames from
build_real_wood_masks.py --classes obstacle (labels/, 255 = ignore). --real-val
DIR [DIR ...] gives a fixed real test set instead of folds. Dice covers the
three obstacle classes; metrics are per-class IoU, mIoU over them and wire
recall; the checkpoint is picked on real mIoU.
"""
import argparse
import json
import math
import random
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

BASE = "nvidia/segformer-b2-finetuned-ade-512-512"
MEAN = np.array([0.485, 0.456, 0.406], np.float32)  # ImageNet, RGB
STD = np.array([0.229, 0.224, 0.225], np.float32)
IGNORE = 255
CLASSES = {"wood": ["background", "wood"], "obstacle": ["background", "wood", "post", "wire"]}
MODE = "wood"  # set from --classes in main()
THIN = (0.0, 0)  # (extra CE weight, opening kernel in input px) for thin wood; set from --thin-weight in main()


def frames(ds, val_frac, seed):
    """(image, mask) path pairs of one render, split by camera pose."""
    ds = Path(ds)
    meta = json.load(open(ds / "tile_metadata.json"))["tiles"]
    poses = sorted({t["pose_idx"] for t in meta})
    rng = random.Random(seed)
    n_val = max(1, round(val_frac * len(poses))) if val_frac > 0 else 0
    val_poses = set(rng.sample(poses, n_val))
    train, val = [], []
    for i, t in enumerate(meta):
        pair = (ds / "images" / f"{i:06d}.png",
                ds / ("obstacle_masks" if MODE == "obstacle" else "wood_masks") / f"{i:06d}.png")
        if pair[0].exists() and pair[1].exists():
            (val if t["pose_idx"] in val_poses else train).append(pair)
    return train, val


def real_frames(dirs, folds, fold):
    """(image, mask) pairs of hand-labelled real frames; split into folds by source frame."""
    pairs = []
    for d in dirs:
        d = Path(d)
        for m in sorted((d / ("labels" if MODE == "obstacle" else "wood_masks")).glob("*.png")):
            img = next((d / "images").glob(m.stem + ".*"), None)
            if img is not None:
                pairs.append((img, m))
    if folds <= 1:
        return pairs, []
    # basler_<frame>_<k>_y.._x..: crops of one photo share <frame>.
    groups = sorted({p[0].stem.split("_")[1] for p in pairs})
    val_groups = {g for i, g in enumerate(groups) if i % folds == fold}
    return ([p for p in pairs if p[0].stem.split("_")[1] not in val_groups],
            [p for p in pairs if p[0].stem.split("_")[1] in val_groups])


class WoodSet(torch.utils.data.Dataset):
    def __init__(self, pairs, size, train, backdrop=IGNORE, real=False):
        self.pairs, self.size, self.train = pairs, size, train  # size = (w, h)
        # Middle mask value: HDRI backdrop in renders, "ignore" in real labels.
        self.backdrop = IGNORE if real else backdrop

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, i):
        img = cv2.cvtColor(cv2.imread(str(self.pairs[i][0]), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        raw = cv2.imread(str(self.pairs[i][1]), cv2.IMREAD_GRAYSCALE)
        # 255 wood, 0 other mesh, 127 HDRI backdrop (ignored, or not-wood with
        # --backdrop background).
        if MODE == "obstacle":  # 0-3 classes, 255 backdrop (render) or ignore (real)
            mask = np.where(raw == 255, self.backdrop, raw).astype(np.uint8)
        else:
            mask = np.where(raw > 191, 1, np.where(raw < 64, 0, self.backdrop)).astype(np.uint8)
        w, h = self.size
        if self.train:
            # Random scale crop (0.5-1 of the frame, aspect kept), flips, and
            # photometric jitter: the real wrist exposure is unknown yet.
            # Crops take the input aspect, so square real crops are not squashed.
            s = random.uniform(0.5, 1.0)
            H, W = img.shape[:2]
            ch = int(min(H, W * h / w) * s)
            cw = int(ch * w / h)
            y, x = random.randint(0, img.shape[0] - ch), random.randint(0, img.shape[1] - cw)
            img, mask = img[y:y + ch, x:x + cw], mask[y:y + ch, x:x + cw]
            if random.random() < 0.5:
                img, mask = img[:, ::-1], mask[:, ::-1]
            img = img.astype(np.float32)
            # Exposure: log-uniform gain down to 1/4 (shaded canopy interiors,
            # as in the Isaac wrist frames), gamma, offset.
            img = 255.0 * (img / 255.0) ** random.uniform(0.8, 1.6)
            img = img * math.exp(random.uniform(math.log(0.25), math.log(1.4))) + random.uniform(-15, 15)
            img = img * np.random.uniform(0.9, 1.1, 3)  # white balance
            gray = img.mean(2, keepdims=True)
            img = gray + (img - gray) * random.uniform(0.7, 1.3)  # saturation
            if random.random() < 0.3:
                img = cv2.GaussianBlur(img, (0, 0), random.uniform(0.5, 1.5))
            img = np.clip(img + np.random.normal(0, random.uniform(0, 6), img.shape), 0, 255)
        img = cv2.resize(np.ascontiguousarray(img).astype(np.float32), (w, h), interpolation=cv2.INTER_AREA)
        mask = cv2.resize(np.ascontiguousarray(mask), (w, h), interpolation=cv2.INTER_NEAREST)
        img = (img / 255.0 - MEAN) / STD
        return torch.from_numpy(img.transpose(2, 0, 1).copy()), torch.from_numpy(mask.astype(np.int64))


def loss_fn(logits, target):
    logits = F.interpolate(logits, size=target.shape[-2:], mode="bilinear", align_corners=False)
    valid = (target != IGNORE).float()
    if THIN[0] > 0:
        # Thin wood (twigs) = wood pixels removed by a morphological opening
        # with a k x k kernel, i.e. structures narrower than k input pixels.
        k = THIN[1]
        wood = (target == 1).float()[:, None]
        opened = F.max_pool2d(-F.max_pool2d(-wood, k, 1, k // 2), k, 1, k // 2)
        w = 1 + THIN[0] * (wood - opened).clamp(min=0)[:, 0]
        ce_px = F.cross_entropy(logits, target, ignore_index=IGNORE, reduction="none")
        ce = (ce_px * w * valid).sum() / (w * valid).sum().clamp(min=1)
    else:
        ce = F.cross_entropy(logits, target, ignore_index=IGNORE)
    prob = logits.softmax(1)
    dice = 0.0
    fg = range(1, logits.shape[1])
    for c in fg:
        p = prob[:, c] * valid
        t = (target == c).float()
        dice = dice + 1 - (2 * (p * t).sum() + 1) / (p.sum() + t.sum() + 1)
    return ce + dice / len(fg), logits


@torch.no_grad()
def evaluate(model, loader, dev):
    model.eval()
    if MODE == "obstacle":
        return evaluate_multi(model, loader, dev)
    inter = union = tp = fp = fn = 0
    for img, mask in loader:
        img, mask = img.to(dev), mask.to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
            logits = model(pixel_values=img).logits
        pred = F.interpolate(logits.float(), size=mask.shape[-2:], mode="bilinear").argmax(1) == 1
        gt = mask == 1
        pred &= mask != IGNORE
        inter += (pred & gt).sum().item()
        union += (pred | gt).sum().item()
        tp += (pred & gt).sum().item()
        fp += (pred & ~gt).sum().item()  # pred is already masked to labelled pixels
        fn += (~pred & gt).sum().item()
    model.train()
    return {"wood_iou": inter / max(union, 1), "precision": tp / max(tp + fp, 1), "recall": tp / max(tp + fn, 1)}


def evaluate_multi(model, loader, dev):
    names = CLASSES[MODE]
    n = len(names)
    conf = torch.zeros(n, n, dtype=torch.int64, device=dev)  # gt x pred
    for img, mask in loader:
        img, mask = img.to(dev), mask.to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
            logits = model(pixel_values=img).logits
        pred = F.interpolate(logits.float(), size=mask.shape[-2:], mode="bilinear").argmax(1)
        v = mask != IGNORE
        conf += torch.bincount(mask[v] * n + pred[v], minlength=n * n).view(n, n)
    model.train()
    conf = conf.double()
    tp = conf.diag()
    iou = tp / (conf.sum(0) + conf.sum(1) - tp).clamp(min=1)
    m = {f"{names[c]}_iou": iou[c].item() for c in range(1, n)}
    m["miou"] = sum(m.values()) / (n - 1)
    rec = tp / conf.sum(1).clamp(min=1)
    prec = tp / conf.sum(0).clamp(min=1)
    for c in range(1, n):
        m[f"{names[c]}_recall"], m[f"{names[c]}_precision"] = rec[c].item(), prec[c].item()
    return m


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--base", default=BASE)
    ap.add_argument("--size", type=int, nargs=2, default=(960, 600), help="input w h (half the 1920x1200 wrist frame)")
    ap.add_argument("--iters", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=6e-5)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--real", nargs="*", default=[], help="build_real_wood_masks.py output dirs")
    ap.add_argument("--real-repeat", type=int, default=20)
    ap.add_argument("--real-folds", type=int, default=1)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--real-val-size", type=int, nargs=2, default=(768, 768))
    ap.add_argument("--init", help="weights dir of an earlier model to fine-tune")
    ap.add_argument("--classes", choices=sorted(CLASSES), default="wood")
    ap.add_argument("--real-val", nargs="*", default=[], help="fixed real test dirs (instead of --real-folds)")
    ap.add_argument("--max-hours", type=float, default=0, help="stop training after this long (0 = no cap)")
    ap.add_argument("--backdrop", choices=("ignore", "background"), default="ignore",
                    help="HDRI backdrop pixels: left out of the loss, or trained as not-wood. Ignoring "
                         "them left sky, sun and ground predicted as wood on the lit Isaac frames.")
    ap.add_argument("--thin-weight", type=float, default=0.0,
                    help="extra cross-entropy weight on thin wood pixels (0 = off; 2 makes them count 3x)")
    ap.add_argument("--thin-px", type=float, default=12.0,
                    help="thin wood = narrower than this many pixels at 1920 px frame width")
    a = ap.parse_args()

    from transformers import SegformerForSemanticSegmentation

    global MODE, THIN
    MODE = a.classes
    if a.thin_weight > 0:
        k = max(3, int(round(a.thin_px * a.size[0] / 1920)) | 1)  # odd kernel
        THIN = (a.thin_weight, k)
        print(f"thin wood weight {a.thin_weight} (opening kernel {k} px at input width {a.size[0]})", flush=True)
    names = CLASSES[MODE]
    import time
    t_start = time.time()

    random.seed(a.seed), np.random.seed(a.seed), torch.manual_seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    train, val = [], []
    for ds in a.data:
        t, v = frames(ds, a.val_frac, a.seed)
        train += t
        val += v
    rtrain, rval = real_frames(a.real, a.real_folds, a.fold)
    if a.real_val:
        rval = real_frames(a.real_val, 1, 0)[0]
    print(f"{len(train)} train / {len(val)} val frames from {len(a.data)} render(s); "
          f"real {len(rtrain)} train (x{a.real_repeat}) / {len(rval)} val")
    size = tuple(a.size)
    backdrop = IGNORE if a.backdrop == "ignore" else 0
    tset = WoodSet(train, size, True, backdrop)
    if rtrain:
        tset = torch.utils.data.ConcatDataset([tset] + [WoodSet(rtrain, size, True, real=True)] * a.real_repeat)
    tl = torch.utils.data.DataLoader(tset, batch_size=a.batch, shuffle=True,
                                     num_workers=a.workers, drop_last=True, persistent_workers=a.workers > 0)
    vl = torch.utils.data.DataLoader(WoodSet(val, size, False, backdrop), batch_size=a.batch, num_workers=a.workers)
    rvl = torch.utils.data.DataLoader(WoodSet(rval, tuple(a.real_val_size), False, real=True), batch_size=2,
                                      num_workers=2) if rval else None

    model = SegformerForSemanticSegmentation.from_pretrained(
        a.init or a.base, num_labels=len(names), id2label=dict(enumerate(names)),
        label2id={k: i for i, k in enumerate(names)},
        ignore_mismatched_sizes=True,
    ).to(dev)
    opt = torch.optim.AdamW([
        {"params": model.segformer.parameters(), "lr": a.lr},
        {"params": model.decode_head.parameters(), "lr": a.lr * 10},
    ], weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda i: min(1.0, (i + 1) / 500) * (1 - i / max(a.iters, 1)) ** 1.0)

    a.out.mkdir(parents=True, exist_ok=True)
    if a.iters == 0:  # score the --init model as is (baseline for the real folds)
        m = {f"real_{k}": v for k, v in evaluate(model, rvl, dev).items()} if rvl else {}
        m.update(evaluate(model, vl, dev) if val else {})
        json.dump({"iter": 0, **m}, open(a.out / "metrics.json", "w"), indent=2)
        print("iter 0:", m)
        return
    log = open(a.out / "train_log.jsonl", "a")
    best, it = -1.0, 0
    while it < a.iters:
        for img, mask in tl:
            img, mask = img.to(dev, non_blocking=True), mask.to(dev, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
                logits = model(pixel_values=img).logits
            loss, _ = loss_fn(logits.float(), mask)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            it += 1
            if a.max_hours and time.time() - t_start > a.max_hours * 3600:
                a.iters = it  # time cap: evaluate, save and stop at this iteration
            if it % 50 == 0:
                log.write(json.dumps({"iter": it, "loss": loss.item(), "lr": sched.get_last_lr()[0]}) + "\n")
                log.flush()
            if it % a.eval_every == 0 or it == a.iters:
                m = evaluate(model, vl, dev) if val else {}
                if rvl:
                    m.update({f"real_{k}": v for k, v in evaluate(model, rvl, dev).items()})
                key = ("real_" if rvl else "") + ("miou" if MODE == "obstacle" else "wood_iou")
                print(f"iter {it}: loss {loss.item():.3f} " + " ".join(f"{k} {v:.3f}" for k, v in m.items()), flush=True)
                log.write(json.dumps({"iter": it, "val": m}) + "\n")
                if not (val or rvl) or m[key] > best or math.isnan(best):
                    best = m[key]
                    model.save_pretrained(a.out / "weights")
                    json.dump({"iter": it, **m}, open(a.out / "metrics.json", "w"), indent=2)
            if it >= a.iters:
                break

    yaml_name = "obstacle_segformer.yaml" if MODE == "obstacle" else "wood_segformer.yaml"
    output = ("logits over 4 labels (0 background, 1 wood, 2 post, 3 wire) at 1/4 input size; "
              "resize bilinear to the input frame, argmax" if MODE == "obstacle" else
              "softmax over 2 labels at 1/4 input size; take label 1 (wood), resize bilinear to the input frame")
    (a.out / yaml_name).write_text(f"""# oskar_detection model file: {MODE} segmenter for the wrist camera.
class_label: {MODE}
architecture: segformer
weights: weights   # HF save_pretrained dir, relative to this file
base: {a.base}
input_size: [{size[0]}, {size[1]}]   # w, h: resize the BGR frame to this (INTER_AREA)
color: rgb   # convert BGR -> RGB before normalising
normalize: {{mean: {MEAN.tolist()}, std: {STD.tolist()}}}   # on [0, 1] pixels
output: {output}
backdrop: {a.backdrop}   # HDRI backdrop pixels in training
trained_on: {[str(Path(d).resolve()) for d in a.data]}
real_frames: {[str(Path(d).resolve()) for d in a.real]}
real_test: {[str(Path(d).resolve()) for d in a.real_val]}   # x{a.real_repeat}, folds {a.real_folds}, val fold {a.fold}
init: {a.init}
val_metrics: metrics.json
""")
    print(f"best val {key} {best:.3f}; model in {a.out}")


if __name__ == "__main__":
    main()
