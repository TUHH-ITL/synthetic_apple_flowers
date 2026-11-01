"""Drop optimizer and scheduler state from finished Detectron2 checkpoints.

model_final.pth carries the momentum buffers and LR scheduler next to the
weights, roughly doubling its size. Nothing here resumes a finished run;
fine-tuning and testing load only "model". The file is rewritten atomically,
so a test reading it at the same time keeps the old copy open.

    python scripts/strip_checkpoint.py results/.../model_final.pth [...]
"""
import os
import sys

import torch

KEEP = ("model", "iteration")


def strip(path):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if set(ckpt) <= set(KEEP):
        return 0
    before = os.path.getsize(path)
    tmp = path + ".tmp"
    torch.save({k: ckpt[k] for k in KEEP if k in ckpt}, tmp)
    os.replace(tmp, path)
    return before - os.path.getsize(path)


if __name__ == "__main__":
    saved = 0
    for p in sys.argv[1:]:
        saved += strip(p)
    print(f"{len(sys.argv) - 1} checkpoints, {saved / 1e9:.1f} GB freed")
