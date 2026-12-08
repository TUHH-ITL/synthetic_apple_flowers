"""Reference inference for a train_wood_segformer.py model (wood_segformer.yaml).

    segment(image_bgr) -> HxW float32 wood probability, same size as the input

    python scripts/wood_segformer_infer.py MODEL_DIR IMAGE [OUT.png]
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml
from transformers import SegformerForSemanticSegmentation


class WoodSegmenter:
    def __init__(self, model_dir, device="cuda"):
        model_dir = Path(model_dir)
        self.cfg = yaml.safe_load(open(model_dir / "wood_segformer.yaml"))
        self.device = device if torch.cuda.is_available() else "cpu"
        self.model = SegformerForSemanticSegmentation.from_pretrained(model_dir / self.cfg["weights"]).to(self.device).eval()
        self.mean = np.array(self.cfg["normalize"]["mean"], np.float32)
        self.std = np.array(self.cfg["normalize"]["std"], np.float32)

    @torch.no_grad()
    def segment(self, image_bgr):
        h, w = image_bgr.shape[:2]
        x = cv2.resize(image_bgr, tuple(self.cfg["input_size"]), interpolation=cv2.INTER_AREA)
        x = (cv2.cvtColor(x, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0 - self.mean) / self.std
        x = torch.from_numpy(x.transpose(2, 0, 1)).unsqueeze(0).to(self.device)
        logits = self.model(pixel_values=x).logits
        prob = torch.nn.functional.interpolate(logits.float(), size=(h, w), mode="bilinear").softmax(1)[0, 1]
        return prob.cpu().numpy().astype(np.float32)


if __name__ == "__main__":
    seg = WoodSegmenter(sys.argv[1])
    img = cv2.imread(sys.argv[2])
    p = seg.segment(img)
    print(f"{p.shape}, {100 * (p > 0.5).mean():.1f} % wood")
    if len(sys.argv) > 3:
        cv2.imwrite(sys.argv[3], (p * 255).astype(np.uint8))
