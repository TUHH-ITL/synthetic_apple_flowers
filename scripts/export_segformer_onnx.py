"""Export a SegFormer semantic segmenter (HF save_pretrained dir) to ONNX for TensorRT on the Orin.

Static shape, batch 1, input float32 NCHW RGB normalised as in the model yaml.
The graph ends with an upsample of the logits to the input size and an argmax,
so the ONNX output is the label map (uint8 by default, --out-dtype int64 for
the old graphs; 1xHxW) at input resolution: wires
are only a few pixels wide and vanish if the caller upsamples a coarse map.
Checked against PyTorch with onnxruntime on CPU before it is reported.

    python scripts/export_segformer_onnx.py WEIGHTS_DIR OUT.onnx --size 1920 1200
"""
import argparse
import time

import numpy as np
import torch
import torch.nn.functional as F
from transformers import SegformerForSemanticSegmentation


class LabelMap(torch.nn.Module):
    def __init__(self, model, dtype=torch.uint8, out_size=None):
        super().__init__()
        self.model, self.dtype, self.out_size = model, dtype, out_size

    def forward(self, x):
        logits = self.model(pixel_values=x).logits
        size = self.out_size or x.shape[-2:]
        logits = F.interpolate(logits, size=size, mode="bilinear", align_corners=False)
        return logits.argmax(1).to(self.dtype)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("weights")
    ap.add_argument("out")
    ap.add_argument("--size", type=int, nargs=2, default=[1920, 1200], metavar=("W", "H"))
    ap.add_argument("--label-size", type=int, nargs=2, metavar=("W", "H"),
                    help="label map size if not the input size, e.g. 1920 1200 for a 1280x800 input: "
                         "the logits are upsampled to the camera frame inside the graph")
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--out-dtype", choices=["uint8", "int64"], default="uint8")
    a = ap.parse_args()
    w, h = a.size
    model = LabelMap(SegformerForSemanticSegmentation.from_pretrained(a.weights).eval(), getattr(torch, a.out_dtype),
                     tuple(a.label_size[::-1]) if a.label_size else None)
    x = torch.randn(1, 3, h, w)
    with torch.no_grad():
        ref = model(x).numpy()
        torch.onnx.export(model, x, a.out, opset_version=a.opset, input_names=["image"],
                          output_names=["labels"], do_constant_folding=True, dynamo=False)
    import onnxruntime as ort
    sess = ort.InferenceSession(a.out, providers=["CPUExecutionProvider"])
    t = time.time()
    got = sess.run(None, {"image": x.numpy()})[0]
    print(f"{a.out}: {w}x{h} -> labels {got.shape}, label agreement {np.mean(got == ref):.5f}, onnxruntime CPU {time.time() - t:.1f}s")


if __name__ == "__main__":
    main()
