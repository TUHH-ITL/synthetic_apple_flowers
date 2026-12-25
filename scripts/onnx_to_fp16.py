"""Convert an ONNX model to FP16 weights/compute with FP32 inputs and outputs (keep_io_types),
for TensorRT 11 strongly-typed builds, and compare it with the FP32 model on random or given input.

    python scripts/onnx_to_fp16.py IN.onnx OUT.onnx [--image IMG.npy]
"""
import argparse

import numpy as np
import onnx
import onnxruntime as ort
from onnxconverter_common import float16


def run(path, feed):
    s = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    return s.run(None, feed)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--image", help=".npy input matching the model input shape")
    ap.add_argument("--block", nargs="*", default=[], help="op types kept in FP32")
    a = ap.parse_args()
    m = onnx.load(a.src)
    m16 = float16.convert_float_to_float16(m, keep_io_types=True, op_block_list=a.block or None)
    if a.block:
        # onnxconverter_common keeps the FP16 value_info of blocked ops' outputs, which then
        # contradicts the FP32 Cast it inserts; drop value_info and let the runtime infer it.
        del m16.graph.value_info[:]
    onnx.save(m16, a.dst)
    inp = m.graph.input[0]
    shape = [d.dim_value for d in inp.type.tensor_type.shape.dim]
    x = np.load(a.image).astype(np.float32) if a.image else np.random.default_rng(0).standard_normal(shape).astype(np.float32)
    feed = {inp.name: x}
    r32, r16 = run(a.src, feed), run(a.dst, feed)
    for o, p, q in zip(m.graph.output, r32, r16):
        if p.dtype.kind in "iu" and p.shape == q.shape:
            print(f"{o.name}: label agreement {np.mean(p == q):.5f}")
        elif p.shape == q.shape:
            print(f"{o.name}: max abs diff {np.max(np.abs(p.astype(np.float32) - q.astype(np.float32))):.4g}, shape {p.shape}")
        else:
            print(f"{o.name}: shape {p.shape} vs {q.shape}")


if __name__ == "__main__":
    main()
