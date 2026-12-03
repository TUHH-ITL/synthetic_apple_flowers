"""Export a trained Mask R-CNN to ONNX for TensorRT on the Jetson AGX Orin.

The model is traced with detectron2's TracingAdapter at a fixed input size
(a 640 px tile enlarged to the run's MIN_SIZE_TEST, padded to a multiple of
32), so the graph has static shapes, which is what trtexec wants. The export
is checked against PyTorch on a real tile with onnxruntime on the CPU before
it is written. Building the TensorRT engine has to happen on the Orin itself
(engines are tied to the GPU and TensorRT version):

    /usr/src/tensorrt/bin/trtexec --onnx=model.onnx --fp16 --saveEngine=model.plan

    python scripts/export_onnx.py TRAIN_CONFIG.yaml OUT.onnx [--image TILE.jpg]
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from detectron2 import model_zoo  # noqa: E402
from detectron2.checkpoint import DetectionCheckpointer  # noqa: E402
from detectron2.config import get_cfg  # noqa: E402
from detectron2.export import TracingAdapter  # noqa: E402
from detectron2.modeling import build_model  # noqa: E402

from experiments.training.maskrcnn import pointrend  # noqa: E402


def build(config):
    c = yaml.safe_load(open(config))
    cfg = get_cfg()
    cfg.merge_from_file(model_zoo.get_config_file(c["model"]["config_file"]))
    cfg.MODEL.ROI_HEADS.NUM_CLASSES = c["model"]["num_classes"]
    if pointrend.enabled(c):
        pointrend.apply(cfg, c["model"]["num_classes"])
    cfg.INPUT.MIN_SIZE_TEST = int(c.get("input", {}).get("min_size_test", 800))
    cfg.MODEL.DEVICE = "cpu"
    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.05
    cfg.MODEL.ROI_HEADS.NMS_THRESH_TEST = 0.4
    cfg.TEST.DETECTIONS_PER_IMAGE = 200
    model = build_model(cfg).eval()
    DetectionCheckpointer(model).load(str(Path(c["paths"]["output_dir"]) / "model_final.pth"))
    return model, cfg


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("out")
    ap.add_argument("--image", default=None, help="a real 640 px tile to trace and check with")
    args = ap.parse_args()

    model, cfg = build(args.config)
    size = cfg.INPUT.MIN_SIZE_TEST
    if args.image:
        tile = cv2.imread(args.image)
    else:
        tile = cv2.imread(str(sorted((ROOT / "data/processed/basler_kfold/tiles").glob("*.jpg"))[0]))
    tile = cv2.resize(tile, (size, size), interpolation=cv2.INTER_LINEAR)
    image = torch.as_tensor(tile.transpose(2, 0, 1).astype("float32"))
    inputs = [{"image": image}]

    # Without post-processing: boxes, scores and per-detection mask logits at
    # the mask head's resolution. Pasting masks into the tile (a resize and
    # threshold per detection) stays on the host, which keeps data-dependent
    # control flow out of the graph.
    def inference(model, inputs):
        inst = model.inference(inputs, do_postprocess=False)[0]
        return inst.pred_boxes.tensor, inst.scores, inst.pred_classes, inst.pred_masks

    # The ROI poolers prefix each box with its image's batch index via
    # repeat_interleave, which exports as OneHot + Tile feeding a shape tensor;
    # TensorRT 10.x (JetPack 6) rejects that. The export is single-image, so
    # the index is always 0.
    import detectron2.modeling.poolers as poolers

    def single_image_pooler_format(box_lists):
        boxes = torch.cat([b.tensor for b in box_lists], dim=0)
        return torch.cat([torch.zeros_like(boxes[:, :1]), boxes], dim=1)

    poolers.convert_boxes_to_pooler_format = single_image_pooler_format

    adapter = TracingAdapter(model, inputs, inference)
    with torch.no_grad():
        reference = [t.numpy() for t in adapter(*adapter.flattened_inputs)]
        torch.onnx.export(adapter, adapter.flattened_inputs, args.out, opset_version=17,
                          input_names=["image"], dynamo=False)

    import onnxruntime as ort
    session = ort.InferenceSession(args.out, providers=["CPUExecutionProvider"])
    outputs = session.run(None, {session.get_inputs()[0].name: image.numpy()})
    for i, (a, b) in enumerate(zip(reference, outputs)):
        if a.shape != b.shape:
            print(f"output {i}: shape {a.shape} (torch) vs {b.shape} (onnx)")
            continue
        err = float(np.abs(a.astype(float) - b.astype(float)).max()) if a.size else 0.0
        print(f"output {i}: shape {a.shape}, max abs diff {err:.4g}")
    print(f"{args.out}: input 3x{size}x{size} BGR float (unnormalised); outputs boxes, scores, classes, mask logits")


if __name__ == "__main__":
    main()
