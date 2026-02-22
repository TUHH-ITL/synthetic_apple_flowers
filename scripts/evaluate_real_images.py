#!/usr/bin/env python3
"""Evaluate trained Mask2Former model on real labelled images.

Tiles large images to 640x640, computes metrics per-tile, and visualizes results.
"""

import gc
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from pycocotools import mask as mask_utils
from transformers import (
    Mask2FormerForUniversalSegmentation,
    Mask2FormerImageProcessor,
)

# Configuration
CONFIG = {
    "model_dir": "training_output/final_model",
    "real_images_dir": "labelled_real_images",
    "output_dir": "evaluation_output",
    "confidence_threshold": 0.5,
    "tile_size": 640,
    "tile_overlap": 128,
    "min_mask_area": 20,  # Minimum pixels for a valid mask in a tile
    "device": "cuda" if torch.cuda.is_available() else "cpu",
}


def polygon_to_mask(segmentation, height, width):
    """Convert COCO segmentation to binary mask.

    Handles polygon format, compressed RLE, and uncompressed RLE.
    """
    if isinstance(segmentation, list):
        # Polygon format
        rles = mask_utils.frPyObjects(segmentation, height, width)
        rle = mask_utils.merge(rles)
        return mask_utils.decode(rle)
    if isinstance(segmentation, dict):
        if isinstance(segmentation["counts"], list):
            # Uncompressed RLE - decode manually
            counts = segmentation["counts"]
            h, w = segmentation["size"]
            mask = np.zeros(h * w, dtype=np.uint8)
            pos = 0
            val = 0
            for count in counts:
                mask[pos : pos + count] = val
                pos += count
                val = 1 - val
            return mask.reshape((h, w), order="F")
        # Compressed RLE (bytes)
        return mask_utils.decode(segmentation)
    return np.zeros((height, width), dtype=np.uint8)


def load_model(model_dir):
    """Load trained model and processor."""
    print(f"Loading model from {model_dir}")
    processor = Mask2FormerImageProcessor.from_pretrained(model_dir)
    model = Mask2FormerForUniversalSegmentation.from_pretrained(model_dir)
    model.eval()
    model.to(CONFIG["device"])
    return model, processor


def get_tiles(width, height, tile_size, overlap):
    """Generate tile coordinates for an image.

    Returns:
        List of (x_start, y_start, x_end, y_end) tuples
    """
    stride = tile_size - overlap
    tiles = []

    y = 0
    while y < height:
        x = 0
        while x < width:
            x_end = min(x + tile_size, width)
            y_end = min(y + tile_size, height)
            x_start = max(0, x_end - tile_size)
            y_start = max(0, y_end - tile_size)

            tiles.append((x_start, y_start, x_end, y_end))

            x += stride
            if x_end == width:
                break

        y += stride
        if y_end == height:
            break

    return tiles


def crop_mask_to_tile(mask, x_start, y_start, x_end, y_end, min_area):
    """Crop a mask to tile coordinates.

    Returns:
        Cropped mask if area > min_area, else None
    """
    cropped = mask[y_start:y_end, x_start:x_end].copy()
    if cropped.sum() >= min_area:
        return cropped
    return None


def run_inference_on_tile(model, processor, tile_image):
    """Run inference on a single 640x640 tile.

    Returns:
        List of {"mask": ndarray, "score": float}
    """
    inputs = processor(images=tile_image, return_tensors="pt")
    inputs = {k: v.to(CONFIG["device"]) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs)

    # Post-process
    results = processor.post_process_instance_segmentation(
        outputs,
        threshold=CONFIG["confidence_threshold"],
        target_sizes=[(tile_image.height, tile_image.width)],
    )[0]

    predictions = []
    segmentation = results["segmentation"].cpu().numpy()

    for seg_info in results["segments_info"]:
        seg_id = seg_info["id"]
        mask = (segmentation == seg_id).astype(np.uint8)

        if mask.sum() >= CONFIG["min_mask_area"]:
            predictions.append(
                {
                    "mask": mask,
                    "score": float(seg_info["score"]),
                    "label": int(seg_info["label_id"]),
                },
            )

    return predictions


def compute_tile_metrics(predictions, gt_masks, iou_threshold=0.5):
    """Compute metrics for a single tile.

    Args:
        predictions: List of {"mask": ndarray, "score": float}
        gt_masks: List of binary mask arrays (cropped to tile)

    Returns:
        Dict of metrics
    """
    if not predictions and not gt_masks:
        return {
            "num_predictions": 0,
            "num_ground_truth": 0,
            "true_positives": 0,
            "false_positives": 0,
            "false_negatives": 0,
            "ious": [],
        }

    if not predictions:
        return {
            "num_predictions": 0,
            "num_ground_truth": len(gt_masks),
            "true_positives": 0,
            "false_positives": 0,
            "false_negatives": len(gt_masks),
            "ious": [],
        }

    if not gt_masks:
        return {
            "num_predictions": len(predictions),
            "num_ground_truth": 0,
            "true_positives": 0,
            "false_positives": len(predictions),
            "false_negatives": 0,
            "ious": [],
        }

    # Compute IoU matrix
    pred_masks = [p["mask"] for p in predictions]
    iou_matrix = np.zeros((len(pred_masks), len(gt_masks)))

    for i, pm in enumerate(pred_masks):
        for j, gm in enumerate(gt_masks):
            intersection = np.logical_and(pm, gm).sum()
            union = np.logical_or(pm, gm).sum()
            iou_matrix[i, j] = intersection / (union + 1e-6)

    # Greedy matching
    matched_pred = set()
    matched_gt = set()
    match_ious = []

    while True:
        best_iou = 0
        best_pair = None

        for i in range(len(pred_masks)):
            if i in matched_pred:
                continue
            for j in range(len(gt_masks)):
                if j in matched_gt:
                    continue
                if iou_matrix[i, j] > best_iou:
                    best_iou = iou_matrix[i, j]
                    best_pair = (i, j)

        if best_pair is None or best_iou < iou_threshold:
            break

        matched_pred.add(best_pair[0])
        matched_gt.add(best_pair[1])
        match_ious.append(best_iou)

    tp = len(match_ious)
    fp = len(predictions) - tp
    fn = len(gt_masks) - tp

    return {
        "num_predictions": len(predictions),
        "num_ground_truth": len(gt_masks),
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "ious": match_ious,
    }


def visualize_tile_grid(
    image,
    tiles,
    tile_predictions,
    tile_gt_masks,
    output_path,
    img_name,
):
    """Create visualization showing all tiles with predictions and GT."""
    n_tiles = len(tiles)
    cols = min(4, n_tiles)
    rows = (n_tiles + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols * 2, figsize=(cols * 6, rows * 3))
    if rows == 1:
        axes = axes.reshape(1, -1)

    fig.suptitle(f"Evaluation: {img_name}", fontsize=14)

    for idx, (tile_coords, preds, gts) in enumerate(
        zip(tiles, tile_predictions, tile_gt_masks),
    ):
        row = idx // cols
        col = idx % cols

        x_start, y_start, x_end, y_end = tile_coords
        tile_img = image.crop(tile_coords)
        tile_array = np.array(tile_img)

        # Ground truth (left)
        ax_gt = axes[row, col * 2]
        ax_gt.imshow(tile_array)
        for mask in gts:
            ax_gt.contour(mask, levels=[0.5], colors=["lime"], linewidths=1.5)
        ax_gt.set_title(f"GT: {len(gts)}", fontsize=10)
        ax_gt.axis("off")

        # Predictions (right)
        ax_pred = axes[row, col * 2 + 1]
        ax_pred.imshow(tile_array)
        for pred in preds:
            ax_pred.contour(
                pred["mask"],
                levels=[0.5],
                colors=["red"],
                linewidths=1.5,
            )
        ax_pred.set_title(f"Pred: {len(preds)}", fontsize=10)
        ax_pred.axis("off")

    # Hide unused axes
    for idx in range(n_tiles, rows * cols):
        row = idx // cols
        col = idx % cols
        axes[row, col * 2].axis("off")
        axes[row, col * 2 + 1].axis("off")

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()


def visualize_full_image(
    image, all_predictions, all_gt_masks, tiles, output_path
):
    """Create full image visualization with all predictions and GT overlaid."""
    width, height = image.size

    fig, axes = plt.subplots(1, 2, figsize=(20, 12))

    # Build combined GT mask (single array instead of one per annotation)
    gt_combined = np.zeros((height, width), dtype=np.uint8)
    total_gt = 0
    for tile_coords, gt_masks in zip(tiles, all_gt_masks):
        x_start, y_start, x_end, y_end = tile_coords
        for mask in gt_masks:
            gt_combined[y_start:y_end, x_start:x_end] = np.maximum(
                gt_combined[y_start:y_end, x_start:x_end], mask
            )
            total_gt += 1

    axes[0].imshow(image)
    if gt_combined.any():
        axes[0].contour(gt_combined, levels=[0.5], colors=["lime"], linewidths=0.8)
    axes[0].set_title(f"Ground Truth: {total_gt} flowers", fontsize=14)
    axes[0].axis("off")
    del gt_combined

    # Build combined prediction mask
    pred_combined = np.zeros((height, width), dtype=np.uint8)
    total_pred = 0
    for tile_coords, preds in zip(tiles, all_predictions):
        x_start, y_start, x_end, y_end = tile_coords
        for pred in preds:
            pred_combined[y_start:y_end, x_start:x_end] = np.maximum(
                pred_combined[y_start:y_end, x_start:x_end], pred["mask"]
            )
            total_pred += 1

    axes[1].imshow(image)
    if pred_combined.any():
        axes[1].contour(pred_combined, levels=[0.5], colors=["red"], linewidths=0.8)
    axes[1].set_title(f"Predictions: {total_pred} detected", fontsize=14)
    axes[1].axis("off")
    del pred_combined

    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close()


def main():
    script_dir = Path(__file__).parent.parent
    model_dir = script_dir / CONFIG["model_dir"]
    real_images_dir = script_dir / CONFIG["real_images_dir"]
    output_dir = script_dir / CONFIG["output_dir"]
    output_dir.mkdir(exist_ok=True)

    # Load model
    model, processor = load_model(model_dir)

    # Load annotations
    annotations_path = (
        real_images_dir / "annotations" / "instances_default.json"
    )
    with open(annotations_path) as f:
        coco_data = json.load(f)

    images = coco_data["images"]
    annotations = coco_data["annotations"]

    # Build image_id to annotations mapping
    img_to_anns = {}
    for ann in annotations:
        img_id = ann["image_id"]
        if img_id not in img_to_anns:
            img_to_anns[img_id] = []
        img_to_anns[img_id].append(ann)

    print(f"\nEvaluating on {len(images)} real images...")
    print(f"Total annotations: {len(annotations)}")
    print(f"Tile size: {CONFIG['tile_size']}x{CONFIG['tile_size']}")
    print(f"Overlap: {CONFIG['tile_overlap']}")
    print("-" * 60)

    all_image_metrics = []

    for img_info in images:
        img_id = img_info["id"]
        img_name = img_info["file_name"]
        img_path = real_images_dir / "images" / "default" / img_name

        print(f"\n{'=' * 60}")
        print(f"Image: {img_name}")

        # Load image
        image = Image.open(img_path).convert("RGB")
        width, height = image.size
        print(f"  Size: {width}x{height}")

        # Get full-image ground truth masks
        anns = img_to_anns.get(img_id, [])
        full_gt_masks = []
        for ann in anns:
            mask = polygon_to_mask(ann["segmentation"], height, width)
            if mask.sum() > 0:
                full_gt_masks.append(mask)
        print(f"  Total ground truth flowers: {len(full_gt_masks)}")

        # Generate tiles
        tiles = get_tiles(
            width,
            height,
            CONFIG["tile_size"],
            CONFIG["tile_overlap"],
        )
        print(f"  Number of tiles: {len(tiles)}")

        # Process each tile
        tile_predictions = []
        tile_gt_masks = []
        tile_metrics = []

        for tile_idx, tile_coords in enumerate(tiles):
            x_start, y_start, x_end, y_end = tile_coords

            # Crop image tile
            tile_image = image.crop(tile_coords)

            # Crop ground truth masks to this tile
            gt_masks_in_tile = []
            for mask in full_gt_masks:
                cropped = crop_mask_to_tile(
                    mask,
                    x_start,
                    y_start,
                    x_end,
                    y_end,
                    CONFIG["min_mask_area"],
                )
                if cropped is not None:
                    gt_masks_in_tile.append(cropped)

            # Run inference
            predictions = run_inference_on_tile(model, processor, tile_image)

            # Compute metrics for this tile
            metrics = compute_tile_metrics(predictions, gt_masks_in_tile)

            tile_predictions.append(predictions)
            tile_gt_masks.append(gt_masks_in_tile)
            tile_metrics.append(metrics)

        # Aggregate metrics for this image
        total_tp = sum(m["true_positives"] for m in tile_metrics)
        total_fp = sum(m["false_positives"] for m in tile_metrics)
        total_fn = sum(m["false_negatives"] for m in tile_metrics)
        total_gt = sum(m["num_ground_truth"] for m in tile_metrics)
        total_pred = sum(m["num_predictions"] for m in tile_metrics)
        all_ious = [iou for m in tile_metrics for iou in m["ious"]]

        precision = (
            total_tp / (total_tp + total_fp)
            if (total_tp + total_fp) > 0
            else 0
        )
        recall = (
            total_tp / (total_tp + total_fn)
            if (total_tp + total_fn) > 0
            else 0
        )
        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall) > 0
            else 0
        )
        mean_iou = np.mean(all_ious) if all_ious else 0

        image_metrics = {
            "image": img_name,
            "num_tiles": len(tiles),
            "total_ground_truth": total_gt,
            "total_predictions": total_pred,
            "true_positives": total_tp,
            "false_positives": total_fp,
            "false_negatives": total_fn,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "mean_iou": mean_iou,
        }
        all_image_metrics.append(image_metrics)

        print("\n  Results:")
        print(f"    GT flowers (in tiles): {total_gt}")
        print(f"    Predictions: {total_pred}")
        print(f"    TP: {total_tp}, FP: {total_fp}, FN: {total_fn}")
        print(f"    Precision: {precision:.3f}")
        print(f"    Recall: {recall:.3f}")
        print(f"    F1: {f1:.3f}")
        print(f"    Mean IoU: {mean_iou:.3f}")

        # Visualize tiles
        tile_vis_path = output_dir / f"{Path(img_name).stem}_tiles.png"
        visualize_tile_grid(
            image,
            tiles,
            tile_predictions,
            tile_gt_masks,
            tile_vis_path,
            img_name,
        )
        print(f"  Saved: {tile_vis_path}")

        # Visualize full image
        full_vis_path = output_dir / f"{Path(img_name).stem}_full.png"
        visualize_full_image(
            image,
            tile_predictions,
            tile_gt_masks,
            tiles,
            full_vis_path,
        )
        print(f"  Saved: {full_vis_path}")

        # Free memory before next image
        del tile_predictions, tile_gt_masks, full_gt_masks, image
        gc.collect()

    # Overall aggregate metrics
    print("\n" + "=" * 60)
    print("OVERALL RESULTS")
    print("=" * 60)

    total_tp = sum(m["true_positives"] for m in all_image_metrics)
    total_fp = sum(m["false_positives"] for m in all_image_metrics)
    total_fn = sum(m["false_negatives"] for m in all_image_metrics)
    total_gt = sum(m["total_ground_truth"] for m in all_image_metrics)
    total_pred = sum(m["total_predictions"] for m in all_image_metrics)

    overall_precision = (
        total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0
    )
    overall_recall = (
        total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0
    )
    overall_f1 = (
        2
        * overall_precision
        * overall_recall
        / (overall_precision + overall_recall)
        if (overall_precision + overall_recall) > 0
        else 0
    )
    mean_iou = np.mean(
        [m["mean_iou"] for m in all_image_metrics if m["mean_iou"] > 0]
    )

    print(f"Total images: {len(images)}")
    print(
        f"Total tiles processed: {sum(m['num_tiles'] for m in all_image_metrics)}"
    )
    print(f"Total ground truth flowers: {total_gt}")
    print(f"Total predictions: {total_pred}")
    print()
    print(f"True Positives (IoU>0.5): {total_tp}")
    print(f"False Positives: {total_fp}")
    print(f"False Negatives: {total_fn}")
    print()
    print(f"Overall Precision: {overall_precision:.3f}")
    print(f"Overall Recall: {overall_recall:.3f}")
    print(f"Overall F1: {overall_f1:.3f}")
    print(f"Mean IoU (matched): {mean_iou:.3f}")

    # Save results
    results = {
        "config": {
            "tile_size": CONFIG["tile_size"],
            "tile_overlap": CONFIG["tile_overlap"],
            "confidence_threshold": CONFIG["confidence_threshold"],
            "min_mask_area": CONFIG["min_mask_area"],
        },
        "per_image": all_image_metrics,
        "aggregate": {
            "total_images": len(images),
            "total_tiles": sum(m["num_tiles"] for m in all_image_metrics),
            "total_ground_truth": total_gt,
            "total_predictions": total_pred,
            "true_positives": total_tp,
            "false_positives": total_fp,
            "false_negatives": total_fn,
            "precision": overall_precision,
            "recall": overall_recall,
            "f1": overall_f1,
            "mean_iou": float(mean_iou) if not np.isnan(mean_iou) else 0,
        },
    }

    results_path = output_dir / "evaluation_results.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to: {results_path}")
    print(f"Visualizations saved to: {output_dir}/")


if __name__ == "__main__":
    main()
