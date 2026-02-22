#!/usr/bin/env python3
"""
Run inference with a trained Mask2Former model for flower segmentation.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from transformers import Mask2FormerForUniversalSegmentation, Mask2FormerImageProcessor


def load_model(model_path):
    """Load trained model and processor."""
    processor = Mask2FormerImageProcessor.from_pretrained(model_path)
    model = Mask2FormerForUniversalSegmentation.from_pretrained(model_path)
    model.eval()

    if torch.cuda.is_available():
        model = model.cuda()

    return model, processor


def predict(model, processor, image_path, threshold=0.5):
    """Run inference on a single image."""
    # Load and process image
    image = Image.open(image_path).convert("RGB")
    inputs = processor(images=image, return_tensors="pt")

    if torch.cuda.is_available():
        inputs = {k: v.cuda() for k, v in inputs.items()}

    # Run inference
    with torch.no_grad():
        outputs = model(**inputs)

    # Post-process results
    result = processor.post_process_instance_segmentation(
        outputs,
        target_sizes=[image.size[::-1]],
        threshold=threshold,
    )[0]

    return image, result


def visualize_predictions(image, result, output_path=None, show=True):
    """Visualize segmentation results."""
    # Convert image to numpy
    img_array = np.array(image)

    # Create figure
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # Original image
    axes[0].imshow(img_array)
    axes[0].set_title("Original Image")
    axes[0].axis("off")

    # Segmentation mask overlay
    overlay = img_array.copy()
    segmentation = result["segmentation"].cpu().numpy()

    # Color each instance differently
    colors = plt.cm.tab20(np.linspace(0, 1, 20))
    unique_ids = np.unique(segmentation)
    unique_ids = unique_ids[unique_ids != 0]  # Remove background

    for uid in unique_ids:
        mask = segmentation == uid
        color = colors[int(uid) % len(colors)][:3]
        overlay[mask] = (overlay[mask] * 0.5 + np.array(color) * 255 * 0.5).astype(np.uint8)

    axes[1].imshow(overlay)
    axes[1].set_title(f"Segmentation ({len(unique_ids)} instances)")
    axes[1].axis("off")

    # Binary mask
    binary_mask = segmentation > 0
    axes[2].imshow(binary_mask, cmap="gray")
    axes[2].set_title("Binary Mask")
    axes[2].axis("off")

    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        print(f"Saved visualization to: {output_path}")

    if show:
        plt.show()

    plt.close()

    return result


def main():
    parser = argparse.ArgumentParser(description="Run flower segmentation inference")
    parser.add_argument(
        "--model",
        type=str,
        default="training_output/final_model",
        help="Path to trained model directory",
    )
    parser.add_argument(
        "--image",
        type=str,
        required=True,
        help="Path to input image",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Path to save visualization (optional)",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Confidence threshold for predictions",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Don't display the visualization",
    )
    args = parser.parse_args()

    # Resolve paths relative to script location
    script_dir = Path(__file__).parent.parent
    model_path = Path(args.model)
    if not model_path.is_absolute():
        model_path = script_dir / model_path

    image_path = Path(args.image)
    if not image_path.is_absolute():
        image_path = script_dir / image_path

    output_path = None
    if args.output:
        output_path = Path(args.output)
        if not output_path.is_absolute():
            output_path = script_dir / output_path

    # Load model
    print(f"Loading model from: {model_path}")
    model, processor = load_model(model_path)

    # Run prediction
    print(f"Processing: {image_path}")
    image, result = predict(model, processor, image_path, threshold=args.threshold)

    # Print results
    segments = result.get("segments_info", [])
    print(f"\nFound {len(segments)} flower instances:")
    for i, seg in enumerate(segments):
        print(f"  Instance {i + 1}: score={seg['score']:.3f}, label={seg['label_id']}")

    # Visualize
    visualize_predictions(image, result, output_path=output_path, show=not args.no_show)


if __name__ == "__main__":
    main()
