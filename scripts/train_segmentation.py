#!/usr/bin/env python3
"""Train a Mask2Former model for flower instance segmentation.
Uses HuggingFace Transformers with a pretrained backbone.
"""

import json
import os
from pathlib import Path

import albumentations as A
import numpy as np
import torch
from PIL import Image
from pycocotools import mask as mask_utils
from torch.utils.data import Dataset
from transformers import (
    Mask2FormerForUniversalSegmentation,
    Mask2FormerImageProcessor,
    Trainer,
    TrainingArguments,
)

# Configuration
CONFIG = {
    "dataset_dir": "dataset_blenderproc",
    "output_dir": "training_output",
    "model_name": "facebook/mask2former-swin-tiny-coco-instance",
    "num_epochs": 100,
    "batch_size": 4,
    "learning_rate": 5e-5,
    "weight_decay": 0.01,
    "image_size": 640,
    "num_workers": 4,
    "seed": 42,
    # Data augmentation strength (important for small datasets)
    "augmentation": {
        "horizontal_flip_p": 0.5,
        "vertical_flip_p": 0.5,
        "rotate_limit": 45,
        "brightness_limit": 0.3,
        "contrast_limit": 0.3,
        "hue_shift_limit": 20,
        "saturation_limit": 30,
    },
}


def polygon_to_mask(segmentation, height, width):
    """Convert COCO segmentation to binary mask."""
    if isinstance(segmentation, list):
        # Polygon format
        rles = mask_utils.frPyObjects(segmentation, height, width)
        rle = mask_utils.merge(rles)
        mask = mask_utils.decode(rle)
    elif isinstance(segmentation, dict):
        # RLE format - need to handle uncompressed counts (list of ints)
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
            mask = mask.reshape((h, w), order="F")
        else:
            # Compressed RLE
            mask = mask_utils.decode(segmentation)
    else:
        raise ValueError(f"Unknown segmentation format: {type(segmentation)}")

    return mask


class FlowerSegmentationDataset(Dataset):
    """Dataset for flower instance segmentation in COCO format."""

    def __init__(self, dataset_dir, processor, transform=None, split="train"):
        self.dataset_dir = Path(dataset_dir)
        self.processor = processor
        self.transform = transform
        self.split = split

        # Load COCO annotations
        annotations_path = self.dataset_dir / "coco_annotations.json"
        with open(annotations_path) as f:
            self.coco_data = json.load(f)

        self.images = self.coco_data["images"]
        self.annotations = self.coco_data["annotations"]
        self.categories = self.coco_data["categories"]

        # Build lookup dictionaries
        self.img_to_anns = {}
        for ann in self.annotations:
            img_id = ann["image_id"]
            if img_id not in self.img_to_anns:
                self.img_to_anns[img_id] = []
            self.img_to_anns[img_id].append(ann)

        # Category mapping (COCO category_id -> contiguous id starting from 0)
        self.cat_id_to_label = {
            cat["id"]: idx for idx, cat in enumerate(self.categories)
        }

        print(
            f"Loaded {len(self.images)} images with {len(self.annotations)} annotations"
        )
        print(f"Categories: {[c['name'] for c in self.categories]}")

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        # Load image info
        img_info = self.images[idx]
        img_id = img_info["id"]
        img_path = self.dataset_dir / img_info["file_name"]

        # Load image
        image = Image.open(img_path).convert("RGB")
        image = np.array(image)
        height, width = image.shape[:2]

        # Get annotations for this image
        anns = self.img_to_anns.get(img_id, [])

        # Create instance masks and labels
        masks = []
        labels = []

        for ann in anns:
            mask = polygon_to_mask(ann["segmentation"], height, width)
            if mask.sum() > 0:  # Only include non-empty masks
                masks.append(mask)
                labels.append(self.cat_id_to_label[ann["category_id"]])

        # Stack masks or create empty array
        if masks:
            instance_masks = np.stack(masks, axis=0)
            class_labels = np.array(labels)
        else:
            instance_masks = np.zeros((0, height, width), dtype=np.uint8)
            class_labels = np.array([], dtype=np.int64)

        # Apply augmentations
        if self.transform is not None:
            transformed = self.transform(
                image=image,
                masks=[m for m in instance_masks]
                if len(instance_masks) > 0
                else [],
            )
            image = transformed["image"]
            if len(instance_masks) > 0:
                instance_masks = np.stack(transformed["masks"], axis=0)

        # Convert to PIL for processor
        image_pil = Image.fromarray(image)

        # Process image only (no segmentation map)
        inputs = self.processor(
            images=image_pil,
            return_tensors="pt",
        )

        # Remove batch dimension from pixel_values
        inputs = {k: v.squeeze(0) for k, v in inputs.items()}

        # Add mask and class labels directly
        if len(instance_masks) > 0:
            # Resize masks to match processor output size
            target_size = inputs["pixel_values"].shape[-2:]  # (H, W)
            resized_masks = []
            for mask in instance_masks:
                mask_pil = Image.fromarray(mask)
                mask_resized = mask_pil.resize(
                    (target_size[1], target_size[0]),
                    Image.NEAREST,
                )
                resized_masks.append(np.array(mask_resized))

            inputs["mask_labels"] = torch.tensor(
                np.stack(resized_masks, axis=0),
                dtype=torch.float32,
            )
            inputs["class_labels"] = torch.tensor(
                class_labels, dtype=torch.long
            )
        else:
            inputs["mask_labels"] = torch.zeros(
                (
                    0,
                    inputs["pixel_values"].shape[-2],
                    inputs["pixel_values"].shape[-1],
                ),
                dtype=torch.float32,
            )
            inputs["class_labels"] = torch.tensor([], dtype=torch.long)

        return inputs


def get_augmentation_pipeline(config):
    """Create augmentation pipeline using Albumentations."""
    aug_config = config["augmentation"]

    return A.Compose(
        [
            A.HorizontalFlip(p=aug_config["horizontal_flip_p"]),
            A.VerticalFlip(p=aug_config["vertical_flip_p"]),
            A.Rotate(limit=aug_config["rotate_limit"], p=0.5, border_mode=0),
            A.RandomBrightnessContrast(
                brightness_limit=aug_config["brightness_limit"],
                contrast_limit=aug_config["contrast_limit"],
                p=0.5,
            ),
            A.HueSaturationValue(
                hue_shift_limit=aug_config["hue_shift_limit"],
                sat_shift_limit=aug_config["saturation_limit"],
                p=0.5,
            ),
            A.GaussNoise(std_range=(0.02, 0.1), p=0.3),
            A.GaussianBlur(blur_limit=(3, 7), p=0.3),
        ]
    )


def collate_fn(batch):
    """Custom collate function for Mask2Former."""
    pixel_values = torch.stack([item["pixel_values"] for item in batch])
    pixel_mask = (
        torch.stack([item["pixel_mask"] for item in batch])
        if "pixel_mask" in batch[0]
        else None
    )

    # Handle variable number of instances per image
    class_labels = [item["class_labels"] for item in batch]
    mask_labels = [item["mask_labels"] for item in batch]

    result = {
        "pixel_values": pixel_values,
        "class_labels": class_labels,
        "mask_labels": mask_labels,
    }

    if pixel_mask is not None:
        result["pixel_mask"] = pixel_mask

    return result


def compute_metrics(eval_pred):
    """Compute evaluation metrics."""
    # For now, just return the loss (Mask2Former computes its own loss internally)
    # More sophisticated metrics would require running inference and comparing masks
    return {}


def main():
    # Use single GPU to avoid DataParallel issues with small batches
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"

    # Set seed for reproducibility
    torch.manual_seed(CONFIG["seed"])
    np.random.seed(CONFIG["seed"])

    # Setup paths
    script_dir = Path(__file__).parent.parent
    dataset_dir = script_dir / CONFIG["dataset_dir"]
    output_dir = script_dir / CONFIG["output_dir"]
    output_dir.mkdir(exist_ok=True)

    print(f"Dataset directory: {dataset_dir}")
    print(f"Output directory: {output_dir}")

    # Initialize processor and model
    print(f"\nLoading model: {CONFIG['model_name']}")
    processor = Mask2FormerImageProcessor.from_pretrained(
        CONFIG["model_name"],
        size={"height": CONFIG["image_size"], "width": CONFIG["image_size"]},
        do_resize=True,
    )

    # Load pretrained model
    model = Mask2FormerForUniversalSegmentation.from_pretrained(
        CONFIG["model_name"],
        num_labels=1,  # Single class: flower
        ignore_mismatched_sizes=True,
    )

    # Create datasets
    train_transform = get_augmentation_pipeline(CONFIG)

    # Create full dataset, then split
    full_dataset = FlowerSegmentationDataset(
        dataset_dir=dataset_dir,
        processor=processor,
        transform=None,  # Will set per-split below
        split="train",
    )

    # Split into train (90%) and val (10%)
    from torch.utils.data import random_split

    train_size = int(0.9 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_subset, val_subset = random_split(
        full_dataset,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(CONFIG["seed"]),
    )

    # Wrap subsets to apply augmentation only to training
    class AugmentedSubset(torch.utils.data.Dataset):
        def __init__(self, subset, transform):
            self.subset = subset
            self.transform = transform
            # Copy dataset attributes for compatibility
            self.dataset = subset.dataset

        def __len__(self):
            return len(self.subset)

        def __getitem__(self, idx):
            item = self.subset[idx]
            # Augmentation is already handled in the base dataset
            return item

    # For training, re-create with augmentation
    train_dataset = FlowerSegmentationDataset(
        dataset_dir=dataset_dir,
        processor=processor,
        transform=train_transform,
        split="train",
    )
    # Filter to only train indices
    train_indices = train_subset.indices
    train_dataset.images = [train_dataset.images[i] for i in train_indices]

    val_dataset = FlowerSegmentationDataset(
        dataset_dir=dataset_dir,
        processor=processor,
        transform=None,
        split="val",
    )
    # Filter to only val indices
    val_indices = val_subset.indices
    val_dataset.images = [val_dataset.images[i] for i in val_indices]

    print(f"\nTrain dataset size: {len(train_dataset)}")
    print(f"Val dataset size: {len(val_dataset)}")

    # Training arguments
    training_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=CONFIG["num_epochs"],
        per_device_train_batch_size=CONFIG["batch_size"],
        per_device_eval_batch_size=CONFIG["batch_size"],
        learning_rate=CONFIG["learning_rate"],
        weight_decay=CONFIG["weight_decay"],
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=3,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        logging_steps=10,
        dataloader_num_workers=CONFIG["num_workers"],
        remove_unused_columns=False,
        fp16=torch.cuda.is_available(),
        report_to="none",
        seed=CONFIG["seed"],
    )

    # Initialize trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=collate_fn,
        compute_metrics=compute_metrics,
    )

    # Train
    print("\nStarting training...")
    trainer.train()

    # Save final model
    final_model_dir = output_dir / "final_model"
    trainer.save_model(str(final_model_dir))
    processor.save_pretrained(str(final_model_dir))
    print(f"\nModel saved to: {final_model_dir}")

    print("\nTraining complete!")


if __name__ == "__main__":
    main()
