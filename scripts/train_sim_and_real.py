#!/usr/bin/env python3
"""Train a Mask2Former model on combined synthetic + real image data.

Uses all synthetic images plus tiled real images for training,
with one held-out real image for validation.
"""

import gc
import json
import os
import random
from pathlib import Path

import albumentations as A
import numpy as np
import torch
from PIL import Image
from pycocotools import mask as mask_utils
from torch.utils.data import ConcatDataset, Dataset
from transformers import (
    Mask2FormerForUniversalSegmentation,
    Mask2FormerImageProcessor,
    Trainer,
    TrainingArguments,
)

# Configuration
CONFIG = {
    "synthetic_dataset_dir": "dataset_blenderproc",
    "real_images_dir": "labelled_real_images",
    "output_dir": "training_output_sim_and_real",
    "model_name": "facebook/mask2former-swin-tiny-coco-instance",
    "num_epochs": 100,
    "batch_size": 4,
    "learning_rate": 5e-5,
    "weight_decay": 0.01,
    "image_size": 640,
    "num_workers": 4,
    "seed": 42,
    # Real image tiling
    "val_image_id": 3,  # Hold out image 3 (004992, 159 annotations) for validation
    "empty_tile_ratio": 0.3,  # Keep 30% of tiles with no flowers
    "tile_size": 640,
    "tile_overlap": 128,
    "min_mask_area": 20,
    # Data augmentation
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
        rles = mask_utils.frPyObjects(segmentation, height, width)
        rle = mask_utils.merge(rles)
        mask = mask_utils.decode(rle)
    elif isinstance(segmentation, dict):
        if isinstance(segmentation["counts"], list):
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
            mask = mask_utils.decode(segmentation)
    else:
        raise ValueError(f"Unknown segmentation format: {type(segmentation)}")
    return mask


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
        Cropped mask if area >= min_area, else None
    """
    cropped = mask[y_start:y_end, x_start:x_end].copy()
    if cropped.sum() >= min_area:
        return cropped
    return None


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


class FlowerSegmentationDataset(Dataset):
    """Dataset for flower instance segmentation in COCO format (synthetic data)."""

    def __init__(self, dataset_dir, processor, transform=None, split="train"):
        self.dataset_dir = Path(dataset_dir)
        self.processor = processor
        self.transform = transform
        self.split = split

        annotations_path = self.dataset_dir / "coco_annotations.json"
        with open(annotations_path) as f:
            self.coco_data = json.load(f)

        self.images = self.coco_data["images"]
        self.annotations = self.coco_data["annotations"]
        self.categories = self.coco_data["categories"]

        self.img_to_anns = {}
        for ann in self.annotations:
            img_id = ann["image_id"]
            if img_id not in self.img_to_anns:
                self.img_to_anns[img_id] = []
            self.img_to_anns[img_id].append(ann)

        self.cat_id_to_label = {
            cat["id"]: idx for idx, cat in enumerate(self.categories)
        }

        print(
            f"[Synthetic] Loaded {len(self.images)} images "
            f"with {len(self.annotations)} annotations"
        )

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_info = self.images[idx]
        img_id = img_info["id"]
        img_path = self.dataset_dir / img_info["file_name"]

        image = Image.open(img_path).convert("RGB")
        image = np.array(image)
        height, width = image.shape[:2]

        anns = self.img_to_anns.get(img_id, [])

        masks = []
        labels = []
        for ann in anns:
            mask = polygon_to_mask(ann["segmentation"], height, width)
            if mask.sum() > 0:
                masks.append(mask)
                labels.append(self.cat_id_to_label[ann["category_id"]])

        if masks:
            instance_masks = np.stack(masks, axis=0)
            class_labels = np.array(labels)
        else:
            instance_masks = np.zeros((0, height, width), dtype=np.uint8)
            class_labels = np.array([], dtype=np.int64)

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

        image_pil = Image.fromarray(image)

        inputs = self.processor(
            images=image_pil,
            return_tensors="pt",
        )
        inputs = {k: v.squeeze(0) for k, v in inputs.items()}

        if len(instance_masks) > 0:
            target_size = inputs["pixel_values"].shape[-2:]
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


class RealImageTileDataset(Dataset):
    """Dataset of pre-tiled real images with COCO annotations.

    Tiles real images to tile_size x tile_size in __init__ and stores
    tile images + masks in memory. Returns the same dict format as
    FlowerSegmentationDataset.
    """

    def __init__(
        self,
        real_images_dir,
        processor,
        image_ids,
        tile_size,
        tile_overlap,
        min_mask_area,
        empty_tile_ratio,
        transform=None,
        seed=42,
    ):
        self.processor = processor
        self.transform = transform
        self.real_images_dir = Path(real_images_dir)

        # Load annotations
        annotations_path = (
            self.real_images_dir / "annotations" / "instances_default.json"
        )
        with open(annotations_path) as f:
            coco_data = json.load(f)

        # Build lookup
        img_to_anns = {}
        for ann in coco_data["annotations"]:
            img_id = ann["image_id"]
            if img_id not in img_to_anns:
                img_to_anns[img_id] = []
            img_to_anns[img_id].append(ann)

        # Filter to requested image IDs
        images = [img for img in coco_data["images"] if img["id"] in image_ids]

        # Pre-tile all images
        self.tiles = []  # List of (tile_image_np, tile_masks, tile_labels)

        rng = random.Random(seed)

        for img_info in images:
            img_id = img_info["id"]
            img_name = img_info["file_name"]
            img_path = (
                self.real_images_dir / "images" / "default" / img_name
            )

            image = Image.open(img_path).convert("RGB")
            image_np = np.array(image)
            width, height = image.size

            # Build full-image GT masks
            anns = img_to_anns.get(img_id, [])
            full_gt_masks = []
            for ann in anns:
                mask = polygon_to_mask(ann["segmentation"], height, width)
                if mask.sum() > 0:
                    full_gt_masks.append(mask)

            # Generate tile coordinates
            tile_coords = get_tiles(width, height, tile_size, tile_overlap)

            # Separate tiles with and without flowers
            flower_tiles = []
            empty_tiles = []

            for coords in tile_coords:
                x_start, y_start, x_end, y_end = coords
                tile_img = image_np[y_start:y_end, x_start:x_end].copy()

                tile_masks = []
                for gt_mask in full_gt_masks:
                    cropped = crop_mask_to_tile(
                        gt_mask, x_start, y_start, x_end, y_end, min_mask_area
                    )
                    if cropped is not None:
                        tile_masks.append(cropped)

                # label 0 = flower (single class, contiguous from 0)
                tile_labels = [0] * len(tile_masks)

                if tile_masks:
                    flower_tiles.append((tile_img, tile_masks, tile_labels))
                else:
                    empty_tiles.append((tile_img, tile_masks, tile_labels))

            # Subsample empty tiles
            n_empty_keep = int(
                len(flower_tiles) * empty_tile_ratio / (1 - empty_tile_ratio)
            )
            n_empty_keep = min(n_empty_keep, len(empty_tiles))
            rng.shuffle(empty_tiles)
            kept_empty = empty_tiles[:n_empty_keep]

            self.tiles.extend(flower_tiles)
            self.tiles.extend(kept_empty)

            print(
                f"[Real] Image {img_id} ({img_name}): "
                f"{len(tile_coords)} total tiles, "
                f"{len(flower_tiles)} with flowers, "
                f"{n_empty_keep}/{len(empty_tiles)} empty kept"
            )

            # Free full-image memory
            del image, image_np, full_gt_masks
            gc.collect()

        # Shuffle tiles so empty/non-empty are mixed
        rng.shuffle(self.tiles)

        total_with_flowers = sum(
            1 for _, masks, _ in self.tiles if len(masks) > 0
        )
        print(
            f"[Real] Total tiles: {len(self.tiles)} "
            f"({total_with_flowers} with flowers, "
            f"{len(self.tiles) - total_with_flowers} empty)"
        )

    def __len__(self):
        return len(self.tiles)

    def __getitem__(self, idx):
        tile_img, tile_masks, tile_labels = self.tiles[idx]

        image = tile_img.copy()

        if tile_masks:
            instance_masks = np.stack(tile_masks, axis=0)
            class_labels = np.array(tile_labels, dtype=np.int64)
        else:
            h, w = image.shape[:2]
            instance_masks = np.zeros((0, h, w), dtype=np.uint8)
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

        image_pil = Image.fromarray(image)

        inputs = self.processor(
            images=image_pil,
            return_tensors="pt",
        )
        inputs = {k: v.squeeze(0) for k, v in inputs.items()}

        if len(instance_masks) > 0:
            target_size = inputs["pixel_values"].shape[-2:]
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


def collate_fn(batch):
    """Custom collate function for Mask2Former."""
    pixel_values = torch.stack([item["pixel_values"] for item in batch])
    pixel_mask = (
        torch.stack([item["pixel_mask"] for item in batch])
        if "pixel_mask" in batch[0]
        else None
    )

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
    return {}


def main():
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"

    torch.manual_seed(CONFIG["seed"])
    np.random.seed(CONFIG["seed"])
    random.seed(CONFIG["seed"])

    # Setup paths
    script_dir = Path(__file__).parent.parent
    synthetic_dir = script_dir / CONFIG["synthetic_dataset_dir"]
    real_images_dir = script_dir / CONFIG["real_images_dir"]
    output_dir = script_dir / CONFIG["output_dir"]
    output_dir.mkdir(exist_ok=True)

    print(f"Synthetic dataset: {synthetic_dir}")
    print(f"Real images: {real_images_dir}")
    print(f"Output directory: {output_dir}")

    # Load real image annotations to determine train/val split
    annotations_path = (
        real_images_dir / "annotations" / "instances_default.json"
    )
    with open(annotations_path) as f:
        coco_data = json.load(f)

    all_image_ids = [img["id"] for img in coco_data["images"]]
    val_image_id = CONFIG["val_image_id"]
    train_image_ids = [iid for iid in all_image_ids if iid != val_image_id]

    print(f"\nReal image split:")
    for img in coco_data["images"]:
        n_anns = len(
            [a for a in coco_data["annotations"] if a["image_id"] == img["id"]]
        )
        role = "VAL" if img["id"] == val_image_id else "TRAIN"
        print(f"  [{role}] Image {img['id']}: {img['file_name']} ({n_anns} annotations)")

    # Initialize processor and model
    print(f"\nLoading model: {CONFIG['model_name']}")
    processor = Mask2FormerImageProcessor.from_pretrained(
        CONFIG["model_name"],
        size={"height": CONFIG["image_size"], "width": CONFIG["image_size"]},
        do_resize=True,
    )

    model = Mask2FormerForUniversalSegmentation.from_pretrained(
        CONFIG["model_name"],
        num_labels=1,  # Single class: flower
        ignore_mismatched_sizes=True,
    )

    # Create augmentation pipeline
    train_transform = get_augmentation_pipeline(CONFIG)

    # --- Training datasets ---
    print("\n--- Building training dataset ---")

    # Synthetic training data (all 891 images, with augmentation)
    synthetic_train = FlowerSegmentationDataset(
        dataset_dir=synthetic_dir,
        processor=processor,
        transform=train_transform,
        split="train",
    )

    # Real training tiles (3 images, with augmentation)
    real_train = RealImageTileDataset(
        real_images_dir=real_images_dir,
        processor=processor,
        image_ids=train_image_ids,
        tile_size=CONFIG["tile_size"],
        tile_overlap=CONFIG["tile_overlap"],
        min_mask_area=CONFIG["min_mask_area"],
        empty_tile_ratio=CONFIG["empty_tile_ratio"],
        transform=train_transform,
        seed=CONFIG["seed"],
    )

    # Combine synthetic + real for training
    train_dataset = ConcatDataset([synthetic_train, real_train])

    # --- Validation dataset ---
    print("\n--- Building validation dataset ---")

    # Real validation tiles (1 held-out image, no augmentation)
    val_dataset = RealImageTileDataset(
        real_images_dir=real_images_dir,
        processor=processor,
        image_ids=[val_image_id],
        tile_size=CONFIG["tile_size"],
        tile_overlap=CONFIG["tile_overlap"],
        min_mask_area=CONFIG["min_mask_area"],
        empty_tile_ratio=CONFIG["empty_tile_ratio"],
        transform=None,  # No augmentation for validation
        seed=CONFIG["seed"],
    )

    print(f"\n{'=' * 60}")
    print(f"Training dataset: {len(train_dataset)} samples")
    print(f"  Synthetic: {len(synthetic_train)}")
    print(f"  Real tiles: {len(real_train)}")
    print(f"Validation dataset: {len(val_dataset)} tiles")
    print(f"{'=' * 60}")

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
