"""
Dataset utilities for the CSE281 Concrete Crack Detection project.

The implementation follows the project notebook:
- Images and masks share the same filename.
- Masks are converted to binary using threshold 127.
- Dataset split uses NumPy's default_rng(seed), shuffles sorted filenames,
  and assigns the first 70% to Development and the remainder to Test.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np


IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")
DEFAULT_SEED = 42
DEFAULT_MASK_THRESHOLD = 127
DEFAULT_DEVELOPMENT_RATIO = 0.70


def list_image_names(images_dir: str | Path) -> List[str]:
    """Return sorted image filenames using the extensions used in the notebook."""
    directory = Path(images_dir)
    if not directory.is_dir():
        raise FileNotFoundError(f"Images directory does not exist: {directory}")
    return sorted(
        path.name for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def create_dataset_split(
    images_dir: str | Path,
    seed: int = DEFAULT_SEED,
    development_ratio: float = DEFAULT_DEVELOPMENT_RATIO,
) -> Tuple[List[str], List[str], List[str]]:
    """
    Reproduce the notebook's deterministic split exactly.

    Returns:
        image_names, development_filenames, test_filenames
    """
    if not 0.0 < development_ratio < 1.0:
        raise ValueError("development_ratio must be between 0 and 1")

    image_names = list_image_names(images_dir)
    shuffled_names = np.asarray(image_names)
    np.random.default_rng(seed).shuffle(shuffled_names)

    split_index = int(len(shuffled_names) * development_ratio)
    development_files = shuffled_names[:split_index].tolist()
    test_files = shuffled_names[split_index:].tolist()

    if set(development_files).intersection(test_files):
        raise RuntimeError("Development and Test sets overlap")

    return image_names, development_files, test_files


def load_image_and_mask(
    filename: str,
    images_dir: str | Path,
    masks_dir: str | Path,
    mask_threshold: int = DEFAULT_MASK_THRESHOLD,
    mask_filename: str | None = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Load one image-mask pair.

    Returns:
        image_rgb: RGB image
        image_gray: grayscale image
        binary_mask: uint8 mask containing only 0 and 1
    """
    image_path = Path(images_dir) / filename
    mask_path = Path(masks_dir) / (mask_filename or filename)

    bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    mask_gray = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

    if bgr is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")
    if mask_gray is None:
        raise FileNotFoundError(f"Could not read mask: {mask_path}")

    image_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    image_gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    binary_mask = (mask_gray > mask_threshold).astype(np.uint8)

    if image_gray.shape != binary_mask.shape:
        raise ValueError(
            f"Shape mismatch for {filename}: "
            f"image {image_gray.shape}, mask {binary_mask.shape}"
        )

    return image_rgb, image_gray, binary_mask


def validate_dataset(
    images_dir: str | Path,
    masks_dir: str | Path,
    mask_threshold: int = DEFAULT_MASK_THRESHOLD,
) -> dict:
    """Check image-mask pairs and summarize the dataset, following notebook checks."""
    image_names = list_image_names(images_dir)
    masks_path = Path(masks_dir)

    valid_pairs = 0
    missing_images = []
    missing_masks = []
    dimension_errors = []
    empty_masks = 0
    crack_percentages = []

    for name in image_names:
        image_path = Path(images_dir) / name
        mask_path = masks_path / name

        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

        if image is None:
            missing_images.append(name)
            continue
        if mask is None:
            missing_masks.append(name)
            continue
        if image.shape[:2] != mask.shape:
            dimension_errors.append(name)
            continue

        binary_mask = (mask > mask_threshold).astype(np.uint8)
        crack_pixels = int(binary_mask.sum())
        crack_percentages.append(float(crack_pixels / binary_mask.size * 100.0))
        if crack_pixels == 0:
            empty_masks += 1
        valid_pairs += 1

    percentages = np.asarray(crack_percentages, dtype=np.float64)
    return {
        "image_count": len(image_names),
        "valid_pairs": valid_pairs,
        "missing_images": missing_images,
        "missing_masks": missing_masks,
        "dimension_errors": dimension_errors,
        "empty_masks": empty_masks,
        "crack_percentage_min": float(percentages.min()) if percentages.size else None,
        "crack_percentage_max": float(percentages.max()) if percentages.size else None,
        "crack_percentage_mean": float(percentages.mean()) if percentages.size else None,
        "mask_threshold": mask_threshold,
    }
