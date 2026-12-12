"""
Unified entry point for concrete-crack segmentation.

This module reuses the segmentation methods already implemented in
python.src.segmentation and provides a consistent result format for the web app and CLI.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .segmentation import run_pipeline_details, run_pipeline_rgb

AVAILABLE_METHODS = (
    "Baseline 1",
    "Baseline 2",
    "Pipeline A",
    "Pipeline B (C=33)",
    "Pipeline C",
)


def load_rgb_image(image_path: str | Path) -> np.ndarray:
    """Read an image from disk and return an RGB uint8 array."""
    path = Path(image_path)
    if not path.is_file():
        raise FileNotFoundError(f"Image file not found: {path}")

    image_bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise ValueError(f"Could not read image: {path}")

    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)


def create_overlay(
    image_rgb: np.ndarray,
    mask: np.ndarray,
    alpha: float = 0.45,
) -> np.ndarray:
    """Highlight predicted crack pixels in red over the original RGB image."""
    image = np.asarray(image_rgb)
    binary = np.asarray(mask) > 0

    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("image_rgb must have shape (height, width, 3)")
    if binary.shape != image.shape[:2]:
        raise ValueError("mask dimensions must match the image")
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be between 0 and 1")

    output = image.astype(np.float32).copy()
    red = np.zeros_like(output)
    red[..., 0] = 255
    output[binary] = (
        (1.0 - alpha) * output[binary] + alpha * red[binary]
    )
    return np.clip(output, 0, 255).astype(np.uint8)


def process_image(
    image_rgb: np.ndarray,
    method: str = "Baseline 1",
    overlay_alpha: float = 0.45,
) -> dict[str, Any]:
    """Run one existing segmentation method and return outputs and metrics."""
    if method not in AVAILABLE_METHODS:
        raise ValueError(
            f"Unknown method '{method}'. Choose one of: "
            + ", ".join(AVAILABLE_METHODS)
        )

    image = np.asarray(image_rgb)
    if image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)

    mask, measurements, stages = run_pipeline_details(image, method)
    mask = (mask > 0).astype(np.uint8) * 255
    overlay = create_overlay(image, mask, alpha=overlay_alpha)
    stage_results = []
    for stage in stages:
        stage_image = np.asarray(stage["image"])
        if stage_image.dtype != np.uint8:
            values = stage_image.astype(np.float32)
            low, high = float(values.min()), float(values.max())
            if high > low:
                values = (values - low) * (255.0 / (high - low))
            stage_image = np.clip(values, 0, 255).astype(np.uint8)
        stage_results.append({
            "name": stage["name"],
            "image": stage_image,
            "time_ms": float(stage["time_ms"]),
        })

    return {
        "method": method,
        "mask": mask,
        "overlay": overlay,
        "measurements": measurements,
        "stages": stage_results,
        "processing_time_ms": sum(stage["time_ms"] for stage in stage_results),
    }


def process_file(
    image_path: str | Path,
    method: str = "Baseline 1",
    overlay_alpha: float = 0.45,
) -> dict[str, Any]:
    """Load an image and run the selected segmentation method."""
    image_rgb = load_rgb_image(image_path)
    result = process_image(image_rgb, method, overlay_alpha)
    result["image_rgb"] = image_rgb
    result["image_path"] = str(Path(image_path))
    return result


def save_result(
    result: dict[str, Any],
    output_dir: str | Path,
    image_stem: str = "crack_result",
) -> tuple[Path, Path]:
    """Save the binary mask and RGB overlay as PNG files."""
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)

    mask_path = destination / f"{image_stem}_mask.png"
    overlay_path = destination / f"{image_stem}_overlay.png"

    if not cv2.imwrite(str(mask_path), result["mask"]):
        raise OSError(f"Could not save mask to {mask_path}")

    overlay_bgr = cv2.cvtColor(result["overlay"], cv2.COLOR_RGB2BGR)
    if not cv2.imwrite(str(overlay_path), overlay_bgr):
        raise OSError(f"Could not save overlay to {overlay_path}")

    return mask_path, overlay_path
