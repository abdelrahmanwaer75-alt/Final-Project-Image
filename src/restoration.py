"""
Controlled noise and spatial restoration functions from the CSE281 notebook.

Notebook experiment:
- Noise: Gaussian, Salt-and-pepper, Speckle, Poisson
- Three fixed levels per noise type
- Seeds: 11, 22, 33
- Filters: No filter, Mean 3x3, Gaussian 3x3, Median 3x3
- Quality metrics: MSE and PSNR
"""

from __future__ import annotations

from typing import Dict, Iterable, Sequence

import cv2
import numpy as np
import pandas as pd


NOISE_LEVELS = {
    "Gaussian": (0.03, 0.07, 0.12),
    "Salt-and-pepper": (0.01, 0.04, 0.08),
    "Speckle": (0.05, 0.10, 0.20),
    "Poisson": (0.04, 0.08, 0.12),
}
DEFAULT_SEEDS = (11, 22, 33)
RESTORATION_METHODS = (
    "No filter",
    "Mean 3x3",
    "Gaussian 3x3",
    "Median 3x3",
)


def to_u8(image: np.ndarray) -> np.ndarray:
    """Clip values to [0, 255] and convert to uint8, as in the notebook."""
    return np.clip(image, 0, 255).astype(np.uint8)


def add_noise_u8(
    image: np.ndarray,
    noise_type: str,
    level: float,
    seed: int,
) -> np.ndarray:
    """Apply one of the four controlled noise models from the notebook."""
    if noise_type not in NOISE_LEVELS:
        raise ValueError(f"Unsupported noise type: {noise_type}")
    if level < 0:
        raise ValueError("level must be non-negative")

    rng = np.random.default_rng(seed)
    x = np.asarray(image).astype(np.float32) / 255.0

    if noise_type == "Gaussian":
        y = x + rng.normal(0, level, x.shape)
    elif noise_type == "Salt-and-pepper":
        y = x.copy()
        rnd = rng.random(x.shape)
        y[rnd < level / 2] = 0
        y[(rnd >= level / 2) & (rnd < level)] = 1
    elif noise_type == "Speckle":
        y = x + x * rng.normal(0, level, x.shape)
    elif noise_type == "Poisson":
        scale = max(1, int(1 / (level ** 2 + 1e-6)))
        y = rng.poisson(x * scale) / scale
    else:  # Defensive; all supported names are handled above.
        raise ValueError(noise_type)

    return to_u8(np.clip(y, 0, 1) * 255)


def restore_image(noisy: np.ndarray, method: str) -> np.ndarray:
    """Apply the exact spatial restoration choices used in the notebook."""
    if method == "Mean 3x3":
        return cv2.blur(noisy, (3, 3))
    if method == "Gaussian 3x3":
        return cv2.GaussianBlur(noisy, (3, 3), 0)
    if method == "Median 3x3":
        return cv2.medianBlur(noisy, 3)
    if method == "No filter":
        return noisy.copy()
    raise ValueError(f"Unsupported restoration method: {method}")


def calculate_mse(original: np.ndarray, processed: np.ndarray) -> float:
    """Calculate MSE using float64 arithmetic, matching the notebook."""
    original = np.asarray(original).astype(np.float64)
    processed = np.asarray(processed).astype(np.float64)
    if original.shape != processed.shape:
        raise ValueError("original and processed must have the same shape")
    return float(np.mean((original - processed) ** 2))


def calculate_psnr(original: np.ndarray, processed: np.ndarray) -> float:
    """Calculate PSNR in dB with max_pixel=255, matching the notebook."""
    mse = calculate_mse(original, processed)
    if mse == 0:
        return float("inf")
    return float(10 * np.log10((255.0 ** 2) / mse))


def run_restoration_benchmark(
    image: np.ndarray,
    noise_levels: Dict[str, Sequence[float]] | None = None,
    seeds: Iterable[int] = DEFAULT_SEEDS,
) -> pd.DataFrame:
    """
    Run the notebook's complete controlled restoration benchmark on one image.
    Returns one row per noise/level/seed/filter combination.
    """
    levels_by_noise = NOISE_LEVELS if noise_levels is None else noise_levels
    rows = []

    for noise_name, levels in levels_by_noise.items():
        for level in levels:
            for seed in seeds:
                noisy = add_noise_u8(image, noise_name, float(level), int(seed))
                for method in RESTORATION_METHODS:
                    restored = restore_image(noisy, method)
                    rows.append({
                        "Noise": noise_name,
                        "Level": float(level),
                        "Seed": int(seed),
                        "Filter": method,
                        "MSE": calculate_mse(image, restored),
                        "PSNR": calculate_psnr(image, restored),
                    })

    return pd.DataFrame(rows)


def summarize_restoration_benchmark(results: pd.DataFrame) -> pd.DataFrame:
    """Return mean and standard deviation grouped as in the notebook."""
    required = {"Noise", "Level", "Filter", "MSE", "PSNR"}
    missing = required.difference(results.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    return (
        results.groupby(["Noise", "Level", "Filter"])[["MSE", "PSNR"]]
        .agg(["mean", "std"])
        .round(3)
    )
