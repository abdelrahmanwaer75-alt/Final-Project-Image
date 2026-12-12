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

from .frequency import frequency_filter
from .metrics import calculate_mse, calculate_psnr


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
    "Max 3x3",
    "Min 3x3",
    "Midpoint 3x3",
    "Alpha-trimmed 3x3",
    "Frequency Gaussian LP D0=30",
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
    """Apply a spatial restoration filter using replicated image borders."""
    source = np.asarray(noisy, dtype=np.uint8)
    if method == "Mean 3x3":
        return cv2.blur(source, (3, 3), borderType=cv2.BORDER_REPLICATE)
    if method == "Gaussian 3x3":
        return cv2.GaussianBlur(
            source, (3, 3), 0, borderType=cv2.BORDER_REPLICATE
        )
    if method == "Frequency Gaussian LP D0=30":
        return frequency_filter(source, kind="gaussian", mode="low", d0=30)[0]
    if method == "Median 3x3":
        return numpy_order_filter(source, "median", 3)
    if method in ("Max 3x3", "Min 3x3", "Midpoint 3x3", "Alpha-trimmed 3x3"):
        operation = {
            "Max 3x3": "max",
            "Min 3x3": "min",
            "Midpoint 3x3": "midpoint",
            "Alpha-trimmed 3x3": "alpha-trimmed",
        }[method]
        return numpy_order_filter(source, operation, 3, trim=2)
    if method == "No filter":
        return source.copy()
    raise ValueError(f"Unsupported restoration method: {method}")


def numpy_order_filter(image, method="median", kernel_size=3, trim=2):
    """Apply order-statistic filters with replicated borders, using NumPy."""
    source = np.asarray(image)
    if source.ndim != 2:
        raise ValueError("image must be a 2-D grayscale array")
    if kernel_size < 1 or kernel_size % 2 == 0:
        raise ValueError("kernel_size must be a positive odd integer")
    if method not in {"median", "max", "min", "midpoint", "alpha-trimmed"}:
        raise ValueError(f"unsupported order filter: {method}")
    if trim < 0 or trim >= kernel_size * kernel_size:
        raise ValueError("trim must be between zero and the window size")
    pad = kernel_size // 2
    padded = np.pad(source, ((pad, pad), (pad, pad)), mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(
        padded, (kernel_size, kernel_size)
    ).reshape(source.shape[0], source.shape[1], -1)
    if method == "median":
        result = np.median(windows, axis=-1)
    elif method == "max":
        result = windows.max(axis=-1)
    elif method == "min":
        result = windows.min(axis=-1)
    elif method == "midpoint":
        result = (windows.max(axis=-1).astype(np.float64)
                  + windows.min(axis=-1)) / 2.0
    else:
        ordered = np.sort(windows.astype(np.float64), axis=-1)
        start = trim // 2
        stop = ordered.shape[-1] - (trim - start)
        result = ordered[..., start:stop].mean(axis=-1)
    return np.clip(np.rint(result), 0, 255).astype(np.uint8)


def compare_numpy_order_filters(image, kernel_size=3):
    """Compare NumPy order filters with equivalent OpenCV operations."""
    source = np.asarray(image, dtype=np.uint8)
    kernel = np.ones((kernel_size, kernel_size), dtype=np.uint8)
    replicated = cv2.copyMakeBorder(
        source, kernel_size // 2, kernel_size // 2,
        kernel_size // 2, kernel_size // 2, cv2.BORDER_REPLICATE,
    )
    library = {
        "median": cv2.medianBlur(replicated, kernel_size)[
            kernel_size // 2:-(kernel_size // 2),
            kernel_size // 2:-(kernel_size // 2),
        ],
        "max": cv2.dilate(replicated, kernel)[
            kernel_size // 2:-(kernel_size // 2),
            kernel_size // 2:-(kernel_size // 2),
        ],
        "min": cv2.erode(replicated, kernel)[
            kernel_size // 2:-(kernel_size // 2),
            kernel_size // 2:-(kernel_size // 2),
        ],
    }
    numpy_names = ("median", "max", "min")
    return {
        name: {
            "equal": bool(np.array_equal(
                numpy_order_filter(source, name, kernel_size), library[name]
            )),
            "max_absolute_difference": int(np.abs(
                numpy_order_filter(source, name, kernel_size).astype(np.int16)
                - library[name].astype(np.int16)
            ).max(initial=0)),
        }
        for name in numpy_names
    }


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
