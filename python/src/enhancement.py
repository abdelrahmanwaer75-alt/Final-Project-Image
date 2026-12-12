"""
Concrete Crack Detection - Image Enhancement Module

Reusable classical image-enhancement functions for grayscale or color images.
Color images are converted to grayscale before processing.

Dependencies:
    numpy
    opencv-python

All functions return uint8 images unless otherwise documented.
"""

from __future__ import annotations

from typing import Dict, Iterable, Optional, Tuple

import cv2
import numpy as np


def to_gray_uint8(image: np.ndarray, input_color: str = "BGR") -> np.ndarray:
    """Convert an input image to a 2-D grayscale uint8 image."""
    if image is None:
        raise ValueError("image cannot be None")

    arr = np.asarray(image)
    if arr.size == 0:
        raise ValueError("image cannot be empty")

    if arr.ndim == 3:
        if arr.shape[2] == 4:
            arr = cv2.cvtColor(arr, cv2.COLOR_BGRA2GRAY)
        elif arr.shape[2] == 3:
            code = cv2.COLOR_RGB2GRAY if input_color.upper() == "RGB" else cv2.COLOR_BGR2GRAY
            arr = cv2.cvtColor(arr, code)
        else:
            raise ValueError("Expected a 1-, 3-, or 4-channel image")
    elif arr.ndim != 2:
        raise ValueError("Expected a 2-D grayscale or 3-D color image")

    if arr.dtype == np.uint8:
        return arr.copy()

    arr = np.nan_to_num(arr.astype(np.float32))
    if arr.size and arr.max() <= 1.0 and arr.min() >= 0.0:
        arr = arr * 255.0
    return np.clip(arr, 0, 255).astype(np.uint8)


def negative_transform(image: np.ndarray) -> np.ndarray:
    """Apply the negative transformation: s = 255 - r."""
    gray = to_gray_uint8(image)
    return 255 - gray


def log_transform(image: np.ndarray, c: Optional[float] = None) -> np.ndarray:
    """Apply logarithmic intensity transformation."""
    gray = to_gray_uint8(image).astype(np.float32)
    if c is None:
        c = 255.0 / np.log1p(255.0)
    result = c * np.log1p(gray)
    return np.clip(result, 0, 255).astype(np.uint8)


def gamma_transform(image: np.ndarray, gamma: float = 1.0,
                    c: float = 1.0) -> np.ndarray:
    """Apply power-law (gamma) transformation."""
    if gamma <= 0:
        raise ValueError("gamma must be greater than zero")
    gray = to_gray_uint8(image).astype(np.float32) / 255.0
    result = c * np.power(gray, gamma) * 255.0
    return np.clip(result, 0, 255).astype(np.uint8)


def contrast_stretch(image: np.ndarray, low_percentile: float = 1.0,
                     high_percentile: float = 99.0) -> np.ndarray:
    """Stretch image contrast using percentile limits."""
    if not 0 <= low_percentile < high_percentile <= 100:
        raise ValueError("Invalid percentile range")
    gray = to_gray_uint8(image)
    low, high = np.percentile(gray, [low_percentile, high_percentile])
    if high <= low:
        return gray.copy()
    stretched = (gray.astype(np.float32) - low) * (255.0 / (high - low))
    return np.clip(stretched, 0, 255).astype(np.uint8)


def histogram_equalization(image: np.ndarray) -> np.ndarray:
    """Apply global histogram equalization."""
    return cv2.equalizeHist(to_gray_uint8(image))


def clahe_equalization(image: np.ndarray, clip_limit: float = 2.0,
                       tile_grid_size: Tuple[int, int] = (8, 8)) -> np.ndarray:
    """Apply CLAHE (adaptive histogram equalization with contrast limiting)."""
    gray = to_gray_uint8(image)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    return clahe.apply(gray)


def mean_smoothing(image: np.ndarray, kernel_size: int = 3) -> np.ndarray:
    """Apply a mean (average) smoothing filter."""
    _validate_kernel_size(kernel_size)
    return cv2.blur(to_gray_uint8(image), (kernel_size, kernel_size),
                    borderType=cv2.BORDER_REPLICATE)


def gaussian_smoothing(image: np.ndarray, kernel_size: int = 3,
                       sigma: float = 0) -> np.ndarray:
    """Apply Gaussian smoothing."""
    _validate_kernel_size(kernel_size)
    return cv2.GaussianBlur(to_gray_uint8(image), (kernel_size, kernel_size),
                            sigmaX=sigma, borderType=cv2.BORDER_REPLICATE)


def median_smoothing(image: np.ndarray, kernel_size: int = 3) -> np.ndarray:
    """Apply median smoothing."""
    _validate_kernel_size(kernel_size)
    return cv2.medianBlur(to_gray_uint8(image), kernel_size)


def laplacian_sharpening(image: np.ndarray, kernel_size: int = 3) -> np.ndarray:
    """Sharpen using the Laplacian operator."""
    if kernel_size not in (1, 3, 5, 7):
        raise ValueError("Laplacian kernel_size must be 1, 3, 5, or 7")
    gray = to_gray_uint8(image)
    lap = cv2.Laplacian(gray, cv2.CV_32F, ksize=kernel_size)
    sharpened = gray.astype(np.float32) - lap
    return np.clip(sharpened, 0, 255).astype(np.uint8)


def gradient_sharpening(image: np.ndarray, kernel_size: int = 3) -> np.ndarray:
    """Sharpen using the Sobel gradient magnitude."""
    if kernel_size not in (1, 3, 5, 7):
        raise ValueError("Sobel kernel_size must be 1, 3, 5, or 7")
    gray = to_gray_uint8(image)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=kernel_size)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=kernel_size)
    magnitude = cv2.magnitude(gx, gy)
    result = gray.astype(np.float32) + magnitude
    return np.clip(result, 0, 255).astype(np.uint8)


def numpy_mean_filter(image: np.ndarray, kernel_size: int = 3) -> np.ndarray:
    """Mean filter implemented with NumPy (replicated border padding)."""
    _validate_kernel_size(kernel_size)
    gray = to_gray_uint8(image).astype(np.float32)
    pad = kernel_size // 2
    padded = np.pad(gray, ((pad, pad), (pad, pad)), mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(
        padded, (kernel_size, kernel_size)
    )
    return np.clip(np.rint(windows.mean(axis=(-2, -1))), 0, 255).astype(np.uint8)


def numpy_laplacian_sharpen(image: np.ndarray) -> np.ndarray:
    """Laplacian sharpening implemented with a 4-neighbour NumPy kernel."""
    gray = to_gray_uint8(image).astype(np.float32)
    kernel = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float32)
    padded = np.pad(gray, 1, mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(padded, (3, 3))
    lap = np.sum(windows * kernel, axis=(-2, -1))
    return np.clip(gray - lap, 0, 255).astype(np.uint8)


def compare_numpy_with_opencv(image: np.ndarray,
                              kernel_sizes: Iterable[int] = (3, 5, 7)) -> Dict[str, dict]:
    """Compare NumPy and OpenCV mean filtering using MAE and maximum error."""
    gray = to_gray_uint8(image)
    results = {}
    for size in kernel_sizes:
        np_result = numpy_mean_filter(gray, size)
        cv_result = mean_smoothing(gray, size)
        difference = np.abs(np_result.astype(np.int16) - cv_result.astype(np.int16))
        results[str(size)] = {
            "mae": float(difference.mean()),
            "max_absolute_error": int(difference.max()),
        }
    return results


def enhancement_comparison(image: np.ndarray) -> Dict[str, np.ndarray]:
    """Return a dictionary of the main enhancement outputs for one image."""
    gray = to_gray_uint8(image)
    return {
        "original": gray,
        "negative": negative_transform(gray),
        "log": log_transform(gray),
        "gamma_0_5": gamma_transform(gray, gamma=0.5),
        "gamma_1_5": gamma_transform(gray, gamma=1.5),
        "contrast_stretch": contrast_stretch(gray),
        "histogram_equalization": histogram_equalization(gray),
        "clahe": clahe_equalization(gray),
        "mean_smoothing": mean_smoothing(gray, 3),
        "gaussian_smoothing": gaussian_smoothing(gray, 3),
        "median_smoothing": median_smoothing(gray, 3),
        "laplacian_sharpening": laplacian_sharpening(gray),
        "gradient_sharpening": gradient_sharpening(gray),
    }


def kernel_size_study(image: np.ndarray,
                      kernel_sizes: Iterable[int] = (3, 5, 7)) -> Dict[str, dict]:
    """Generate mean, Gaussian, and median results for each kernel size."""
    gray = to_gray_uint8(image)
    study = {}
    for size in kernel_sizes:
        _validate_kernel_size(size)
        study[str(size)] = {
            "mean": mean_smoothing(gray, size),
            "gaussian": gaussian_smoothing(gray, size),
            "median": median_smoothing(gray, size),
        }
    return study


def histogram_data(image: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return grayscale histogram counts and bin centres (0..255)."""
    gray = to_gray_uint8(image)
    counts = cv2.calcHist([gray], [0], None, [256], [0, 256]).flatten()
    return counts, np.arange(256)


def save_enhancement_results(results: Dict[str, np.ndarray],
                             output_dir: str) -> None:
    """Save each result image as PNG inside output_dir."""
    from pathlib import Path

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    for name, image in results.items():
        output_path = destination / f"{name}.png"
        if not cv2.imwrite(str(output_path), to_gray_uint8(image)):
            raise IOError(f"Could not save image: {output_path}")


def _validate_kernel_size(kernel_size: int) -> None:
    if not isinstance(kernel_size, int) or kernel_size <= 0 or kernel_size % 2 == 0:
        raise ValueError("kernel_size must be a positive odd integer")


def numpy_box_blur_valid(image, kernel_size=3):
    """Cell-24 box blur with edge padding, preserving the notebook algorithm."""
    image = np.asarray(image, dtype=np.float64)
    k = int(kernel_size)
    if k < 1 or k % 2 == 0:
        raise ValueError("kernel_size must be a positive odd integer")
    pad = k // 2
    padded = np.pad(image, ((pad, pad), (pad, pad)), mode="edge")
    out = np.zeros_like(image, dtype=np.float64)
    for y in range(image.shape[0]):
        for x in range(image.shape[1]):
            out[y, x] = padded[y:y+k, x:x+k].mean()
    return out


def numpy_box_blur_reflect(image, k=3):
    """Cell-51 box blur with reflect padding, preserving the notebook algorithm."""
    x = np.asarray(image, dtype=np.float64)
    p = k // 2
    xp = np.pad(x, ((p, p), (p, p)), mode="reflect")
    out = np.zeros_like(x)
    for r in range(x.shape[0]):
        for c in range(x.shape[1]):
            out[r, c] = xp[r:r+k, c:c+k].mean()
    return out
