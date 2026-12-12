"""
Frequency-domain filters from the CSE281 notebook.

Supported filters:
- Ideal low-pass / high-pass
- Butterworth low-pass / high-pass
- Gaussian low-pass / high-pass

The function returns the filtered uint8 image, centred log spectrum before
filtering, and centred log spectrum after filtering.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np


def to_u8(image: np.ndarray) -> np.ndarray:
    """Clip values to [0, 255] and convert to uint8, as in the notebook."""
    return np.clip(image, 0, 255).astype(np.uint8)


def frequency_filter(
    image: np.ndarray,
    kind: str = "gaussian",
    mode: str = "low",
    d0: float = 30,
    order: int = 2,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Apply a frequency-domain filter using the notebook's FFT implementation.

    Args:
        image: 2-D grayscale image.
        kind: 'ideal', 'butterworth', or 'gaussian'.
        mode: 'low' or 'high'.
        d0: Cutoff frequency.
        order: Butterworth order.

    Returns:
        filtered_image, log_spectrum_before, log_spectrum_after
    """
    if kind not in ("ideal", "butterworth", "gaussian"):
        raise ValueError("kind must be 'ideal', 'butterworth', or 'gaussian'")
    if mode not in ("low", "high"):
        raise ValueError("mode must be 'low' or 'high'")
    if d0 < 0:
        raise ValueError("d0 must be non-negative")
    if order <= 0:
        raise ValueError("order must be positive")

    x = np.asarray(image).astype(np.float32)
    if x.ndim != 2:
        raise ValueError("frequency_filter expects a 2-D grayscale image")

    rows, cols = x.shape
    u = np.arange(rows) - rows // 2
    v = np.arange(cols) - cols // 2
    V, U = np.meshgrid(v, u)
    D = np.sqrt(U ** 2 + V ** 2)

    if kind == "ideal":
        h_low = (D <= d0).astype(np.float32)
    elif kind == "butterworth":
        h_low = 1 / (1 + (D / max(d0, 1e-6)) ** (2 * order))
    else:  # gaussian
        h_low = np.exp(-(D ** 2) / (2 * max(d0, 1e-6) ** 2))

    transfer = h_low if mode == "low" else 1 - h_low

    spectrum = np.fft.fftshift(np.fft.fft2(x))
    filtered_spectrum = spectrum * transfer
    output = np.real(np.fft.ifft2(np.fft.ifftshift(filtered_spectrum)))

    return (
        to_u8(output),
        np.log1p(np.abs(spectrum)),
        np.log1p(np.abs(filtered_spectrum)),
    )


def compare_spatial_and_frequency_gaussian(
    image: np.ndarray,
    spatial_kernel_size: int = 5,
    d0: float = 30,
) -> dict:
    """Create the same spatial-vs-frequency Gaussian comparison as the notebook."""
    import cv2

    spatial = cv2.GaussianBlur(image, (spatial_kernel_size, spatial_kernel_size), 0)
    frequency, spectrum_before, spectrum_after = frequency_filter(
        image, kind="gaussian", mode="low", d0=d0
    )
    return {
        "original": np.asarray(image),
        "spatial_gaussian": spatial,
        "frequency_gaussian": frequency,
        "spectrum_before": spectrum_before,
        "spectrum_after": spectrum_after,
    }


def compare_numpy_fft_with_opencv(image: np.ndarray, d0: float = 30.0) -> dict:
    """Check NumPy DFT/filter/IDFT values against OpenCV's complex DFT."""
    import cv2

    source = np.asarray(image, dtype=np.float32)
    if source.ndim != 2:
        raise ValueError("image must be a 2-D grayscale array")
    numpy_spectrum = np.fft.fftshift(np.fft.fft2(source))
    cv_spectrum = cv2.dft(source, flags=cv2.DFT_COMPLEX_OUTPUT)
    cv_complex = cv_spectrum[..., 0] + 1j * cv_spectrum[..., 1]
    cv_shifted = np.fft.fftshift(cv_complex)
    rows, cols = source.shape
    u = np.arange(rows) - rows // 2
    v = np.arange(cols) - cols // 2
    V, U = np.meshgrid(v, u)
    distance_squared = U ** 2 + V ** 2
    transfer = np.exp(-distance_squared / (2 * max(d0, 1e-6) ** 2))
    numpy_filtered = numpy_spectrum * transfer
    cv_filtered = cv_shifted * transfer
    cv_unshifted = np.fft.ifftshift(cv_filtered)
    cv_channels = np.dstack((cv_unshifted.real, cv_unshifted.imag)).astype(np.float32)
    cv_restored = cv2.idft(
        cv_channels, flags=cv2.DFT_SCALE | cv2.DFT_REAL_OUTPUT
    )
    numpy_restored = np.real(np.fft.ifft2(np.fft.ifftshift(numpy_filtered)))
    return {
        "forward_dft_max_absolute_difference": float(
            np.max(np.abs(numpy_spectrum - cv_shifted))
        ),
        "filtered_idft_max_absolute_difference": float(
            np.max(np.abs(numpy_restored - cv_restored))
        ),
    }
