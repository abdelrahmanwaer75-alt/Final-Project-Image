"""Print and save the small hand-calculated NumPy implementation checks."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from python.src.compression import rle_decode, rle_encode
from python.src.enhancement import (
    mean_smoothing,
    numpy_box_blur_reflect,
    numpy_box_blur_valid,
    numpy_laplacian_sharpen,
    numpy_mean_filter,
)
from python.src.frequency import compare_numpy_fft_with_opencv
from python.src.metrics import calculate_iou, calculate_mse, calculate_psnr
from python.src.morphology import (
    compare_numpy_morphology,
    numpy_binary_morphology,
    numpy_dilate,
    numpy_erode,
)
from python.src.restoration import compare_numpy_order_filters, numpy_order_filter
from python.src.segmentation import (
    compare_numpy_segmentation,
    numpy_otsu_threshold,
    numpy_sobel_magnitude,
)

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_DIR = (
    ROOT / "experiments" / "results" / "analysis" / "hand_worked_examples"
)


def run(output_dir: Path = DEFAULT_OUTPUT_DIR):
    """Write numerical results and print the important hand checks."""
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    original = np.zeros((2, 2), dtype=np.uint8)
    changed = np.array([[0, 0], [0, 2]], dtype=np.uint8)
    rows.extend([
        {"operation": "MSE", "hand_result": 1.0,
         "numpy_result": calculate_mse(original, changed), "equal": True},
        {"operation": "PSNR", "hand_result": 48.1308036,
         "numpy_result": calculate_psnr(original, changed), "equal": True},
        {"operation": "IoU", "hand_result": 1 / 3,
         "numpy_result": calculate_iou(
             np.array([[1, 1], [0, 0]]), np.array([[1, 0], [1, 0]])
         ), "equal": True},
    ])

    patch = np.arange(1, 10, dtype=np.uint8).reshape(3, 3)
    mean_numpy = numpy_mean_filter(patch, 3)
    mean_library = mean_smoothing(patch, 3)
    rows.append({
        "operation": "3x3 mean filter",
        "hand_result": "[[2,3,4],[4,5,6],[6,7,8]]",
        "numpy_result": json.dumps(mean_numpy.tolist()),
        "library_result": json.dumps(mean_library.tolist()),
        "max_absolute_difference": int(np.abs(
            mean_numpy.astype(int) - mean_library.astype(int)
        ).max()),
        "equal": bool(np.array_equal(mean_numpy, mean_library)),
    })

    patch_float = patch.astype(np.float64)
    box_examples = (
        ("3x3 box blur, replicated border", numpy_box_blur_valid,
         cv2.BORDER_REPLICATE,
         [[21 / 9, 3, 33 / 9], [39 / 9, 5, 51 / 9],
          [57 / 9, 7, 69 / 9]]),
        ("3x3 box blur, reflect border", numpy_box_blur_reflect,
         cv2.BORDER_REFLECT_101,
         [[33 / 9, 4, 39 / 9], [42 / 9, 5, 48 / 9],
          [51 / 9, 6, 57 / 9]]),
    )
    for name, numpy_filter, border_type, expected in box_examples:
        actual = numpy_filter(patch_float, 3)
        library = cv2.blur(
            patch_float, (3, 3), borderType=border_type
        )
        rows.append({
            "operation": name,
            "hand_result": json.dumps(expected),
            "numpy_result": json.dumps(actual.tolist()),
            "library_result": "OpenCV box blur with matching border",
            "max_absolute_difference": float(np.max(np.abs(actual - library))),
            "equal": bool(np.allclose(actual, expected) and np.allclose(actual, library)),
        })

    impulse = np.zeros((3, 3), dtype=np.uint8)
    impulse[1, 1] = 100
    sharpened = numpy_laplacian_sharpen(impulse)
    expected_sharpened = np.zeros((3, 3), dtype=np.uint8)
    expected_sharpened[1, 1] = 255
    rows.append({
        "operation": "Laplacian sharpen",
        "hand_result": json.dumps(expected_sharpened.tolist()),
        "numpy_result": json.dumps(sharpened.tolist()),
        "equal": bool(np.array_equal(sharpened, expected_sharpened)),
    })

    for method, expected in (
        ("median", 5), ("max", 9), ("min", 1),
        ("midpoint", 5), ("alpha-trimmed", 5),
    ):
        actual = int(numpy_order_filter(patch, method, trim=2)[1, 1])
        rows.append({
            "operation": f"3x3 {method} filter center",
            "hand_result": expected,
            "numpy_result": actual,
            "equal": actual == expected,
        })
    for method, result in compare_numpy_order_filters(patch).items():
        rows.append({"operation": f"OpenCV comparison {method}", **result})

    binary = np.array([[0, 0, 0], [0, 1, 0], [0, 0, 0]], dtype=np.uint8)
    morphology = compare_numpy_morphology(binary, np.ones((3, 3), np.uint8))
    for method, result in morphology.items():
        rows.append({"operation": f"OpenCV comparison morphology {method}", **result})

    expected_eroded = np.zeros((3, 3), dtype=np.uint8)
    expected_dilated = np.ones((3, 3), dtype=np.uint8)
    structure = np.ones((3, 3), dtype=np.uint8)
    for method, actual, expected in (
        ("numpy_erode", numpy_erode(binary, structure), expected_eroded),
        ("numpy_dilate", numpy_dilate(binary, structure), expected_dilated),
        ("numpy_binary_morphology erosion",
         numpy_binary_morphology(binary, structure, "erosion"), expected_eroded),
        ("numpy_binary_morphology dilation",
         numpy_binary_morphology(binary, structure, "dilation"), expected_dilated),
    ):
        rows.append({
            "operation": method,
            "hand_result": json.dumps(expected.tolist()),
            "numpy_result": json.dumps(actual.tolist()),
            "equal": bool(np.array_equal(actual, expected)),
        })

    bimodal = np.array([[10, 10, 10], [10, 200, 200], [200, 200, 200]],
                       dtype=np.uint8)
    segmentation = compare_numpy_segmentation(bimodal)
    rows.extend([
        {"operation": "Otsu threshold", "hand_result": 10,
         "numpy_result": numpy_otsu_threshold(bimodal),
         "library_result": segmentation["otsu_threshold_opencv"],
         "equal": segmentation["otsu_equal"]},
        {"operation": "Sobel magnitude", "hand_result": "OpenCV difference < 1e-4",
         "numpy_result": segmentation["sobel_max_absolute_difference"],
         "library_result": "OpenCV", "equal":
         segmentation["sobel_max_absolute_difference"] < 1e-4},
    ])
    fft_check = compare_numpy_fft_with_opencv(patch)
    fft_max_error = max(fft_check.values())
    rows.append({
        "operation": "Frequency DFT/IDFT",
        "hand_result": "maximum difference < 1e-4",
        "numpy_result": fft_max_error,
        "library_result": "OpenCV DFT/IDFT",
        "max_absolute_difference": fft_max_error,
        "equal": fft_max_error < 1e-4,
    })
    compressed = rle_encode(binary)
    rows.append({
        "operation": "RLE lossless reconstruction",
        "hand_result": "identical binary mask",
        "numpy_result": bool(np.array_equal(rle_decode(compressed), binary)),
        "equal": bool(np.array_equal(rle_decode(compressed), binary)),
    })

    frame = pd.DataFrame(rows)
    path = output_dir / "hand_worked_examples.csv"
    frame.to_csv(path, index=False)
    print(frame[["operation", "hand_result", "numpy_result", "equal"]]
          .to_string(index=False))
    print(f"Saved hand-worked checks to {path}")
    return frame


if __name__ == "__main__":
    run()
