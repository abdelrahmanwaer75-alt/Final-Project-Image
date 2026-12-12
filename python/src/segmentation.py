"""
Segmentation and edge-detection utilities for Concrete Crack Detection.

Notebook-aligned functions:
- edge_responses(): Roberts, Prewitt, Sobel, Laplacian and LoG.
- threshold_variants(): Global 127, Otsu and Adaptive Gaussian thresholding.

Specification additions:
- point_detection(): isolated point response using a Laplacian-like kernel.
- line_detection(): horizontal, vertical and diagonal line responses.
- edge_linking(): Canny edges followed by morphological closing.
- hough_lines(): optional probabilistic Hough line detection.

All masks are returned as uint8 arrays containing 0 and 1 unless noted.
"""

import time
import cv2
import numpy as np
from .morphology import (
    fill_binary_holes,
    measure_mask,
    remove_small_components,
)


def to_gray_uint8(image, input_color="BGR"):
    """Convert a grayscale or 3-channel image to uint8 grayscale."""
    arr = np.asarray(image)
    if arr.ndim == 2:
        gray = arr
    elif arr.ndim == 3 and arr.shape[2] == 3:
        code = cv2.COLOR_RGB2GRAY if input_color.upper() == "RGB" else cv2.COLOR_BGR2GRAY
        gray = cv2.cvtColor(arr, code)
    else:
        raise ValueError("image must be a 2D grayscale or 3-channel image")
    if gray.dtype != np.uint8:
        gray = np.clip(gray, 0, 255).astype(np.uint8)
    return gray


def edge_responses(gray):
    """
    Return the five edge responses implemented in the final notebook cell 47.
    Responses are float32 magnitude/intensity arrays, not binary masks.
    """
    source = np.asarray(gray)
    x = (source if source.ndim == 2 else to_gray_uint8(source)).astype(np.float32)
    rx = cv2.filter2D(x, -1, np.array([[1, 0], [0, -1]], np.float32))
    ry = cv2.filter2D(x, -1, np.array([[0, 1], [-1, 0]], np.float32))
    kx = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], np.float32)
    px = cv2.filter2D(x, -1, kx)
    py = cv2.filter2D(x, -1, kx.T)
    sx = cv2.Sobel(x, -1, 1, 0, ksize=3)
    sy = cv2.Sobel(x, -1, 0, 1, ksize=3)
    return {
        "Roberts": cv2.magnitude(rx, ry),
        "Prewitt": cv2.magnitude(px, py),
        "Sobel": cv2.magnitude(sx, sy),
        "Laplacian": np.abs(cv2.Laplacian(x, -1, ksize=3)),
        "LoG": np.abs(cv2.Laplacian(cv2.GaussianBlur(x, (5, 5), 1), -1, ksize=3)),
    }


def threshold_variants(gray):
    """Notebook-aligned threshold methods; outputs binary uint8 masks (0/1)."""
    gray = to_gray_uint8(gray)
    _, global_mask = cv2.threshold(gray, 127, 1, cv2.THRESH_BINARY_INV)
    _, otsu_mask = cv2.threshold(
        gray, 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )
    adaptive_mask = cv2.adaptiveThreshold(
        gray, 1, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV, 31, 7
    )
    return {
        "Global 127": global_mask.astype(np.uint8),
        "Otsu": otsu_mask.astype(np.uint8),
        "Adaptive": adaptive_mask.astype(np.uint8),
    }


def point_detection(gray, threshold=30, absolute=True):
    """
    Detect isolated point-like intensity changes with a 3x3 point kernel.
    Returns (response, binary_mask). This is an additional specification
    feature; it is not one of the five notebook edge_responses.
    """
    x = to_gray_uint8(gray).astype(np.float32)
    kernel = np.array([[-1, -1, -1], [-1, 8, -1], [-1, -1, -1]], np.float32)
    response = cv2.filter2D(x, cv2.CV_32F, kernel)
    strength = np.abs(response) if absolute else response
    mask = (strength >= float(threshold)).astype(np.uint8)
    return response, mask


def line_detection(gray, threshold=30):
    """
    Detect horizontal, vertical, +45 and -45 degree line structures.
    Returns dictionaries of response arrays and binary masks.
    """
    x = to_gray_uint8(gray).astype(np.float32)
    kernels = {
        "Horizontal": np.array([[-1, -1, -1], [2, 2, 2], [-1, -1, -1]], np.float32),
        "Vertical": np.array([[-1, 2, -1], [-1, 2, -1], [-1, 2, -1]], np.float32),
        "Diagonal 45": np.array([[-1, -1, 2], [-1, 2, -1], [2, -1, -1]], np.float32),
        "Diagonal -45": np.array([[2, -1, -1], [-1, 2, -1], [-1, -1, 2]], np.float32),
    }
    responses = {name: cv2.filter2D(x, cv2.CV_32F, kernel)
                 for name, kernel in kernels.items()}
    masks = {name: (np.abs(response) >= float(threshold)).astype(np.uint8)
             for name, response in responses.items()}
    return responses, masks


def edge_linking(gray, low_threshold=50, high_threshold=150,
                 kernel_size=3, iterations=1):
    """
    Link nearby Canny edge fragments using morphological closing.
    Returns (initial_edges, linked_edges), both uint8 0/1 masks.
    """
    gray = to_gray_uint8(gray)
    if kernel_size < 1 or kernel_size % 2 == 0:
        raise ValueError("kernel_size must be a positive odd integer")
    edges = cv2.Canny(gray, int(low_threshold), int(high_threshold))
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (kernel_size, kernel_size)
    )
    linked = cv2.morphologyEx(
        edges, cv2.MORPH_CLOSE, kernel, iterations=int(iterations),
        borderType=cv2.BORDER_CONSTANT, borderValue=0,
    )
    return (edges > 0).astype(np.uint8), (linked > 0).astype(np.uint8)


def hough_lines(gray, low_threshold=50, high_threshold=150,
                rho=1, theta=np.pi / 180, threshold=30,
                min_line_length=20, max_line_gap=5):
    """
    Apply probabilistic Hough transform to Canny edges.
    Returns (edges, lines); lines is None when no line is detected.
    """
    gray = to_gray_uint8(gray)
    edges = cv2.Canny(gray, int(low_threshold), int(high_threshold))
    lines = cv2.HoughLinesP(
        edges, float(rho), float(theta), int(threshold),
        minLineLength=int(min_line_length), maxLineGap=int(max_line_gap)
    )
    return (edges > 0).astype(np.uint8), lines


def compare_thresholds(gray, ground_truth, metrics_fn=None, iou_fn=None):
    """
    Compare threshold masks against a ground-truth mask.
    Supply metrics_fn(gt, pred)->(precision, recall, f1) and
    iou_fn(gt, pred)->iou to use the project's shared metrics module.
    """
    gt = (np.asarray(ground_truth) > 0).astype(np.uint8)
    rows = []
    for name, pred in threshold_variants(gray).items():
        row = {"Method": name}
        if metrics_fn is not None:
            precision, recall, f1 = metrics_fn(gt, pred)
            row.update({"Precision": precision, "Recall": recall, "F1-score": f1})
        if iou_fn is not None:
            row["IoU"] = iou_fn(gt, pred)
        rows.append(row)
    return rows


# Classical crack-segmentation methods used in the final notebook.
def baseline_1(gray):
    """Global inverse threshold at 127 (notebook Baseline 1)."""
    gray = to_gray_uint8(gray)
    _, pred = cv2.threshold(gray, 127, 1, cv2.THRESH_BINARY_INV)
    return pred.astype(np.uint8)


def baseline_2(gray):
    """Otsu inverse threshold followed by 3x3 opening (Baseline 2)."""
    gray = to_gray_uint8(gray)
    _, pred = cv2.threshold(gray, 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    kernel = np.ones((3, 3), np.uint8)
    return cv2.morphologyEx(
        pred, cv2.MORPH_OPEN, kernel,
        borderType=cv2.BORDER_CONSTANT, borderValue=0,
    ).astype(np.uint8)


def numpy_otsu_threshold(gray):
    """Otsu threshold computed from a 256-bin NumPy histogram."""
    source = to_gray_uint8(gray)
    hist = np.bincount(source.ravel(), minlength=256).astype(np.float64)
    probabilities = hist / hist.sum()
    cumulative_probability = np.cumsum(probabilities)
    cumulative_mean = np.cumsum(probabilities * np.arange(256))
    total_mean = cumulative_mean[-1]
    denominator = cumulative_probability * (1.0 - cumulative_probability)
    between = np.zeros(256, dtype=np.float64)
    valid = denominator > 0
    between[valid] = (
        (total_mean * cumulative_probability[valid] - cumulative_mean[valid]) ** 2
        / denominator[valid]
    )
    return int(np.argmax(between))


def numpy_sobel_magnitude(gray):
    """Sobel magnitude in NumPy with replicated borders, returned as float32."""
    source = to_gray_uint8(gray).astype(np.float32)
    kx = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], np.float32)
    ky = kx.T
    padded = np.pad(source, 1, mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(padded, (3, 3))
    gx = np.sum(windows * kx, axis=(-2, -1))
    gy = np.sum(windows * ky, axis=(-2, -1))
    return np.hypot(gx, gy).astype(np.float32)


def compare_numpy_segmentation(gray):
    """Compare NumPy Otsu and Sobel with OpenCV under matching conventions."""
    source = to_gray_uint8(gray)
    numpy_threshold = numpy_otsu_threshold(source)
    cv_threshold, _ = cv2.threshold(
        source, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    sobel = numpy_sobel_magnitude(source)
    library_x = cv2.Sobel(
        source.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3,
        borderType=cv2.BORDER_REPLICATE,
    )
    library_y = cv2.Sobel(
        source.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3,
        borderType=cv2.BORDER_REPLICATE,
    )
    library_magnitude = cv2.magnitude(library_x, library_y)
    return {
        "otsu_threshold_numpy": numpy_threshold,
        "otsu_threshold_opencv": int(cv_threshold),
        "otsu_equal": bool(numpy_threshold == int(cv_threshold)),
        "sobel_max_absolute_difference": float(
            np.max(np.abs(sobel - library_magnitude))
        ),
    }


def pipeline_a(gray):
    """Spatial contrast enhancement and smoothing followed by Otsu thresholding."""
    gray = to_gray_uint8(gray)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    blurred = cv2.GaussianBlur(enhanced, (5, 5), 0)
    _, pred = cv2.threshold(
        blurred, 0, 1, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU
    )
    return pred.astype(np.uint8)


def pipeline_b(gray, c_value=33, median_size=5, clahe_clip=3.0,
               block_size=31, use_closing=True):
    """Median + CLAHE + adaptive threshold, with optional closing."""
    gray = to_gray_uint8(gray)
    median = cv2.medianBlur(gray, median_size) if median_size > 1 else gray.copy()
    clahe = cv2.createCLAHE(clipLimit=clahe_clip, tileGridSize=(8, 8))
    enhanced = clahe.apply(median)
    pred = cv2.adaptiveThreshold(
        enhanced, 1, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV, block_size, c_value
    )
    if use_closing:
        pred = cv2.morphologyEx(
            pred, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8),
            borderType=cv2.BORDER_CONSTANT, borderValue=0,
        )
    return pred.astype(np.uint8)


def pipeline_c(gray, kernel_size=9, min_area=20, fill_holes=True):
    """Black-hat, Otsu, closing, hole filling, and small-object removal."""
    gray = to_gray_uint8(gray)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    blackhat = cv2.morphologyEx(
        gray, cv2.MORPH_BLACKHAT, kernel,
        borderType=cv2.BORDER_CONSTANT, borderValue=0,
    )
    _, pred = cv2.threshold(blackhat, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    cleanup = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    refined = cv2.morphologyEx(
        pred, cv2.MORPH_CLOSE, cleanup,
        borderType=cv2.BORDER_CONSTANT, borderValue=0,
    )
    if fill_holes:
        refined = fill_binary_holes(refined)
    if min_area > 0:
        refined = remove_small_components(refined, min_area=min_area)
    return (refined > 0).astype(np.uint8)


def pipeline_b_ablation(gray, variant):
    """Ablation variants from the notebook; variant names are kept unchanged."""
    gray = to_gray_uint8(gray)
    median = cv2.medianBlur(gray, 5)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(median)
    if variant == "no_median":
        enhanced = clahe.apply(gray)
    if variant == "no_clahe":
        enhanced = median
    pred = cv2.adaptiveThreshold(
        enhanced, 1, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV, 31, 33
    )
    if variant == "no_closing":
        return pred.astype(np.uint8)
    if variant == "otsu_instead_adaptive":
        _, pred = cv2.threshold(
            enhanced, 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
        )
    return cv2.morphologyEx(
        pred, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8),
        borderType=cv2.BORDER_CONSTANT, borderValue=0,
    ).astype(np.uint8)


def run_pipeline_rgb(image_rgb, method="Baseline 1"):
    """Run a named notebook segmentation method on an RGB image."""
    image_rgb = np.asarray(image_rgb, dtype=np.uint8)
    if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        raise ValueError("image_rgb must be an RGB image with 3 channels")
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    methods = {
        "Baseline 1": baseline_1,
        "Baseline 2": baseline_2,
        "Pipeline A": pipeline_a,
        "Pipeline B (C=33)": lambda x: pipeline_b(x, c_value=33),
        "Pipeline C": pipeline_c,
    }
    if method not in methods:
        raise ValueError(f"Unknown method: {method}")
    pred = (np.asarray(methods[method](gray)) > 0).astype(np.uint8)
    measurement = measure_mask(pred)
    measurement.update({
        "crack_pixel_count": measurement["foreground_pixels"],
        "crack_area_fraction": measurement["foreground_fraction"],
        "image_height": int(pred.shape[0]),
        "image_width": int(pred.shape[1]),
    })
    return pred, measurement


def run_pipeline_details(image_rgb, method="Baseline 1"):
    """Run a pipeline and return every intermediate image and stage time."""
    image = np.asarray(image_rgb, dtype=np.uint8)
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("image_rgb must be an RGB image with 3 channels")
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    stages = [{"name": "Grayscale input", "image": gray, "time_ms": 0.0}]

    def apply(name, operation, value):
        started = time.perf_counter()
        result = operation(value)
        elapsed = (time.perf_counter() - started) * 1000.0
        stages.append({"name": name, "image": result, "time_ms": elapsed})
        return result

    if method == "Baseline 1":
        pred = apply("Fixed threshold 127", baseline_1, gray)
    elif method == "Baseline 2":
        otsu = apply("Otsu threshold", lambda x: cv2.threshold(
            x, 0, 1, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU
        )[1].astype(np.uint8), gray)
        pred = apply("3x3 opening", lambda x: cv2.morphologyEx(
            x, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8),
            borderType=cv2.BORDER_CONSTANT, borderValue=0,
        ), otsu)
    elif method == "Pipeline A":
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = apply("CLAHE enhancement", clahe.apply, gray)
        smooth = apply("Gaussian smoothing 5x5", lambda x: cv2.GaussianBlur(
            x, (5, 5), 0
        ), enhanced)
        pred = apply("Otsu threshold", lambda x: cv2.threshold(
            x, 0, 1, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU
        )[1].astype(np.uint8), smooth)
    elif method == "Pipeline B (C=33)":
        smooth = apply("Median smoothing 5x5", lambda x: cv2.medianBlur(x, 5), gray)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        enhanced = apply("CLAHE enhancement", clahe.apply, smooth)
        threshold = apply("Adaptive threshold", lambda x: cv2.adaptiveThreshold(
            x, 1, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV, 31, 33
        ), enhanced)
        pred = apply("3x3 closing", lambda x: cv2.morphologyEx(
            x, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8),
            borderType=cv2.BORDER_CONSTANT, borderValue=0,
        ), threshold)
    elif method == "Pipeline C":
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        enhanced = apply("Black-hat enhancement", lambda x: cv2.morphologyEx(
            x, cv2.MORPH_BLACKHAT, kernel,
            borderType=cv2.BORDER_CONSTANT, borderValue=0,
        ), gray)
        threshold = apply("Otsu threshold", lambda x: cv2.threshold(
            x, 0, 1, cv2.THRESH_BINARY | cv2.THRESH_OTSU
        )[1].astype(np.uint8), enhanced)
        small_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        pred = apply("Elliptical 3x3 closing", lambda x: cv2.morphologyEx(
            x, cv2.MORPH_CLOSE, small_kernel,
            borderType=cv2.BORDER_CONSTANT, borderValue=0,
        ), threshold)
        pred = apply("Hole filling", fill_binary_holes, pred)
        pred = apply("Remove components under 20 px", lambda x: (
            remove_small_components(x, min_area=20)
        ), pred)
    else:
        raise ValueError(f"Unknown method: {method}")

    binary = (np.asarray(pred) > 0).astype(np.uint8)
    measurement_start = time.perf_counter()
    measurement = measure_mask(binary)
    measurement_elapsed = (time.perf_counter() - measurement_start) * 1000.0
    stages.append({
        "name": "Connected-component measurement",
        "image": binary,
        "time_ms": measurement_elapsed,
    })
    measurement.update({
        "crack_pixel_count": measurement["foreground_pixels"],
        "crack_area_fraction": measurement["foreground_fraction"],
        "image_height": int(binary.shape[0]),
        "image_width": int(binary.shape[1]),
    })
    return binary, measurement, stages
