"""
Morphological operations for concrete-crack binary masks.

Input masks may be uint8 images (0/255) or boolean arrays.
All functions return uint8 masks with values 0 and 255 unless documented.
"""
from __future__ import annotations

import cv2
import numpy as np


def to_binary_u8(mask, threshold: int = 127) -> np.ndarray:
    """Convert a grayscale/binary mask to uint8 values {0, 255}."""
    arr = np.asarray(mask)
    if arr.ndim == 3:
        arr = cv2.cvtColor(arr.astype(np.uint8), cv2.COLOR_BGR2GRAY)
    return np.where(arr > threshold, 255, 0).astype(np.uint8)


def make_structuring_element(size: int = 3, shape: str = "rect") -> np.ndarray:
    """Create an odd-sized structuring element: rect, ellipse, or cross."""
    if size < 1 or size % 2 == 0:
        raise ValueError("size must be a positive odd integer")
    shapes = {
        "rect": cv2.MORPH_RECT,
        "rectangle": cv2.MORPH_RECT,
        "ellipse": cv2.MORPH_ELLIPSE,
        "cross": cv2.MORPH_CROSS,
    }
    key = shape.lower()
    if key not in shapes:
        raise ValueError("shape must be 'rect', 'ellipse', or 'cross'")
    return cv2.getStructuringElement(shapes[key], (size, size))


def erosion(mask, size: int = 3, shape: str = "rect", iterations: int = 1) -> np.ndarray:
    binary = to_binary_u8(mask)
    kernel = make_structuring_element(size, shape)
    return cv2.erode(binary, kernel, iterations=iterations)


def dilation(mask, size: int = 3, shape: str = "rect", iterations: int = 1) -> np.ndarray:
    binary = to_binary_u8(mask)
    kernel = make_structuring_element(size, shape)
    return cv2.dilate(binary, kernel, iterations=iterations)


def opening(mask, size: int = 3, shape: str = "rect", iterations: int = 1) -> np.ndarray:
    binary = to_binary_u8(mask)
    kernel = make_structuring_element(size, shape)
    return cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=iterations)


def closing(mask, size: int = 3, shape: str = "rect", iterations: int = 1) -> np.ndarray:
    binary = to_binary_u8(mask)
    kernel = make_structuring_element(size, shape)
    return cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=iterations)


def fill_binary_holes(mask) -> np.ndarray:
    """Fill enclosed background regions while preserving the outer boundary."""
    binary = to_binary_u8(mask)
    h, w = binary.shape
    flood = binary.copy()
    flood_mask = np.zeros((h + 2, w + 2), np.uint8)
    cv2.floodFill(flood, flood_mask, (0, 0), 255)
    holes = cv2.bitwise_not(flood)
    return cv2.bitwise_or(binary, holes)


def remove_small_components(mask, min_area: int = 20) -> np.ndarray:
    """Remove foreground connected components smaller than min_area pixels."""
    if min_area < 0:
        raise ValueError("min_area must be non-negative")
    binary = to_binary_u8(mask)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    result = np.zeros_like(binary)
    for label in range(1, count):
        if stats[label, cv2.CC_STAT_AREA] >= min_area:
            result[labels == label] = 255
    return result


def connected_component_measurements(mask) -> list[dict]:
    """Return area, bounding box, and centroid for each foreground component."""
    binary = to_binary_u8(mask)
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(
        binary, connectivity=8
    )
    objects = []
    for label in range(1, count):
        x, y, width, height, area = stats[label].tolist()
        cx, cy = centroids[label].tolist()
        objects.append({
            "label": int(label),
            "area": int(area),
            "x": int(x),
            "y": int(y),
            "width": int(width),
            "height": int(height),
            "centroid_x": float(cx),
            "centroid_y": float(cy),
        })
    return objects


def measure_mask(mask) -> dict:
    """Measure foreground pixel area, fraction, and connected-object count."""
    binary = to_binary_u8(mask)
    objects = connected_component_measurements(binary)
    foreground = int(np.count_nonzero(binary))
    total = int(binary.size)
    return {
        "foreground_pixels": foreground,
        "foreground_fraction": float(foreground / total) if total else 0.0,
        "object_count": len(objects),
        "objects": objects,
    }


def structuring_element_study(
    predicted_mask,
    sizes=(3, 5, 7),
    shapes=("rect", "ellipse"),
    operation: str = "closing",
) -> list[dict]:
    """
    Apply one morphology operation to a PREDICTED mask across SE sizes/shapes.
    Returns masks and simple measurements for later metric comparison.
    """
    operations = {
        "erosion": erosion,
        "dilation": dilation,
        "opening": opening,
        "closing": closing,
    }
    key = operation.lower()
    if key not in operations:
        raise ValueError(f"Unsupported operation: {operation}")
    results = []
    for shape in shapes:
        for size in sizes:
            output = operations[key](predicted_mask, size=size, shape=shape)
            results.append({
                "operation": key,
                "size": int(size),
                "shape": shape,
                "mask": output,
                "measurements": measure_mask(output),
            })
    return results


def refine_predicted_mask(
    predicted_mask,
    closing_size: int = 3,
    opening_size: int = 3,
    min_area: int = 20,
    fill_holes: bool = False,
) -> np.ndarray:
    """A configurable refinement sequence applied to a predicted mask."""
    result = to_binary_u8(predicted_mask)
    if closing_size:
        result = closing(result, size=closing_size)
    if opening_size:
        result = opening(result, size=opening_size)
    if fill_holes:
        result = fill_binary_holes(result)
    if min_area > 0:
        result = remove_small_components(result, min_area=min_area)
    return result
