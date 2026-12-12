"""
Morphological operations for concrete-crack binary masks.

Input masks may be uint8 images (0/1 or 0/255) or boolean arrays.
Core OpenCV morphology returns 0/255; hole filling and component removal
preserve the input binary encoding (0/1 or 0/255).
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage as ndi


def to_binary_u8(mask, threshold: int = 127) -> np.ndarray:
    """Convert a grayscale/binary mask to uint8 values {0, 255}."""
    arr = np.asarray(mask)
    if arr.ndim == 3:
        arr = cv2.cvtColor(arr.astype(np.uint8), cv2.COLOR_BGR2GRAY)
    # Notebook masks are commonly encoded as 0/1; treating them with a
    # 127 threshold would incorrectly erase every foreground pixel.
    if arr.dtype == np.bool_ or (arr.size and np.nanmax(arr) <= 1):
        foreground = arr > 0
    else:
        foreground = arr > threshold
    return np.where(foreground, 255, 0).astype(np.uint8)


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
    return cv2.erode(binary, kernel, iterations=iterations,
                     borderType=cv2.BORDER_CONSTANT, borderValue=0)


def dilation(mask, size: int = 3, shape: str = "rect", iterations: int = 1) -> np.ndarray:
    binary = to_binary_u8(mask)
    kernel = make_structuring_element(size, shape)
    return cv2.dilate(binary, kernel, iterations=iterations,
                      borderType=cv2.BORDER_CONSTANT, borderValue=0)


def opening(mask, size: int = 3, shape: str = "rect", iterations: int = 1) -> np.ndarray:
    binary = to_binary_u8(mask)
    kernel = make_structuring_element(size, shape)
    return cv2.morphologyEx(
        binary, cv2.MORPH_OPEN, kernel, iterations=iterations,
        borderType=cv2.BORDER_CONSTANT, borderValue=0,
    )


def closing(mask, size: int = 3, shape: str = "rect", iterations: int = 1) -> np.ndarray:
    binary = to_binary_u8(mask)
    kernel = make_structuring_element(size, shape)
    return cv2.morphologyEx(
        binary, cv2.MORPH_CLOSE, kernel, iterations=iterations,
        borderType=cv2.BORDER_CONSTANT, borderValue=0,
    )


def fill_binary_holes(mask) -> np.ndarray:
    """Fill enclosed background regions, preserving the input mask encoding."""
    source = np.asarray(mask)
    unit_encoding = source.dtype == np.bool_ or (source.size and np.nanmax(source) <= 1)
    binary = to_binary_u8(source)
    filled = ndi.binary_fill_holes(binary > 0).astype(np.uint8)
    return filled if unit_encoding else filled * 255


def remove_small_components(mask, min_area: int = 20) -> np.ndarray:
    """Remove small foreground components, preserving the input mask encoding."""
    if min_area < 0:
        raise ValueError("min_area must be non-negative")
    source = np.asarray(mask)
    unit_encoding = source.dtype == np.bool_ or (source.size and np.nanmax(source) <= 1)
    binary = to_binary_u8(source)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    result = np.zeros_like(binary)
    foreground_value = 1 if unit_encoding else 255
    for label in range(1, count):
        if stats[label, cv2.CC_STAT_AREA] >= min_area:
            result[labels == label] = foreground_value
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


def numpy_binary_morphology(mask, kernel, operation="erosion"):
    """NumPy erosion/dilation with a zero-valued constant border."""
    mask = np.asarray(mask).astype(bool)
    kernel = np.asarray(kernel).astype(bool)
    if operation not in ("erosion", "dilation"):
        raise ValueError("operation must be erosion or dilation")
    kh, kw = kernel.shape
    py, px = kh // 2, kw // 2
    padded = np.pad(mask, ((py, py), (px, px)), mode="constant",
                    constant_values=0)
    out = np.zeros(mask.shape, dtype=bool)
    active = np.argwhere(kernel)
    for y in range(mask.shape[0]):
        for x in range(mask.shape[1]):
            vals = [padded[y + dy, x + dx] for dy, dx in active]
            out[y, x] = all(vals) if operation == "erosion" else any(vals)
    return out.astype(np.uint8)


def numpy_dilate(mask, kernel):
    """NumPy dilation from notebook cell 51 (outside pixels are zero)."""
    m = np.asarray(mask, dtype=np.uint8)
    k = np.asarray(kernel, dtype=np.uint8)
    py, px = k.shape[0] // 2, k.shape[1] // 2
    padded = np.pad(m, ((py, py), (px, px)), mode="constant", constant_values=0)
    out = np.zeros_like(m)
    active = k > 0
    for r in range(m.shape[0]):
        for c in range(m.shape[1]):
            out[r, c] = np.max(padded[r:r+k.shape[0], c:c+k.shape[1]][active])
    return out


def numpy_erode(mask, kernel):
    """NumPy erosion from notebook cell 51 (outside pixels are zero)."""
    m = np.asarray(mask, dtype=np.uint8)
    k = np.asarray(kernel, dtype=np.uint8)
    py, px = k.shape[0] // 2, k.shape[1] // 2
    padded = np.pad(m, ((py, py), (px, px)), mode="constant", constant_values=0)
    out = np.zeros_like(m)
    active = k > 0
    for r in range(m.shape[0]):
        for c in range(m.shape[1]):
            out[r, c] = np.all(
                padded[r:r+k.shape[0], c:c+k.shape[1]][active] == 1
            )
    return out.astype(np.uint8)


def compare_numpy_morphology(mask, kernel):
    """Compare NumPy erosion/dilation to OpenCV with zero-valued borders."""
    source = (np.asarray(mask) > 0).astype(np.uint8)
    structure = (np.asarray(kernel) > 0).astype(np.uint8)
    if source.ndim != 2 or structure.ndim != 2:
        raise ValueError("mask and kernel must be two-dimensional")
    options = {"borderType": cv2.BORDER_CONSTANT, "borderValue": 0}
    numpy_results = {
        "erosion": numpy_erode(source, structure),
        "dilation": numpy_dilate(source, structure),
    }
    library_results = {
        "erosion": cv2.erode(source, structure, **options),
        "dilation": cv2.dilate(source, structure, **options),
    }
    return {
        name: {
            "numpy": numpy_results[name],
            "opencv": library_results[name],
            "equal": bool(np.array_equal(numpy_results[name], library_results[name])),
            "max_absolute_difference": int(np.abs(
                numpy_results[name].astype(np.int16)
                - library_results[name].astype(np.int16)
            ).max(initial=0)),
        }
        for name in numpy_results
    }
