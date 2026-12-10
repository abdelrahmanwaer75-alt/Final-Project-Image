# evaluate.py - Evaluation metrics and connected-component measurements
# =====================================================================



import numpy as np
import cv2

__all__ = [
    "to_binary_mask",
    "calculate_mse", "calculate_psnr", "calculate_iou",
    "calculate_metrics", "confusion_counts",
    "crack_area_ratio",
    "label_components", "measure_components", "count_objects",
    "get_areas", "get_bounding_boxes", "summarize_mask",
    "draw_bounding_boxes",
    "evaluate_masks", "evaluate_dataset",
]


# --------------------------------------------------------------------------
# Input handling
# --------------------------------------------------------------------------
def to_binary_mask(mask):
    """Return a 2-D uint8 mask with values {0, 1} (any value > 0 becomes 1).
    """
    arr = np.asarray(mask)
    if arr.ndim == 3 and arr.shape[2] == 1:
        arr = arr[:, :, 0]
    if arr.ndim != 2:
        raise ValueError(
            f"A mask must be 2-D (H, W); got an array with shape {arr.shape}."
        )
    return (arr > 0).astype(np.uint8)


def _as_bool(mask):
    """Any-shape array -> bool (value > 0). Used by the overlap metrics, which
    (like the notebook versions) also work on small hand-made arrays."""
    return np.asarray(mask) > 0


def _check_same_shape(a, b):
    if a.shape != b.shape:
        raise ValueError(f"Shape mismatch: {a.shape} vs {b.shape}.")


# --------------------------------------------------------------------------
# Metrics (same definitions as in the notebook)
# --------------------------------------------------------------------------
def calculate_mse(original, processed):
    """Mean squared error between two images of the same shape."""
    original = np.asarray(original, dtype=np.float64)
    processed = np.asarray(processed, dtype=np.float64)
    _check_same_shape(original, processed)
    return float(np.mean((original - processed) ** 2))


def calculate_psnr(original, processed, max_pixel=255.0):
    """PSNR in dB for 8-bit images: 10 * log10(255^2 / MSE). Infinity if MSE = 0."""
    mse = calculate_mse(original, processed)
    if mse == 0:
        return float("inf")
    return float(10.0 * np.log10((max_pixel ** 2) / mse))


def confusion_counts(ground_truth, prediction):
    """Return (TP, FP, FN, TN) pixel counts as Python ints."""
    gt = _as_bool(ground_truth)
    pred = _as_bool(prediction)
    _check_same_shape(gt, pred)
    tp = int(np.logical_and(gt, pred).sum())
    fp = int(np.logical_and(~gt, pred).sum())
    fn = int(np.logical_and(gt, ~pred).sum())
    tn = int(np.logical_and(~gt, ~pred).sum())
    return tp, fp, fn, tn


def calculate_iou(ground_truth, prediction):
    """Intersection over Union of two binary masks (symmetric).
    """
    gt = _as_bool(ground_truth)
    pred = _as_bool(prediction)
    _check_same_shape(gt, pred)
    union = np.logical_or(gt, pred).sum()
    if union == 0:
        return 1.0
    return float(np.logical_and(gt, pred).sum() / union)


def calculate_metrics(ground_truth, prediction):
    """Return (precision, recall, f1) for a predicted mask.
    """
    tp, fp, fn, _ = confusion_counts(ground_truth, prediction)
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return float(precision), float(recall), float(f1)


def crack_area_ratio(mask, percent=True):
    """Crack-area ratio = crack pixels / total pixels (x 100 if percent=True).
    """
    m = to_binary_mask(mask)
    if m.size == 0:
        return 0.0
    fraction = float(m.sum()) / m.size
    return fraction * 100.0 if percent else fraction


# --------------------------------------------------------------------------
# Connected-component measurements
# --------------------------------------------------------------------------
def label_components(mask, connectivity=8):
    """Label connected foreground components.
    """
    if connectivity not in (4, 8):
        raise ValueError("connectivity must be 4 or 8.")
    return cv2.connectedComponentsWithStats(
        to_binary_mask(mask), connectivity=connectivity
    )


def measure_components(mask, connectivity=8, min_area=1):

    """Measure every object (connected component) in a predicted binary mask.
    """
    num, _, stats, centroids = label_components(mask, connectivity)
    objects = []
    for i in range(1, num):
        x, y, w, h, area = (int(v) for v in stats[i])
        if area < min_area:
            continue
        objects.append({
            "label": i,
            "area": area,
            "bbox": (x, y, w, h),
            "centroid": (float(centroids[i][0]), float(centroids[i][1])),
            "extent": area / float(w * h),
            "aspect_ratio": max(w, h) / float(min(w, h)),
        })
    return objects


def count_objects(mask, connectivity=8, min_area=1):
    """Number of connected objects in the mask (objects < min_area are ignored)."""
    return len(measure_components(mask, connectivity, min_area))


def get_areas(mask, connectivity=8, min_area=1):
    """List of object areas in pixels."""
    return [o["area"] for o in measure_components(mask, connectivity, min_area)]


def get_bounding_boxes(mask, connectivity=8, min_area=1):
    """List of (x, y, w, h) bounding boxes, one per object."""
    return [o["bbox"] for o in measure_components(mask, connectivity, min_area)]


def summarize_mask(mask, connectivity=8, min_area=1):
    """One-call measurement summary of a predicted mask.
    """
    m = to_binary_mask(mask)
    objects = measure_components(m, connectivity, min_area)
    areas = [o["area"] for o in objects]
    return {
        "object_count": len(objects),
        "total_crack_pixels": int(m.sum()),
        "crack_area_ratio_percent": crack_area_ratio(m, percent=True),
        "crack_area_fraction": crack_area_ratio(m, percent=False),
        "largest_object_area": max(areas) if areas else 0,
        "smallest_object_area": min(areas) if areas else 0,
        "mean_object_area": float(np.mean(areas)) if areas else 0.0,
        "areas": areas,
        "bounding_boxes": [o["bbox"] for o in objects],
        "image_height": int(m.shape[0]),
        "image_width": int(m.shape[1]),
    }


def draw_bounding_boxes(image, mask, color=(255, 0, 0), thickness=1,
                        connectivity=8, min_area=1):
    """Return a COPY of image with a rectangle around every object in mask.

    image : uint8 gray (H, W) or RGB (H, W, 3); gray is converted to RGB.
    color : RGB tuple (the output is an RGB image for matplotlib).
    """
    img = np.asarray(image)
    if img.ndim == 2:
        out = cv2.cvtColor(img.astype(np.uint8), cv2.COLOR_GRAY2RGB)
    elif img.ndim == 3 and img.shape[2] == 3:
        out = img.astype(np.uint8).copy()
    else:
        raise ValueError(f"image must be (H, W) or (H, W, 3); got {img.shape}.")
    if out.shape[:2] != to_binary_mask(mask).shape:
        raise ValueError("image and mask must have the same height and width.")
    for x, y, w, h in get_bounding_boxes(mask, connectivity, min_area):
        cv2.rectangle(out, (x, y), (x + w - 1, y + h - 1), color, thickness)
    return out


# --------------------------------------------------------------------------
# Evaluate predicted masks against ground truth
# --------------------------------------------------------------------------
def evaluate_masks(ground_truth, prediction, connectivity=8, min_area=1):
    """Evaluate ONE predicted mask. Returns a dict of metrics and measurements.

    Keys: IoU, Precision, Recall, F1, TP, FP, FN,
          Pred_area_percent, GT_area_percent, Pred_objects, GT_objects.
    """
    gt = to_binary_mask(ground_truth)
    pred = to_binary_mask(prediction)
    _check_same_shape(gt, pred)
    tp, fp, fn, _ = confusion_counts(gt, pred)
    precision, recall, f1 = calculate_metrics(gt, pred)
    return {
        "IoU": calculate_iou(gt, pred),
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
        "TP": tp, "FP": fp, "FN": fn,
        "Pred_area_percent": crack_area_ratio(pred),
        "GT_area_percent": crack_area_ratio(gt),
        "Pred_objects": count_objects(pred, connectivity, min_area),
        "GT_objects": count_objects(gt, connectivity, min_area),
    }


def evaluate_dataset(ground_truths, predictions, names=None,
                     connectivity=8, min_area=1):
    """Evaluate many predicted masks (per-image scores, then macro average).
    """
    if len(ground_truths) != len(predictions):
        raise ValueError("ground_truths and predictions must have the same length.")
    if names is not None and len(names) != len(predictions):
        raise ValueError("names must have the same length as predictions.")
    rows = []
    for i, (gt, pred) in enumerate(zip(ground_truths, predictions)):
        row = evaluate_masks(gt, pred, connectivity, min_area)
        if names is not None:
            row = {"filename": names[i], **row}
        rows.append(row)
    summary = {"N": len(rows)}
    if rows:
        for key in rows[0]:
            if key != "filename":
                summary[key] = float(np.mean([r[key] for r in rows]))
    return rows, summary


# --------------------------------------------------------------------------
# Self-test:  python evaluate.py
# --------------------------------------------------------------------------
def _self_test():
    # Hand-worked examples from Milestone 2, section 5.2
    assert abs(calculate_iou([1, 1, 0, 0], [1, 0, 1, 0]) - 1 / 3) < 1e-12
    assert calculate_mse([0, 0, 0, 0], [0, 0, 10, 10]) == 50.0
    assert abs(calculate_psnr([0, 0, 0, 0], [0, 0, 10, 10]) - 31.1411) < 1e-4
    assert calculate_psnr([5, 6], [5, 6]) == float("inf")
    assert calculate_iou([1, 0], [1, 0]) == 1.0
    assert calculate_iou(np.zeros((4, 4)), np.zeros((4, 4))) == 1.0

    # Precision / recall on a small case: GT = 2 pixels, prediction = 3 pixels, 1 overlap
    gt = np.array([[1, 1, 0], [0, 0, 0]])
    pr = np.array([[1, 0, 1], [0, 1, 0]])
    p, r, f = calculate_metrics(gt, pr)
    assert abs(p - 1 / 3) < 1e-12 and abs(r - 1 / 2) < 1e-12

    # Components: two separate objects + one diagonal pair (8-conn = 1 object, 4-conn = 2)
    m = np.zeros((20, 20), np.uint8)
    m[2:5, 2:8] = 1            # object 1: 3 x 6 = 18 px, bbox (2, 2, 6, 3)
    m[10:12, 12:13] = 1        # object 2: 2 px,          bbox (12, 10, 1, 2)
    m[15, 3] = 1
    m[16, 4] = 1               # diagonal pair
    assert count_objects(m) == 3
    assert count_objects(m, connectivity=4) == 4
    assert sorted(get_areas(m)) == [2, 2, 18]
    assert (2, 2, 6, 3) in get_bounding_boxes(m)
    assert (12, 10, 1, 2) in get_bounding_boxes(m)
    assert count_objects(m, min_area=5) == 1

    # Input formats: 0/255, bool and (H, W, 1) give the same answers
    assert count_objects(m * 255) == 3
    assert count_objects(m.astype(bool)) == 3
    assert count_objects(m[:, :, None]) == 3

    # Empty mask: no crash, sensible zeros
    s = summarize_mask(np.zeros((8, 8), np.uint8))
    assert s["object_count"] == 0 and s["areas"] == [] and s["bounding_boxes"] == []
    assert s["crack_area_ratio_percent"] == 0.0

    # Summary + area ratio
    s = summarize_mask(m)
    assert s["total_crack_pixels"] == 22 and s["object_count"] == 3
    assert abs(s["crack_area_ratio_percent"] - 100 * 22 / 400) < 1e-12
    assert abs(s["crack_area_fraction"] - 22 / 400) < 1e-12

    # Drawing boxes does not modify the input and keeps the shape
    img = np.full((20, 20), 128, np.uint8)
    boxed = draw_bounding_boxes(img, m)
    assert boxed.shape == (20, 20, 3) and img.max() == 128 and boxed.max() == 255

    # Dataset evaluation
    rows, summ = evaluate_dataset([m, m], [m, np.zeros_like(m)], names=["a", "b"])
    assert rows[0]["IoU"] == 1.0 and rows[1]["IoU"] == 0.0 and summ["IoU"] == 0.5

    # Error handling
    for bad in (lambda: to_binary_mask(np.zeros((4, 4, 3))),
                lambda: calculate_iou(np.zeros((4, 4)), np.zeros((5, 5))),
                lambda: label_components(m, connectivity=6)):
        try:
            bad()
        except ValueError:
            pass
        else:
            raise AssertionError("expected a ValueError")
    print("evaluate.py: all self-tests passed.")


if __name__ == "__main__":
    _self_test()
