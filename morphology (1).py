# morphology.py - Morphological operations for binary crack masks
# ================================================================

import numpy as np
import cv2

try:
    from evaluate import (
        to_binary_mask, calculate_iou, calculate_metrics,
        count_objects, crack_area_ratio,
    )
except ImportError:
    # Allows pasting evaluate.py into an earlier notebook cell instead of importing it.
    if "count_objects" not in globals():
        raise ImportError("evaluate.py must be in the same folder as morphology.py "
                          "(or run its code in an earlier cell).")

__all__ = [
    "get_structuring_element", "erosion", "dilation", "opening", "closing",
    "apply_operation", "fill_holes", "remove_small_objects",
    "remove_small_components", "refine_mask",
    "compare_structuring_elements", "compare_structuring_elements_dataset",
    "plot_structuring_element_comparison", "show_operations",
    "SHAPES", "OPERATIONS",
]

# Canonical shape names (aliases are accepted by get_structuring_element)
SHAPES = ("rect", "ellipse", "cross")
OPERATIONS = ("erosion", "dilation", "opening", "closing")

_SHAPE_CODES = {
    "rect": cv2.MORPH_RECT,
    "rectangle": cv2.MORPH_RECT,
    "ellipse": cv2.MORPH_ELLIPSE,
    "cross": cv2.MORPH_CROSS,
}


# --------------------------------------------------------------------------
# Structuring element
# --------------------------------------------------------------------------
def get_structuring_element(shape="rect", size=3):
    """Return a size x size structuring element (uint8 array of 0/1).

    shape : "rect" / "rectangle", "ellipse" or "cross".
    size  : odd integer >= 1.
    """
    key = str(shape).lower()
    if key not in _SHAPE_CODES:
        raise ValueError(
            f"Unknown shape '{shape}'. Use one of: rect, ellipse, cross."
        )
    if int(size) != size or size < 1 or int(size) % 2 == 0:
        raise ValueError(f"size must be an odd integer >= 1; got {size}.")
    return cv2.getStructuringElement(_SHAPE_CODES[key], (int(size), int(size)))


# --------------------------------------------------------------------------
# Basic operations
# --------------------------------------------------------------------------
def erosion(mask, size=3, shape="rect", iterations=1):
    """Binary erosion: thins cracks and removes very thin / small parts."""
    kernel = get_structuring_element(shape, size)
    return cv2.erode(to_binary_mask(mask), kernel, iterations=iterations)


def dilation(mask, size=3, shape="rect", iterations=1):
    """Binary dilation: thickens cracks and expands foreground."""
    kernel = get_structuring_element(shape, size)
    return cv2.dilate(to_binary_mask(mask), kernel, iterations=iterations)


def opening(mask, size=3, shape="rect", iterations=1):
    """Erosion then dilation: removes small specks (may also remove thin cracks)."""
    kernel = get_structuring_element(shape, size)
    return cv2.morphologyEx(to_binary_mask(mask), cv2.MORPH_OPEN, kernel,
                            iterations=iterations)


def closing(mask, size=3, shape="rect", iterations=1):
    """Dilation then erosion: bridges small gaps and fills small holes in cracks."""
    kernel = get_structuring_element(shape, size)
    return cv2.morphologyEx(to_binary_mask(mask), cv2.MORPH_CLOSE, kernel,
                            iterations=iterations)


_OPERATION_FUNCS = {
    "erosion": erosion,
    "dilation": dilation,
    "opening": opening,
    "closing": closing,
}


def apply_operation(mask, operation, size=3, shape="rect", iterations=1):
    """Apply one of "erosion", "dilation", "opening", "closing" by name.

    Useful for loops over operations. operation="none" returns the cleaned
    (uint8 {0,1}) copy of the input unchanged.
    """
    name = str(operation).lower()
    if name == "none":
        return to_binary_mask(mask)
    if name not in _OPERATION_FUNCS:
        raise ValueError(
            f"Unknown operation '{operation}'. Use one of: "
            f"{', '.join(OPERATIONS)}, none."
        )
    return _OPERATION_FUNCS[name](mask, size=size, shape=shape,
                                 iterations=iterations)


# --------------------------------------------------------------------------
# Hole filling and small-object removal
# --------------------------------------------------------------------------
def fill_holes(mask, max_hole_area=None):
    """Fill holes (background regions completely surrounded by foreground).

    A hole is a background region that cannot reach the image border through
    4-connected background pixels (same definition as
    scipy.ndimage.binary_fill_holes).

    max_hole_area : None (default) fills every hole. If an integer is given,
        only holes with at most that many pixels are filled. This is useful
        for crack masks: a big hole enclosed by a crack network is usually a
        concrete block, not crack, and should stay background.
    """
    m = to_binary_mask(mask)
    h, w = m.shape
    # Pad with a 1-pixel background frame so the flood fill starts from a
    # background pixel and can travel around the whole image border.
    padded = cv2.copyMakeBorder(m, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    ff_mask = np.zeros((h + 4, w + 4), np.uint8)
    cv2.floodFill(padded, ff_mask, (0, 0), 2,
                  flags=4 | cv2.FLOODFILL_FIXED_RANGE)
    holes = (padded[1:-1, 1:-1] == 0).astype(np.uint8)   # background not reached

    if max_hole_area is not None and holes.any():
        num, labels, stats, _ = cv2.connectedComponentsWithStats(
            holes, connectivity=4)
        keep = stats[:, cv2.CC_STAT_AREA] <= max_hole_area
        keep[0] = False                                   # label 0 = not a hole
        holes = keep[labels].astype(np.uint8)

    return np.maximum(m, holes).astype(np.uint8)


def remove_small_objects(mask, min_area=8, connectivity=8):
    """Remove connected components with fewer than min_area pixels.

    min_area     : objects with area >= min_area are kept.
    connectivity : 4 or 8 (default 8, diagonal pixels belong to one object).
    """
    if connectivity not in (4, 8):
        raise ValueError("connectivity must be 4 or 8.")
    m = to_binary_mask(mask)
    num, labels, stats, _ = cv2.connectedComponentsWithStats(
        m, connectivity=connectivity)
    keep = stats[:, cv2.CC_STAT_AREA] >= min_area
    keep[0] = False                                       # never keep background
    return keep[labels].astype(np.uint8)


# Name used in the notebook (cell "5. Morphology and measurement").
remove_small_components = remove_small_objects


def refine_mask(mask, close_size=3, close_shape="rect", fill=True,
                max_hole_area=None, min_area=8, connectivity=8):
    """Clean a PREDICTED mask: closing -> hole filling -> small-object removal.

    close_size    : size of the closing structuring element; None or 0 skips closing.
    close_shape   : "rect", "ellipse" or "cross".
    fill          : fill holes (see fill_holes; use max_hole_area to limit it).
    min_area      : remove objects smaller than this; 0 or 1 skips removal.
    Closing comes first so that gaps are bridged before objects are measured
    by area; small isolated false detections are removed last.
    """
    out = to_binary_mask(mask)
    if close_size:
        out = closing(out, size=close_size, shape=close_shape)
    if fill:
        out = fill_holes(out, max_hole_area=max_hole_area)
    if min_area and min_area > 1:
        out = remove_small_objects(out, min_area=min_area,
                                   connectivity=connectivity)
    return out


# --------------------------------------------------------------------------
# Structuring-element comparison (works on predicted masks)
# --------------------------------------------------------------------------
_FLOAT_KEYS = ("IoU", "Precision", "Recall", "F1",
               "Crack_pixels", "Area_percent", "Objects")


def _row(mask_out, gt_mask, operation, shape, size):
    """Measurements of one result mask as a dict (metrics are None without GT)."""
    row = {
        "operation": operation, "shape": shape, "size": size,
        "IoU": None, "Precision": None, "Recall": None, "F1": None,
        "Crack_pixels": int(mask_out.sum()),
        "Area_percent": crack_area_ratio(mask_out),
        "Objects": count_objects(mask_out),
    }
    if gt_mask is not None:
        row["IoU"] = calculate_iou(gt_mask, mask_out)
        row["Precision"], row["Recall"], row["F1"] = calculate_metrics(
            gt_mask, mask_out)
    return row


def compare_structuring_elements(pred_mask, gt_mask=None,
                                 shapes=SHAPES, sizes=(3, 5, 7),
                                 operations=OPERATIONS,
                                 include_reference=True):
    """Compare structuring-element shapes and sizes on ONE predicted mask.
    """
    pred = to_binary_mask(pred_mask)
    gt = None if gt_mask is None else to_binary_mask(gt_mask)
    if gt is not None and gt.shape != pred.shape:
        raise ValueError(f"Shape mismatch: {pred.shape} vs {gt.shape}.")
    rows = []
    if include_reference:
        rows.append(_row(pred, gt, "none", None, None))
    for operation in operations:
        for shape in shapes:
            for size in sizes:
                result = apply_operation(pred, operation, size=size, shape=shape)
                rows.append(_row(result, gt, operation, shape, size))
    return rows


def compare_structuring_elements_dataset(pred_masks, gt_masks=None,
                                         shapes=SHAPES, sizes=(3, 5, 7),
                                         operations=OPERATIONS,
                                         include_reference=True):
    """Same comparison as compare_structuring_elements, averaged over images.
    """
    if gt_masks is not None and len(gt_masks) != len(pred_masks):
        raise ValueError("pred_masks and gt_masks must have the same length.")
    if len(pred_masks) == 0:
        raise ValueError("pred_masks is empty.")

    sums, order = {}, []
    for i, pred in enumerate(pred_masks):
        gt = None if gt_masks is None else gt_masks[i]
        for row in compare_structuring_elements(
                pred, gt, shapes, sizes, operations, include_reference):
            key = (row["operation"], row["shape"], row["size"])
            if key not in sums:
                sums[key] = {k: [] for k in _FLOAT_KEYS}
                order.append(key)
            for k in _FLOAT_KEYS:
                if row[k] is not None:
                    sums[key][k].append(row[k])

    result = []
    for key in order:
        operation, shape, size = key
        row = {"operation": operation, "shape": shape, "size": size,
               "N": len(pred_masks)}
        for k in _FLOAT_KEYS:
            vals = sums[key][k]
            row[k] = float(np.mean(vals)) if vals else None
        result.append(row)
    return result


# --------------------------------------------------------------------------
# Figures (matplotlib is imported only when these are called)
# --------------------------------------------------------------------------
def plot_structuring_element_comparison(pred_mask, gt_mask=None,
                                        operation="closing",
                                        shapes=("rect", "ellipse"),
                                        sizes=(3, 5, 7),
                                        save_path=None, show=True):
    """Figure: one operation applied with every shape (rows) and size (columns).
    """
    import matplotlib.pyplot as plt

    pred = to_binary_mask(pred_mask)
    gt = None if gt_mask is None else to_binary_mask(gt_mask)
    n_rows, n_cols = len(shapes), len(sizes) + 1
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.2 * n_cols, 3.2 * n_rows),
                             squeeze=False)

    def title_for(label, m):
        if gt is None:
            return label
        return f"{label}\nIoU = {calculate_iou(gt, m):.4f}"

    for r, shape in enumerate(shapes):
        axes[r][0].imshow(pred, cmap="gray", vmin=0, vmax=1)
        axes[r][0].set_title(title_for("Predicted mask", pred), fontsize=9)
        for c, size in enumerate(sizes, start=1):
            out = apply_operation(pred, operation, size=size, shape=shape)
            axes[r][c].imshow(out, cmap="gray", vmin=0, vmax=1)
            axes[r][c].set_title(title_for(f"{operation}, {shape} {size}x{size}", out),
                                 fontsize=9)
    for ax in axes.ravel():
        ax.axis("off")
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    return fig


def show_operations(mask, size=3, shape="rect", gt_mask=None,
                    save_path=None, show=True):
    """Figure: original, erosion, dilation, opening and closing side by side.
    """
    import matplotlib.pyplot as plt

    m = to_binary_mask(mask)
    gt = None if gt_mask is None else to_binary_mask(gt_mask)
    panels = [("Original", m)] + [
        (op.capitalize(), apply_operation(m, op, size=size, shape=shape))
        for op in OPERATIONS
    ]
    fig, axes = plt.subplots(1, len(panels), figsize=(3.2 * len(panels), 3.4),
                             squeeze=False)
    for ax, (name, img) in zip(axes[0], panels):
        ax.imshow(img, cmap="gray", vmin=0, vmax=1)
        title = name if gt is None else f"{name}\nIoU = {calculate_iou(gt, img):.4f}"
        ax.set_title(title, fontsize=9)
        ax.axis("off")
    fig.suptitle(f"Structuring element: {shape} {size}x{size}", fontsize=10)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    return fig


# --------------------------------------------------------------------------
# Self-test:  python morphology.py
# --------------------------------------------------------------------------
def _demo_mask():
    """Synthetic crack-like mask with a gap, specks, a ring and a filled blob."""
    m = np.zeros((128, 128), np.uint8)
    pts = np.array([[5, 10], [40, 40], [64, 70], [120, 110]], np.int32)
    cv2.polylines(m, [pts], False, 1, thickness=3)
    m[38:46, 36:46] = 0                                  # break in the crack
    m[100, 20] = m[20, 100] = m[60, 110] = 1             # isolated 1-pixel specks
    m[90:93, 30:33] = 1                                  # 3x3 speck (9 px)
    cv2.circle(m, (90, 30), 12, 1, 2)                    # ring: encloses a big hole
    m[80:84, 80:84] = 1
    m[81, 81] = 0                                        # blob with a 1-pixel hole
    return m


def _self_test():
    m = _demo_mask()

    # 1. Operations match plain OpenCV and have the expected set relations
    for shape in SHAPES:
        for size in (3, 5, 7):
            k = cv2.getStructuringElement(_SHAPE_CODES[shape], (size, size))
            assert np.array_equal(erosion(m, size, shape), cv2.erode(m, k))
            assert np.array_equal(dilation(m, size, shape), cv2.dilate(m, k))
            assert np.array_equal(opening(m, size, shape),
                                  cv2.morphologyEx(m, cv2.MORPH_OPEN, k))
            assert np.array_equal(closing(m, size, shape),
                                  cv2.morphologyEx(m, cv2.MORPH_CLOSE, k))
            assert erosion(m, size, shape).sum() <= m.sum() <= dilation(m, size, shape).sum()
            assert (opening(m, size, shape) <= m).all()
            assert (closing(m, size, shape) >= m).all()

    # 2. Input formats and output format; the input is never modified
    original = m.copy()
    for variant in (m, m * 255, m.astype(bool), m.astype(np.float32)):
        out = closing(variant, 3, "rect")
        assert out.dtype == np.uint8 and set(np.unique(out)) <= {0, 1}
        assert np.array_equal(out, closing(m, 3, "rect"))
    assert np.array_equal(m, original)

    # 3. Closing bridges a small straight gap in a thin line (2-px gap, 3-px line)
    gapped = np.zeros((20, 40), np.uint8)
    gapped[8:11, 2:18] = 1
    gapped[8:11, 20:38] = 1
    assert count_objects(gapped) == 2
    assert count_objects(closing(gapped, 5, "rect")) == 1
    assert count_objects(opening(gapped, 5, "rect")) == 0     # 3-px line < 5x5 element

    # 4. Hole filling: same result as scipy (when installed) on random masks
    assert m[30, 90] == 0 and fill_holes(m)[30, 90] == 1   # ring interior filled
    assert m[81, 81] == 0 and fill_holes(m)[81, 81] == 1   # 1-pixel hole filled
    ring_only = np.zeros((64, 64), np.uint8)
    cv2.circle(ring_only, (32, 32), 15, 1, 2)
    assert fill_holes(ring_only)[32, 32] == 1
    assert fill_holes(ring_only, max_hole_area=10)[32, 32] == 0   # big hole kept
    assert fill_holes(ring_only, max_hole_area=10_000)[32, 32] == 1
    try:
        from scipy import ndimage as ndi
        rng = np.random.default_rng(0)
        for _ in range(30):
            r = (rng.random((40, 40)) < rng.uniform(0.3, 0.7)).astype(np.uint8)
            assert np.array_equal(fill_holes(r),
                                  ndi.binary_fill_holes(r).astype(np.uint8))
    except ImportError:
        pass
    border_touch = np.zeros((10, 10), np.uint8)
    border_touch[0, :] = 1                               # foreground in the corner
    border_touch[:, 0] = 1
    assert np.array_equal(fill_holes(border_touch), border_touch)

    # 5. Small-object removal equals the original notebook loop
    def notebook_version(mask, min_area):
        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
        out = np.zeros_like(mask, dtype=np.uint8)
        for i in range(1, n):
            if stats[i, cv2.CC_STAT_AREA] >= min_area:
                out[labels == i] = 1
        return out
    for a in (1, 2, 8, 10, 50):
        assert np.array_equal(remove_small_objects(m, a), notebook_version(m, a))
    assert remove_small_components is remove_small_objects
    assert remove_small_objects(m, 8)[100, 20] == 0       # 1-pixel speck removed
    assert remove_small_objects(m, 8)[91, 31] == 1        # 9-pixel speck kept

    # 6. refine_mask on a predicted mask
    refined = refine_mask(m, close_size=3, min_area=10)
    assert refined[100, 20] == 0 and refined[91, 31] == 0   # specks gone
    assert refined[81, 81] == 1                              # tiny hole filled
    assert refined.dtype == np.uint8
    assert np.array_equal(refine_mask(m, close_size=None, fill=False, min_area=0),
                          to_binary_mask(m))

    # 7. Comparison table: >= 3 sizes and >= 2 shapes, with and without GT
    gt = refine_mask(m, close_size=5, min_area=10)
    rows = compare_structuring_elements(m, gt)
    assert len({r["size"] for r in rows if r["size"]}) >= 3
    assert len({r["shape"] for r in rows if r["shape"]}) >= 2
    assert len(rows) == 1 + 4 * 3 * 3
    assert rows[0]["operation"] == "none" and rows[0]["IoU"] == calculate_iou(gt, m)
    assert all(0.0 <= r["IoU"] <= 1.0 for r in rows)
    assert compare_structuring_elements(m)[0]["IoU"] is None
    avg = compare_structuring_elements_dataset([m, m], [gt, gt])
    assert abs(avg[1]["IoU"] - rows[1]["IoU"]) < 1e-12 and avg[1]["N"] == 2

    # 8. Empty mask and error handling
    empty = np.zeros((16, 16), np.uint8)
    for op in OPERATIONS:
        assert apply_operation(empty, op, 5, "ellipse").sum() == 0
    assert refine_mask(empty).sum() == 0 and fill_holes(empty).sum() == 0
    for bad in (lambda: get_structuring_element("square-ish", 3),
                lambda: get_structuring_element("rect", 4),
                lambda: get_structuring_element("rect", 0),
                lambda: apply_operation(m, "blur"),
                lambda: erosion(np.zeros((4, 4, 3)))):
        try:
            bad()
        except ValueError:
            pass
        else:
            raise AssertionError("expected a ValueError")
    print("morphology.py: all self-tests passed.")


if __name__ == "__main__":
    _self_test()
