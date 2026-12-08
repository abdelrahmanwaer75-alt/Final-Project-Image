"""
Evaluation helpers for binary concrete-crack segmentation masks.
Ground truth and predictions must have the same image dimensions.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from .morphology import to_binary_u8, measure_mask, structuring_element_study


def _check_pair(ground_truth, prediction):
    gt = to_binary_u8(ground_truth)
    pred = to_binary_u8(prediction)
    if gt.shape != pred.shape:
        raise ValueError(f"Mask dimensions differ: GT {gt.shape}, prediction {pred.shape}")
    return gt > 0, pred > 0


def calculate_iou(ground_truth, prediction) -> float:
    gt, pred = _check_pair(ground_truth, prediction)
    union = np.logical_or(gt, pred).sum()
    if union == 0:
        return 1.0
    intersection = np.logical_and(gt, pred).sum()
    return float(intersection / union)


def calculate_dice(ground_truth, prediction) -> float:
    gt, pred = _check_pair(ground_truth, prediction)
    denominator = int(gt.sum() + pred.sum())
    if denominator == 0:
        return 1.0
    return float(2 * np.logical_and(gt, pred).sum() / denominator)


def calculate_precision_recall(ground_truth, prediction) -> tuple[float, float]:
    gt, pred = _check_pair(ground_truth, prediction)
    tp = int(np.logical_and(gt, pred).sum())
    fp = int(np.logical_and(~gt, pred).sum())
    fn = int(np.logical_and(gt, ~pred).sum())
    precision = tp / (tp + fp) if tp + fp else 1.0
    recall = tp / (tp + fn) if tp + fn else 1.0
    return float(precision), float(recall)


def evaluate_mask(ground_truth, prediction, image_name: str | None = None) -> dict:
    """Return per-image segmentation metrics and predicted-mask measurements."""
    precision, recall = calculate_precision_recall(ground_truth, prediction)
    measurements = measure_mask(prediction)
    result = {
        "image": image_name,
        "IoU": calculate_iou(ground_truth, prediction),
        "Dice": calculate_dice(ground_truth, prediction),
        "Precision": precision,
        "Recall": recall,
        "predicted_crack_pixels": measurements["foreground_pixels"],
        "predicted_crack_fraction": measurements["foreground_fraction"],
        "predicted_object_count": measurements["object_count"],
    }
    return result


def evaluate_dataset(ground_truth_masks, predicted_masks, image_names=None) -> pd.DataFrame:
    """
    Evaluate a collection of masks.
    Inputs may be sequences or dictionaries keyed by image name.
    """
    if isinstance(ground_truth_masks, dict) and isinstance(predicted_masks, dict):
        names = sorted(set(ground_truth_masks) & set(predicted_masks))
        rows = [
            evaluate_mask(ground_truth_masks[name], predicted_masks[name], str(name))
            for name in names
        ]
    else:
        if len(ground_truth_masks) != len(predicted_masks):
            raise ValueError("Ground-truth and prediction collections must have equal length")
        names = image_names if image_names is not None else [None] * len(ground_truth_masks)
        if len(names) != len(ground_truth_masks):
            raise ValueError("image_names length must match the mask collections")
        rows = [
            evaluate_mask(gt, pred, name)
            for gt, pred, name in zip(ground_truth_masks, predicted_masks, names)
        ]
    return pd.DataFrame(rows)


def summarize_evaluation(per_image: pd.DataFrame, metric: str = "IoU") -> dict:
    """Compute mean, standard deviation, best and worst image for a metric."""
    if per_image.empty or metric not in per_image:
        raise ValueError(f"No values available for metric '{metric}'")
    values = pd.to_numeric(per_image[metric], errors="coerce").dropna()
    if values.empty:
        raise ValueError(f"No valid values available for metric '{metric}'")
    best_idx = values.idxmax()
    worst_idx = values.idxmin()
    name_col = per_image["image"] if "image" in per_image else None
    return {
        "metric": metric,
        "mean": float(values.mean()),
        "std": float(values.std(ddof=0)),
        "best_value": float(values.loc[best_idx]),
        "best_image": name_col.loc[best_idx] if name_col is not None else best_idx,
        "worst_value": float(values.loc[worst_idx]),
        "worst_image": name_col.loc[worst_idx] if name_col is not None else worst_idx,
        "count": int(values.size),
    }


def compare_structuring_elements(
    ground_truth,
    predicted_mask,
    sizes=(3, 5, 7),
    shapes=("rect", "ellipse"),
    operation="closing",
) -> pd.DataFrame:
    """
    Compare SE configurations against GT.
    Crucially, morphology is applied to predicted_mask, never to GT.
    """
    rows = []
    for item in structuring_element_study(
        predicted_mask, sizes=sizes, shapes=shapes, operation=operation
    ):
        row = {
            "operation": item["operation"],
            "size": item["size"],
            "shape": item["shape"],
            "IoU": calculate_iou(ground_truth, item["mask"]),
            "Dice": calculate_dice(ground_truth, item["mask"]),
        }
        row.update({
            f"predicted_{key}": value
            for key, value in item["measurements"].items()
            if key != "objects"
        })
        rows.append(row)
    return pd.DataFrame(rows)


def save_evaluation(per_image: pd.DataFrame, csv_path: str) -> None:
    """Save per-image evaluation results as CSV."""
    per_image.to_csv(csv_path, index=False)
