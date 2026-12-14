"""
Evaluation metrics for the CSE281 Concrete Crack Detection project.

Metric definitions follow the project notebook:
- MSE and PSNR compare grayscale images/restoration outputs.
- IoU, Precision, Recall, and F1 compare binary segmentation masks.
"""

from __future__ import annotations

from typing import Callable, Dict, Iterable, Tuple

import numpy as np


def calculate_mse(original: np.ndarray, processed: np.ndarray) -> float:
    """Calculate Mean Squared Error between two same-shaped arrays."""
    original = np.asarray(original, dtype=np.float64)
    processed = np.asarray(processed, dtype=np.float64)
    if original.shape != processed.shape:
        raise ValueError(
            f"Input shapes must match: {original.shape} != {processed.shape}"
        )
    return float(np.mean((original - processed) ** 2))


def calculate_psnr(original: np.ndarray, processed: np.ndarray,
                   max_pixel: float = 255.0) -> float:
    """Calculate PSNR in dB; return infinity for identical inputs."""
    if max_pixel <= 0:
        raise ValueError("max_pixel must be positive")
    mse = calculate_mse(original, processed)
    if mse == 0:
        return float("inf")
    return float(10.0 * np.log10((max_pixel ** 2) / mse))


def calculate_iou(predicted_mask: np.ndarray,
                  ground_truth_mask: np.ndarray) -> float:
    """Calculate Intersection over Union for two binary masks."""
    predicted = np.asarray(predicted_mask).astype(bool)
    ground_truth = np.asarray(ground_truth_mask).astype(bool)
    if predicted.shape != ground_truth.shape:
        raise ValueError(
            f"Mask shapes must match: {predicted.shape} != {ground_truth.shape}"
        )

    intersection = np.logical_and(predicted, ground_truth).sum()
    union = np.logical_or(predicted, ground_truth).sum()
    return float(intersection / union) if union else 1.0


def calculate_metrics(ground_truth: np.ndarray,
                      prediction: np.ndarray) -> Tuple[float, float, float]:
    """Return pixel-level (precision, recall, F1-score)."""
    gt = np.asarray(ground_truth).astype(bool)
    pred = np.asarray(prediction).astype(bool)
    if gt.shape != pred.shape:
        raise ValueError(f"Mask shapes must match: {gt.shape} != {pred.shape}")

    tp = np.logical_and(gt, pred).sum()
    fp = np.logical_and(~gt, pred).sum()
    fn = np.logical_and(gt, ~pred).sum()

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (
        2.0 * precision * recall / (precision + recall)
        if (precision + recall) else 0.0
    )
    return float(precision), float(recall), float(f1)


def evaluate_methods(
    file_list: Iterable[str],
    methods: Dict[str, Callable[[np.ndarray], np.ndarray]],
    load_pair: Callable[[str], Tuple[np.ndarray, np.ndarray, np.ndarray]],
) -> Tuple[pd.DataFrame, Dict[str, list]]:
    """
    Evaluate segmentation methods over a filename list.

    load_pair(filename) must return (RGB image, grayscale image, binary GT mask).
    Returns a summary DataFrame and per-image metric records, matching the notebook.
    """
    import pandas as pd

    per_image = {name: [] for name in methods}

    for filename in file_list:
        _, gray, ground_truth = load_pair(filename)
        for name, method in methods.items():
            prediction = np.asarray(method(gray))
            iou = calculate_iou(prediction, ground_truth)
            precision, recall, f1 = calculate_metrics(ground_truth, prediction)
            per_image[name].append({
                "filename": filename,
                "IoU": iou,
                "Precision": precision,
                "Recall": recall,
                "F1": f1,
            })

    rows = []
    for name, records in per_image.items():
        frame = pd.DataFrame(records)
        rows.append({
            "Method": name,
            "Mean IoU": float(frame["IoU"].mean()) if not frame.empty else float("nan"),
            "Precision": float(frame["Precision"].mean()) if not frame.empty else float("nan"),
            "Recall": float(frame["Recall"].mean()) if not frame.empty else float("nan"),
            "F1-score": float(frame["F1"].mean()) if not frame.empty else float("nan"),
        })

    return pd.DataFrame(rows), per_image
