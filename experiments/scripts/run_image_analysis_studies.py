"""Measure resolution and gray-level reduction on a representative dev image."""

from __future__ import annotations

import csv
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

from python.src.data import create_dataset_split, load_image_and_mask
from python.src.metrics import calculate_iou
from python.src.segmentation import baseline_1


ROOT = Path(__file__).resolve().parents[2]
IMAGE_DIR = ROOT / "data" / "dataset" / "images"
MASK_DIR = ROOT / "data" / "dataset" / "masks"
OUTPUT_DIR = ROOT / "experiments" / "results" / "analysis" / "image_characteristics"
IOU_RETENTION = 0.90


def run() -> dict:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    _, development_files, _ = create_dataset_split(IMAGE_DIR, seed=42)
    # Choose a typical development image without inspecting the held-out set.
    baseline_scores = []
    for filename in development_files:
        _, gray, ground_truth = load_image_and_mask(filename, IMAGE_DIR, MASK_DIR)
        baseline_scores.append((filename, calculate_iou(ground_truth, baseline_1(gray))))
    median_score = float(np.median([score for _, score in baseline_scores]))
    sample_name = min(baseline_scores, key=lambda item: abs(item[1] - median_score))[0]
    _, sample, ground_truth = load_image_and_mask(sample_name, IMAGE_DIR, MASK_DIR)
    full_iou = calculate_iou(ground_truth, baseline_1(sample))
    cutoff = IOU_RETENTION * full_iou

    rows = []
    resolution_predictions = [(512, sample.copy())]
    for size in (256, 128, 64, 32):
        reduced = cv2.resize(sample, (size, size), interpolation=cv2.INTER_AREA)
        upsampled = cv2.resize(
            reduced, (sample.shape[1], sample.shape[0]),
            interpolation=cv2.INTER_NEAREST,
        )
        prediction = baseline_1(upsampled)
        score = calculate_iou(ground_truth, prediction)
        rows.append({
            "study": "spatial_resolution", "image": sample_name,
            "setting": f"{size}x{size}", "levels": "",
            "iou": score, "full_resolution_iou": full_iou,
            "retention_cutoff_iou": cutoff, "meets_90_percent_retention": score >= cutoff,
        })
        resolution_predictions.append((size, upsampled))

    graylevel_predictions = [(256, sample.copy())]
    for levels in (128, 64, 32, 16, 8, 4, 2):
        quantized = np.rint(sample.astype(np.float32) * (levels - 1) / 255.0)
        quantized = np.rint(quantized * 255.0 / (levels - 1)).astype(np.uint8)
        score = calculate_iou(ground_truth, baseline_1(quantized))
        rows.append({
            "study": "gray_levels", "image": sample_name,
            "setting": f"{levels}_levels", "levels": levels,
            "iou": score, "full_resolution_iou": full_iou,
            "retention_cutoff_iou": cutoff, "meets_90_percent_retention": score >= cutoff,
        })
        graylevel_predictions.append((levels, quantized))

    with (OUTPUT_DIR / "resolution_graylevel_study.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    _save_grid(
        [(f"Ground truth", ground_truth * 255)]
        + [
            (f"{size} × {size}; IoU "
             f"{calculate_iou(ground_truth, baseline_1(image)):.3f}", image)
            for size, image in resolution_predictions
        ],
        OUTPUT_DIR / "resolution_study.png",
    )
    _save_grid(
        [("Ground truth", ground_truth * 255)]
        + [
            (f"{levels} gray levels; IoU "
             f"{calculate_iou(ground_truth, baseline_1(image)):.3f}", image)
            for levels, image in graylevel_predictions
        ],
        OUTPUT_DIR / "graylevel_study.png",
    )

    passing_resolutions = [
        int(row["setting"].split("x")[0]) for row in rows
        if row["study"] == "spatial_resolution" and row["meets_90_percent_retention"]
    ]
    passing_levels = [
        int(row["levels"]) for row in rows
        if row["study"] == "gray_levels" and row["meets_90_percent_retention"]
    ]
    result = {
        "image": sample_name,
        "selected_from": "Concrete400 Development only",
        "method": "Baseline 1",
        "full_resolution_iou": full_iou,
        "decision_rule": f"at least {IOU_RETENTION:.0%} of full-resolution IoU",
        "retention_cutoff_iou": cutoff,
        "lowest_resolution_meeting_rule": (
            f"{min(passing_resolutions)}x{min(passing_resolutions)}"
            if passing_resolutions else None
        ),
        "lowest_gray_levels_meeting_rule": min(passing_levels) if passing_levels else None,
    }
    print(result)
    return result


def _save_grid(items, destination: Path) -> None:
    columns = 3
    rows = int(np.ceil(len(items) / columns))
    figure, axes = plt.subplots(rows, columns, figsize=(12, rows * 3.3))
    for axis, (title, image) in zip(np.asarray(axes).ravel(), items):
        axis.imshow(image, cmap="gray", vmin=0, vmax=255)
        axis.set_title(title)
        axis.axis("off")
    for axis in np.asarray(axes).ravel()[len(items):]:
        axis.axis("off")
    figure.tight_layout()
    figure.savefig(destination, dpi=160, bbox_inches="tight")
    plt.close(figure)


if __name__ == "__main__":
    run()
