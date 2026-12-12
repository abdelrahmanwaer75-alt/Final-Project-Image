"""Reproduce development tuning, robustness, restoration, and test evaluation."""

from __future__ import annotations

import argparse
import csv
import json
import platform
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from python.src.data import create_dataset_split, load_image_and_mask
from .hand_worked_examples import run as run_hand_worked_examples
from python.src.enhancement import (
    clahe_equalization,
    contrast_stretch,
    gamma_transform,
    gaussian_smoothing,
    gradient_sharpening,
    histogram_equalization,
    laplacian_sharpening,
    log_transform,
    mean_smoothing,
    median_smoothing,
    negative_transform,
)
from python.src.compression import benchmark_rle, rle_decode, rle_encode
from python.src.frequency import frequency_filter
from python.src.metrics import calculate_iou, calculate_mse, calculate_psnr
from python.src.morphology import (
    closing,
    dilation,
    erosion,
    fill_binary_holes,
    make_structuring_element,
    measure_mask,
    opening,
    remove_small_components,
)
from python.src.restoration import (
    DEFAULT_SEEDS,
    NOISE_LEVELS,
    RESTORATION_METHODS,
    add_noise_u8,
    restore_image,
)
from python.src.segmentation import (
    baseline_1,
    baseline_2,
    compare_numpy_segmentation,
    edge_responses,
    edge_linking,
    hough_lines,
    line_detection,
    pipeline_a,
    pipeline_b,
    pipeline_b_ablation,
    pipeline_c,
    point_detection,
    run_pipeline_details,
    threshold_variants,
)


ROOT = Path(__file__).resolve().parents[2]
DATA_IMAGES = ROOT / "data" / "dataset" / "images"
DATA_MASKS = ROOT / "data" / "dataset" / "masks"
EXPERIMENTS_DIR = ROOT / "experiments"
RESULTS = EXPERIMENTS_DIR / "results"
ANALYSIS = RESULTS / "analysis"
EVALUATION = RESULTS / "evaluation"
ROBUSTNESS = RESULTS / "robustness"
COMPRESSION = RESULTS / "compression"
METADATA = RESULTS / "metadata"
LOG_FIELDS = (
    "run_id", "date_utc", "author", "split", "pipeline", "stage", "method",
    "parameters", "random_seed", "processing_time_ms", "metric_name",
    "metric_value",
)
ENHANCEMENTS = {
    "Negative": (negative_transform, "Reverses intensity polarity."),
    "Log": (log_transform, "Expands darker gray levels."),
    "Gamma 0.5": (lambda image: gamma_transform(image, 0.5),
                  "Brightens dark detail."),
    "Contrast stretch": (contrast_stretch, "Expands the central intensity range."),
    "Histogram equalization": (histogram_equalization,
                                "Redistributes global histogram intensities."),
    "CLAHE": (clahe_equalization, "Raises local contrast with clip limiting."),
    "Mean 3x3": (mean_smoothing, "Reduces high-frequency variation."),
    "Gaussian 3x3": (gaussian_smoothing, "Smooths fine texture."),
    "Median 3x3": (median_smoothing, "Suppresses impulse-like outliers."),
    "Laplacian sharpening": (laplacian_sharpening, "Emphasizes intensity transitions."),
    "Gradient sharpening": (gradient_sharpening, "Raises local edge contrast."),
}


def make_logger(author):
    """Return a CSV logger which assigns every image/run a unique ID."""
    path = METADATA / "experiment_log.csv"
    stream = path.open("w", newline="", encoding="utf-8")
    writer = csv.DictWriter(stream, fieldnames=LOG_FIELDS)
    writer.writeheader()

    def record(split, pipeline, stage, method, parameters, seed, elapsed, metric, value):
        writer.writerow({
            "run_id": uuid.uuid4().hex[:12],
            "date_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "author": author,
            "split": split,
            "pipeline": pipeline,
            "stage": stage,
            "method": method,
            "parameters": json.dumps(parameters, sort_keys=True),
            "random_seed": "" if seed is None else int(seed),
            "processing_time_ms": f"{elapsed:.6f}",
            "metric_name": metric,
            "metric_value": f"{value:.8f}",
        })
    return stream, record


def load_pair(filename):
    return load_image_and_mask(filename, DATA_IMAGES, DATA_MASKS)


def timed_iou(gray, ground_truth, function):
    start = time.perf_counter()
    prediction = (np.asarray(function(gray)) > 0).astype(np.uint8)
    elapsed = (time.perf_counter() - start) * 1000
    return calculate_iou(ground_truth, prediction), prediction, elapsed


def hough_line_mask(gray):
    """Rasterize probabilistic Hough segments as a binary mask."""
    _, lines = hough_lines(gray)
    mask = np.zeros(np.asarray(gray).shape, dtype=np.uint8)
    if lines is not None:
        for x1, y1, x2, y2 in lines.reshape(-1, 4):
            cv2.line(mask, (int(x1), int(y1)), (int(x2), int(y2)), 1, 1)
    return mask


def failure_notes(precision, recall):
    """Assign an interpretable error group and a concrete development-only fix."""
    if recall < 0.2:
        return (
            "missed_low_contrast_cracks",
            "Thin or pale cracks stay above the fixed threshold of 127.",
            "Compare local adaptive thresholds and contrast correction on Development.",
        )
    if precision < 0.1:
        return (
            "false_positives_from_texture_or_shadow",
            "Dark aggregate, stains, or shadows cross the global threshold.",
            "Compare local background correction and small-component removal on Development.",
        )
    return (
        "mixed_error_under_uneven_illumination",
        "One global threshold misses some crack segments and includes dark background.",
        "Compare adaptive thresholding after illumination correction on Development.",
    )


def run_enhancement_study(dev_files, record):
    """Compare enhancement operators with a common Otsu segmentation stage."""
    scores = {name: [] for name in ENHANCEMENTS}
    sample_outputs = {}
    sample_name = dev_files[0]
    for filename in dev_files:
        _, gray, gt = load_pair(filename)
        for name, (function, _) in ENHANCEMENTS.items():
            start = time.perf_counter()
            enhanced = function(gray)
            polarity = cv2.THRESH_BINARY if name == "Negative" else cv2.THRESH_BINARY_INV
            prediction = cv2.threshold(
                enhanced, 0, 1, polarity | cv2.THRESH_OTSU
            )[1]
            elapsed = (time.perf_counter() - start) * 1000
            score = calculate_iou(gt, prediction)
            scores[name].append(score)
            record("development", "enhancement + Otsu", "enhancement", name,
                   {"follow_up_threshold": "Otsu", "kernel": 3}, None,
                   elapsed, "IoU", score)
            if filename == sample_name:
                sample_outputs[name] = enhanced

    summary = []
    for name, values in scores.items():
        summary.append({
            "method": name,
            "mean_iou_after_otsu": float(np.mean(values)),
            "std_iou_after_otsu": float(np.std(values)),
            "qualitative_effect": ENHANCEMENTS[name][1],
        })
    pd.DataFrame(summary).to_csv(
        ANALYSIS / "image_enhancement" / "enhancement_comparison.csv",
        index=False,
    )

    _, original, _ = load_pair(sample_name)
    histogram_rows = []
    named_images = {"Original": original, **sample_outputs}
    figure_images, image_axes = plt.subplots(3, 4, figsize=(14, 10))
    figure_hists, hist_axes = plt.subplots(3, 4, figsize=(14, 10))
    for axis, hist_axis, (name, image) in zip(
        image_axes.ravel(), hist_axes.ravel(), named_images.items()
    ):
        axis.imshow(image, cmap="gray", vmin=0, vmax=255)
        axis.set_title(name)
        axis.axis("off")
        counts = np.bincount(np.asarray(image, dtype=np.uint8).ravel(), minlength=256)
        hist_axis.plot(np.arange(256), counts, linewidth=1)
        hist_axis.set_title(name)
        hist_axis.set_xlim(0, 255)
        hist_axis.set_xlabel("Intensity")
        hist_axis.set_ylabel("Pixels")
        histogram_rows.extend(
            {"image": sample_name, "method": name, "intensity": level,
             "pixel_count": int(count)}
            for level, count in enumerate(counts)
        )
    for axis in image_axes.ravel()[len(named_images):]:
        axis.axis("off")
    for axis in hist_axes.ravel()[len(named_images):]:
        axis.axis("off")
    figure_images.tight_layout()
    figure_hists.tight_layout()
    figure_images.savefig(ANALYSIS / "image_enhancement" / "enhancement_examples.png", dpi=150)
    figure_hists.savefig(
        ANALYSIS / "image_enhancement" / "enhancement_histograms.png",
        dpi=150,
    )
    plt.close(figure_images)
    plt.close(figure_hists)
    pd.DataFrame(histogram_rows).to_csv(
        ANALYSIS / "image_enhancement" / "enhancement_histograms.csv", index=False
    )


def run(author, robustness_images=20, restoration_images=10):
    if not DATA_IMAGES.is_dir() or not DATA_MASKS.is_dir():
        raise FileNotFoundError(
            "Concrete400 is not extracted. Run python data/download_dataset.py first."
        )
    for output_dir in (
        ANALYSIS / "image_enhancement",
        ANALYSIS / "edge_methods",
        ANALYSIS / "image_characteristics",
        ANALYSIS / "hand_worked_examples",
        EVALUATION / "failures",
        ROBUSTNESS,
        COMPRESSION,
        METADATA,
    ):
        output_dir.mkdir(parents=True, exist_ok=True)
    run_hand_worked_examples(ANALYSIS / "hand_worked_examples")
    log_stream, record = make_logger(author)
    image_names, dev_files, test_files = create_dataset_split(DATA_IMAGES, seed=42)
    rng_seeds = DEFAULT_SEEDS
    dev_summary = []
    test_rows = []
    stage_rows = []
    failure_rows = []
    compression_rows = []
    restoration_rows = []
    robustness_rows = []
    edge_scores = {name: [] for name in (
        "Roberts", "Prewitt", "Sobel", "Laplacian", "LoG"
    )}
    detector_scores = {}
    try:
        print("Starting development-only selection and tuning...", flush=True)
        methods = {
            "Baseline 1": lambda gray: baseline_1(gray),
            "Baseline 2": lambda gray: baseline_2(gray),
            "Pipeline A": lambda gray: pipeline_a(gray),
            "Pipeline B (C=33)": lambda gray: pipeline_b(gray, c_value=33),
            "Pipeline C": lambda gray: pipeline_c(gray),
        }

        # Initial development comparison and one-factor-at-a-time tuning.
        dev_scores = {name: [] for name in methods}
        for filename in dev_files:
            _, gray, gt = load_pair(filename)
            for name, function in methods.items():
                score, _, elapsed = timed_iou(gray, gt, function)
                dev_scores[name].append(score)
                record("development", name, "complete pipeline", name, {}, 42,
                       elapsed, "IoU", score)
        best_method = max(dev_scores, key=lambda name: np.mean(dev_scores[name]))
        for name, values in dev_scores.items():
            dev_summary.append({
                "method": name,
                "mean_iou": float(np.mean(values)),
                "std_iou": float(np.std(values)),
                "selected": name == best_method,
            })

        run_enhancement_study(dev_files, record)

        for filename in dev_files:
            _, gray, gt = load_pair(filename)
            for kernel_size in (3, 5, 7):
                function = lambda image, k=kernel_size: pipeline_b(
                    image, c_value=33, median_size=k
                )
                score, _, elapsed = timed_iou(gray, gt, function)
                record("development", "Pipeline B", "smoothing", "median",
                       {"kernel_size": kernel_size}, None, elapsed, "IoU", score)

            for cutoff in (15, 30, 45):
                start = time.perf_counter()
                filtered, _, _ = frequency_filter(
                    gray, kind="gaussian", mode="low", d0=cutoff
                )
                prediction = threshold_variants(filtered)["Otsu"]
                elapsed = (time.perf_counter() - start) * 1000
                score = calculate_iou(gt, prediction)
                record("development", "frequency + Otsu", "frequency", "Gaussian low-pass",
                       {"d0": cutoff, "order": 2}, None, elapsed, "IoU", score)

            enhanced = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(
                cv2.medianBlur(gray, 5)
            )
            threshold_methods = {
                "Global 127": lambda x: cv2.threshold(
                    x, 127, 1, cv2.THRESH_BINARY_INV
                )[1],
                "Otsu": lambda x: cv2.threshold(
                    x, 0, 1, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU
                )[1],
                "Adaptive": lambda x: cv2.adaptiveThreshold(
                    x, 1, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                    cv2.THRESH_BINARY_INV, 31, 33
                ),
            }
            for name, function in threshold_methods.items():
                start = time.perf_counter()
                prediction = function(enhanced)
                elapsed = (time.perf_counter() - start) * 1000
                score = calculate_iou(gt, prediction)
                record("development", "Pipeline B", "threshold", name,
                       {"input": "median + CLAHE"}, None, elapsed, "IoU", score)

            base_mask = baseline_1(gray)
            morphology_methods = {
                "erosion": erosion,
                "dilation": dilation,
                "opening": opening,
                "closing": closing,
            }
            for operation_name, operation in morphology_methods.items():
                for shape in ("rect", "ellipse"):
                    for size in (3, 5, 7):
                        start = time.perf_counter()
                        prediction = operation(base_mask, size=size, shape=shape)
                        elapsed = (time.perf_counter() - start) * 1000
                        score = calculate_iou(gt, prediction)
                        record("development", "Baseline 1", "morphology",
                               operation_name, {"size": size, "shape": shape},
                               None, elapsed, "IoU", score)

            for min_area in (0, 10, 20, 50):
                start = time.perf_counter()
                prediction = pipeline_c(gray, min_area=min_area, fill_holes=True)
                elapsed = (time.perf_counter() - start) * 1000
                score = calculate_iou(gt, prediction)
                record("development", "Pipeline C", "morphology_refinement",
                       "remove_small_components",
                       {"minimum_area": min_area, "fill_holes": True},
                       None, elapsed, "IoU", score)

            edge_outputs = edge_responses(gray)
            for edge_name, response in edge_outputs.items():
                start = time.perf_counter()
                response_u8 = cv2.normalize(
                    response.astype(np.float32), None, 0, 255, cv2.NORM_MINMAX
                ).astype(np.uint8)
                prediction = cv2.threshold(
                    response_u8, 0, 1, cv2.THRESH_BINARY | cv2.THRESH_OTSU
                )[1]
                score = calculate_iou(gt, prediction)
                edge_scores[edge_name].append(score)
                record("development", "edge response + Otsu", "segmentation",
                       edge_name, {"threshold": "Otsu", "normalization": "min-max"},
                       None, (time.perf_counter() - start) * 1000,
                       "IoU", score)

            detector_outputs = []
            start = time.perf_counter()
            _, point_mask = point_detection(gray, threshold=30)
            detector_outputs.append(("Point mask", point_mask, {
                "response_threshold": 30,
            }, (time.perf_counter() - start) * 1000))

            start = time.perf_counter()
            _, directional_masks = line_detection(gray, threshold=30)
            line_elapsed = (time.perf_counter() - start) * 1000
            for direction, direction_mask in directional_masks.items():
                detector_outputs.append((
                    f"Line {direction}", direction_mask,
                    {"response_threshold": 30, "direction": direction}, line_elapsed,
                ))
            start = time.perf_counter()
            line_union = np.maximum.reduce(list(directional_masks.values()))
            detector_outputs.append(("Line union", line_union, {
                "response_threshold": 30, "directions": "all four",
            }, (time.perf_counter() - start) * 1000))

            start = time.perf_counter()
            canny_edges, linked_edges = edge_linking(gray)
            linking_elapsed = (time.perf_counter() - start) * 1000
            detector_outputs.extend((
                ("Canny edges", canny_edges, {
                    "low_threshold": 50, "high_threshold": 150,
                }, linking_elapsed),
                ("Canny + closing", linked_edges, {
                    "low_threshold": 50, "high_threshold": 150,
                    "closing_kernel": 3,
                }, linking_elapsed),
            ))

            start = time.perf_counter()
            hough_mask = hough_line_mask(gray)
            detector_outputs.append(("Hough line mask", hough_mask, {
                "threshold": 30, "minimum_length": 20, "maximum_gap": 5,
            }, (time.perf_counter() - start) * 1000))

            for detector_name, prediction, parameters, elapsed in detector_outputs:
                score = calculate_iou(gt, prediction)
                detector_scores.setdefault(detector_name, []).append(score)
                record(
                    "development", "classical detector comparison", "segmentation",
                    detector_name, parameters, None, elapsed, "IoU", score,
                )

            full_score, _, full_elapsed = timed_iou(
                gray, gt, lambda image: pipeline_b(image, c_value=33)
            )
            record("development", "Pipeline B", "ablation", "full_pipeline_b",
                   {"reference": "C=33, median 5, CLAHE 3, closing 3"},
                   None, full_elapsed, "IoU", full_score)
            for variant in ("no_median", "no_clahe", "no_closing",
                            "otsu_instead_adaptive"):
                start = time.perf_counter()
                prediction = pipeline_b_ablation(gray, variant)
                elapsed = (time.perf_counter() - start) * 1000
                score = calculate_iou(gt, prediction)
                record("development", "Pipeline B", "ablation", variant,
                       {"reference": "C=33, median 5, CLAHE 3, closing 3"},
                       None, elapsed, "IoU", score)

            for variant in ("no_hole_filling", "no_small_component_removal"):
                start = time.perf_counter()
                if variant == "no_hole_filling":
                    prediction = pipeline_c(gray, min_area=20, fill_holes=False)
                else:
                    prediction = pipeline_c(gray, min_area=0, fill_holes=True)
                elapsed = (time.perf_counter() - start) * 1000
                score = calculate_iou(gt, prediction)
                record("development", "Pipeline C", "ablation", variant,
                       {"reference": "black-hat + Otsu + closing + hole fill + area 20"},
                       None, elapsed, "IoU", score)

            comparison = compare_numpy_segmentation(gray)
            record("development", "NumPy validation", "segmentation", "Otsu",
                   comparison, None, 0.0, "threshold_equal",
                   float(comparison["otsu_equal"]))

        pd.DataFrame(dev_summary).to_csv(
            EVALUATION / "development_method_summary.csv", index=False
        )
        pd.DataFrame([
            {"method": name, "mean_iou": float(np.mean(values)),
             "std_iou": float(np.std(values)), "images": len(values)}
            for name, values in edge_scores.items()
        ]).to_csv(ANALYSIS / "edge_methods" / "edge_detection_comparison.csv", index=False)
        pd.DataFrame([
            {"method": name, "mean_iou": float(np.mean(values)),
             "std_iou": float(np.std(values)), "images": len(values)}
            for name, values in detector_scores.items()
        ]).to_csv(ANALYSIS / "edge_methods" / "point_line_edge_comparison.csv", index=False)
        _, edge_sample, _ = load_pair(dev_files[0])
        edge_sample_outputs = edge_responses(edge_sample)
        edge_figure, edge_axes = plt.subplots(2, 3, figsize=(12, 7))
        edge_axes[0, 0].imshow(edge_sample, cmap="gray")
        edge_axes[0, 0].set_title("Original grayscale")
        edge_axes[0, 0].axis("off")
        for axis, (name, response) in zip(
            edge_axes.ravel()[1:], edge_sample_outputs.items()
        ):
            axis.imshow(response, cmap="gray")
            axis.set_title(name)
            axis.axis("off")
        edge_figure.tight_layout()
        edge_figure.savefig(ANALYSIS / "edge_methods" / "edge_detection_examples.png", dpi=150)
        plt.close(edge_figure)

        _, detector_sample, detector_gt = load_pair(dev_files[0])
        _, point_sample = point_detection(detector_sample, threshold=30)
        _, line_sample = line_detection(detector_sample, threshold=30)
        sample_canny, sample_linked = edge_linking(detector_sample)
        detector_examples = [
            ("Original", detector_sample), ("Ground truth", detector_gt),
            ("Point mask", point_sample),
            *[(f"Line {name}", mask) for name, mask in line_sample.items()],
            ("Canny edges", sample_canny), ("Canny + closing", sample_linked),
            ("Hough lines", hough_line_mask(detector_sample)),
        ]
        detector_figure, detector_axes = plt.subplots(3, 4, figsize=(14, 10))
        for axis, (name, image) in zip(detector_axes.ravel(), detector_examples):
            axis.imshow(image, cmap="gray")
            axis.set_title(name)
            axis.axis("off")
        for axis in detector_axes.ravel()[len(detector_examples):]:
            axis.axis("off")
        detector_figure.tight_layout()
        detector_figure.savefig(
            ANALYSIS / "edge_methods" / "point_line_edge_examples.png",
            dpi=150,
        )
        plt.close(detector_figure)
        log_stream.flush()
        print(f"Development selected: {best_method}", flush=True)

        # Restoration quality: all required noise models, levels, seeds and filters.
        for filename in dev_files[:restoration_images]:
            _, clean, _ = load_pair(filename)
            for noise_name, levels in NOISE_LEVELS.items():
                for level in levels:
                    for seed in rng_seeds:
                        noisy = add_noise_u8(clean, noise_name, level, seed)
                        for method in RESTORATION_METHODS:
                            start = time.perf_counter()
                            restored = restore_image(noisy, method)
                            elapsed = (time.perf_counter() - start) * 1000
                            mse = calculate_mse(clean, restored)
                            psnr = calculate_psnr(clean, restored)
                            parameters = {"noise": noise_name, "level": level,
                                          "filter": method, "image": filename}
                            record("development", "restoration", "filter", method,
                                   parameters, seed, elapsed, "MSE", mse)
                            record("development", "restoration", "filter", method,
                                   parameters, seed, elapsed, "PSNR", psnr)
                            restoration_rows.append({
                                "image": filename, "noise": noise_name,
                                "level": level, "seed": seed, "filter": method,
                                "MSE": mse, "PSNR": psnr,
                                "processing_time_ms": elapsed,
                            })

        print("Restoration comparisons complete.", flush=True)

        # Robustness on a deterministic development subset; test remains untouched.
        for filename in dev_files[:robustness_images]:
            _, clean, gt = load_pair(filename)
            method = methods[best_method]
            for noise_name, levels in NOISE_LEVELS.items():
                for level in levels:
                    for seed in rng_seeds:
                        noisy = add_noise_u8(clean, noise_name, level, seed)
                        start = time.perf_counter()
                        prediction = (np.asarray(method(noisy)) > 0).astype(np.uint8)
                        elapsed = (time.perf_counter() - start) * 1000
                        score = calculate_iou(gt, prediction)
                        record("development", best_method, "noise robustness",
                               noise_name, {"level": level, "image": filename},
                               seed, elapsed, "IoU", score)
                        robustness_rows.append({
                            "image": filename, "pipeline": best_method,
                            "noise": noise_name, "level": level, "seed": seed,
                            "IoU": score, "processing_time_ms": elapsed,
                        })

        print("Noise robustness comparisons complete.", flush=True)

        # Final held-out test pass: per-image rows, summary statistics and stage times.
        for filename in test_files:
            rgb, gray, gt = load_pair(filename)
            for name, function in methods.items():
                score, prediction, elapsed = timed_iou(gray, gt, function)
                measurements = measure_mask(prediction)
                tp = int(np.logical_and(prediction > 0, gt > 0).sum())
                fp = int(np.logical_and(prediction > 0, gt == 0).sum())
                fn = int(np.logical_and(prediction == 0, gt > 0).sum())
                precision = tp / (tp + fp) if tp + fp else 0.0
                recall = tp / (tp + fn) if tp + fn else 0.0
                test_rows.append({
                    "image": filename, "method": name, "IoU": score,
                    "Precision": precision, "Recall": recall,
                    "F1": 2 * precision * recall / (precision + recall)
                    if precision + recall else 0.0,
                    "predicted_pixels": int(prediction.sum()),
                    "predicted_area_fraction": float(prediction.mean()),
                    "predicted_component_count": measurements["object_count"],
                    "predicted_component_boxes_top20": json.dumps(
                        [
                            {key: item[key] for key in (
                                "x", "y", "width", "height", "area"
                            )}
                            for item in sorted(
                                measurements["objects"],
                                key=lambda value: value["area"], reverse=True,
                            )[:20]
                        ], separators=(",", ":"),
                    ),
                    "processing_time_ms": elapsed,
                })
                record("test", name, "complete pipeline", name, {}, 42,
                       elapsed, "IoU", score)
                if name == best_method:
                    encoded = rle_encode(prediction)
                    reconstructed = rle_decode(encoded)
                    if not np.array_equal(prediction, reconstructed):
                        raise AssertionError(f"RLE mismatch for {filename}")
                    if len(compression_rows) < 10:
                        bonus = benchmark_rle(prediction, trials=3)
                    else:
                        bonus = {
                            "height": int(prediction.shape[0]),
                            "width": int(prediction.shape[1]),
                            "raw_bytes": int(prediction.size),
                            "compressed_bytes": len(encoded),
                            "compression_ratio": float(prediction.size / len(encoded)),
                            "space_saving_fraction": float(1 - len(encoded) / prediction.size),
                            "lossless": True,
                            "reference_encode_ms": "",
                            "vectorized_encode_ms": "",
                            "speedup": "",
                        }
                    compression_rows.append({"image": filename, **bonus})
            _, _, stages = run_pipeline_details(rgb, best_method)
            for stage in stages:
                stage_rows.append({"image": filename, "method": best_method,
                                   "stage": stage["name"],
                                   "processing_time_ms": stage["time_ms"]})
            selected_rows = [row for row in test_rows
                             if row["image"] == filename and row["method"] == best_method]
            selected = selected_rows[0]
            (selected["error_pattern"], selected["likely_cause"],
             selected["proposed_fix"]) = failure_notes(
                selected["Precision"], selected["Recall"]
            )
            failure_rows.append(selected.copy())

        test_frame = pd.DataFrame(test_rows)
        test_frame.to_csv(EVALUATION / "test_per_image_metrics.csv", index=False)
        summary_rows = []
        for method_name, group in test_frame.groupby("method"):
            ordered = group.sort_values("IoU")
            summary_rows.append({
                "method": method_name,
                "mean_iou": float(group["IoU"].mean()),
                "std_iou": float(group["IoU"].std(ddof=0)),
                "best_iou": float(group["IoU"].max()),
                "best_image": str(group.loc[group["IoU"].idxmax(), "image"]),
                "worst_iou": float(group["IoU"].min()),
                "worst_image": str(group.loc[group["IoU"].idxmin(), "image"]),
                "mean_precision": float(group["Precision"].mean()),
                "mean_recall": float(group["Recall"].mean()),
                "mean_f1": float(group["F1"].mean()),
            })
            if method_name == best_method:
                selected_failure = ordered.head(20)
                failure_rows = []
                for row in selected_failure.to_dict("records"):
                    (row["error_pattern"], row["likely_cause"],
                     row["proposed_fix"]) = failure_notes(
                        row["Precision"], row["Recall"]
                    )
                    failure_rows.append(row)
                    rgb, gray, _ = load_pair(row["image"])
                    _, _, stages = run_pipeline_details(rgb, best_method)
                    image_folder = EVALUATION / "failures" / Path(row["image"]).stem
                    image_folder.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(image_folder / "original.png"),
                                cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
                    cv2.imwrite(str(image_folder / "ground_truth.png"),
                                load_pair(row["image"])[2] * 255)
                    pred = (np.asarray(methods[best_method](gray)) > 0).astype(np.uint8)
                    cv2.imwrite(str(image_folder / "prediction.png"), pred * 255)
                    for index, stage in enumerate(stages):
                        image = np.asarray(stage["image"])
                        if image.dtype != np.uint8:
                            image = cv2.normalize(image, None, 0, 255,
                                                  cv2.NORM_MINMAX).astype(np.uint8)
                        cv2.imwrite(str(image_folder / f"stage_{index:02d}.png"), image)
        summary_frame = pd.DataFrame(summary_rows)
        summary_frame.to_csv(EVALUATION / "test_summary.csv", index=False)
        summary_frame.rename(columns={
            "method": "Method",
            "mean_iou": "Mean IoU",
            "mean_precision": "Precision",
            "mean_recall": "Recall",
            "mean_f1": "F1-score",
        })[["Method", "Mean IoU", "Precision", "Recall", "F1-score"]].to_csv(
            EVALUATION / "test_method_summary.csv", index=False
        )
        pd.DataFrame(failure_rows).to_csv(
            EVALUATION / "test_failure_analysis_worst20.csv", index=False
        )
        pd.DataFrame(failure_rows).groupby("error_pattern")["IoU"].agg(
            ["count", "mean"]
        ).reset_index().to_csv(EVALUATION / "failure_category_summary.csv", index=False)
        pd.DataFrame(stage_rows).to_csv(EVALUATION / "test_stage_times.csv", index=False)
        stage_frame = pd.DataFrame(stage_rows)
        stage_frame.groupby(["method", "stage"])["processing_time_ms"].agg(
            ["mean", "std", "count"]
        ).reset_index().to_csv(EVALUATION / "test_stage_time_summary.csv", index=False)
        pd.DataFrame(compression_rows).to_csv(COMPRESSION / "rle_compression.csv", index=False)
        pd.DataFrame(restoration_rows).to_csv(
            ROBUSTNESS / "restoration_per_run.csv", index=False
        )
        restoration_frame = pd.DataFrame(restoration_rows)
        restoration_frame.groupby(["noise", "level", "filter"])[["MSE", "PSNR"]].agg(
            ["mean", "std"]
        ).reset_index().to_csv(ROBUSTNESS / "restoration_summary.csv", index=False)
        pd.DataFrame(robustness_rows).to_csv(
            ROBUSTNESS / "noise_robustness_per_run.csv", index=False
        )
        robustness_frame = pd.DataFrame(robustness_rows)
        robustness_frame.groupby(["pipeline", "noise", "level"])["IoU"].agg(
            ["mean", "std", "count"]
        ).reset_index().to_csv(ROBUSTNESS / "noise_robustness_summary.csv", index=False)
        log_stream.flush()
        log_frame = pd.read_csv(METADATA / "experiment_log.csv")
        tuning_frame = log_frame[
            (log_frame["split"] == "development")
            & log_frame["stage"].isin(
                ["enhancement", "smoothing", "frequency", "threshold",
                 "morphology", "morphology_refinement", "segmentation"]
            )
        ]
        tuning_frame.groupby(["stage", "method", "parameters"])[
            "metric_value"
        ].agg(["mean", "std", "count"]).reset_index().to_csv(
            EVALUATION / "tuning_parameter_sweeps.csv", index=False
        )
        ablation_frame = log_frame[
            (log_frame["split"] == "development")
            & (log_frame["stage"] == "ablation")
        ]
        ablation_frame.groupby(["method", "parameters"])["metric_value"].agg(
            ["mean", "std", "count"]
        ).reset_index().to_csv(EVALUATION / "ablation_study_results.csv", index=False)
        (METADATA / "run_metadata.json").write_text(json.dumps({
            "dataset": "Concrete400",
            "total_images": len(image_names),
            "development_images": len(dev_files),
            "test_images": len(test_files),
            "split_seed": 42,
            "selected_by_development": best_method,
            "numpy": np.__version__,
            "opencv": cv2.__version__,
            "python": platform.python_version(),
            "author": author,
            "restoration_sample_images": min(restoration_images, len(dev_files)),
            "robustness_sample_images": min(robustness_images, len(dev_files)),
            "experiment_log": str(
                (METADATA / "experiment_log.csv").relative_to(ROOT)
            ),
        }, indent=2), encoding="utf-8")
        (ROOT / "configs" / "final.json").write_text(json.dumps({
            "dataset": "Concrete400",
            "selection_split": "Development",
            "selection_metric": "mean IoU",
            "selected_method": best_method,
            "method_parameters": {
                "Baseline 1": {"threshold": 127, "polarity": "dark cracks"},
                "Baseline 2": {"threshold": "Otsu", "opening_kernel": [3, 3]},
                "Pipeline A": {"clahe_clip": 2.0, "blur_kernel": 5,
                               "threshold": "Otsu"},
                "Pipeline B (C=33)": {"median_kernel": 5, "clahe_clip": 3.0,
                                       "adaptive_block": 31, "adaptive_c": 33,
                                       "closing_kernel": [3, 3]},
                "Pipeline C": {"blackhat_kernel": 9, "threshold": "Otsu",
                               "closing_kernel": [3, 3], "shape": "ellipse",
                               "fill_holes": True, "minimum_component_area": 20},
            }[best_method],
            "development_mean_iou": float(np.mean(dev_scores[best_method])),
            "seed": 42,
            "mask_threshold": 127,
        }, indent=2), encoding="utf-8")
        print("Held-out test evaluation and compression checks complete.", flush=True)
        print(f"Dataset: {len(image_names)} images ({len(dev_files)} development, "
              f"{len(test_files)} held-out test)")
        print(f"Selected on development: {best_method}")
        print(f"Saved experiment log and evaluation outputs under {RESULTS}")
    finally:
        log_stream.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--author", default="CSE281 team",
                        help="Name to record in the run log")
    parser.add_argument("--robustness-images", type=int, default=20)
    parser.add_argument("--restoration-images", type=int, default=10)
    args = parser.parse_args()
    if args.robustness_images < 1 or args.restoration_images < 1:
        parser.error("sample image counts must be positive")
    run(args.author, args.robustness_images, args.restoration_images)


if __name__ == "__main__":
    main()
