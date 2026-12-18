"""Evaluate the primary-data-selected pipeline on CrackForest without tuning."""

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
import numpy as np
import pandas as pd

from python.src.data import load_image_and_mask
from python.src.evaluate import calculate_iou
from python.src.segmentation import (
    baseline_1,
    baseline_2,
    pipeline_a,
    pipeline_b,
    pipeline_c,
)

ROOT = Path(__file__).resolve().parents[2]
DATASET = ROOT / "data" / "generalization" / "cfd"
OUTPUT = ROOT / "experiments" / "results" / "generalization"
LOG = ROOT / "experiments" / "results" / "metadata" / "experiment_log.csv"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--author", default="CSE281 team")
    args = parser.parse_args()
    image_dir, mask_dir = DATASET / "images", DATASET / "masks"
    if not image_dir.is_dir() or not mask_dir.is_dir():
        raise FileNotFoundError(
            "Run python data/download_generalization_dataset.py first."
        )
    OUTPUT.mkdir(parents=True, exist_ok=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    config_path = ROOT / "configs" / "final.json"
    if not config_path.is_file():
        raise FileNotFoundError(
            "Run python -m experiments.scripts.run_required_experiments before generalization."
        )
    config = json.loads(config_path.read_text(encoding="utf-8"))
    selected = config["selected_method"]
    methods = {
        "Baseline 1": baseline_1,
        "Baseline 2": baseline_2,
        "Pipeline A": pipeline_a,
        "Pipeline B (C=33)": lambda image: pipeline_b(image, c_value=33),
        "Pipeline C": pipeline_c,
    }
    if selected not in methods:
        raise ValueError(f"Unsupported selected method in {config_path}: {selected}")

    rows = []
    for image_path in sorted(image_dir.glob("*.jpg")):
        mask_path = mask_dir / f"{image_path.stem}.png"
        _, gray, gt = load_image_and_mask(
            image_path.name,
            image_dir,
            mask_dir,
            mask_filename=mask_path.name,
        )
        start = time.perf_counter()
        prediction = (np.asarray(methods[selected](gray)) > 0).astype(np.uint8)
        elapsed = (time.perf_counter() - start) * 1000
        rows.append({
            "image": image_path.name,
            "method_selected_on_concrete400_development": selected,
            "IoU": calculate_iou(gt, prediction),
            "prediction_pixels": int(prediction.sum()),
            "crack_area_fraction": float(prediction.mean()),
            "processing_time_ms": elapsed,
        })
    if len(rows) != 118:
        raise ValueError(f"Expected 118 images, found {len(rows)}")
    frame = pd.DataFrame(rows)
    frame.to_csv(OUTPUT / "cfd_generalization_per_image.csv", index=False)
    metadata = {
        "dataset": "CrackForest Dataset (CFD)",
        "test_images": len(frame),
        "pipeline_selected_using": "Concrete400 Development only",
        "selected_method": selected,
        "mean_iou": float(frame["IoU"].mean()),
        "std_iou": float(frame["IoU"].std(ddof=0)),
        "best_iou": float(frame["IoU"].max()),
        "best_image": str(frame.loc[frame["IoU"].idxmax(), "image"]),
        "worst_iou": float(frame["IoU"].min()),
        "worst_image": str(frame.loc[frame["IoU"].idxmin(), "image"]),
        "mean_processing_time_ms": float(frame["processing_time_ms"].mean()),
        "author": args.author,
        "date_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "opencv": cv2.__version__,
    }
    (OUTPUT / "cfd_generalization_summary.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    log_path = LOG
    fields = (
        "run_id", "date_utc", "author", "split", "pipeline", "stage", "method",
        "parameters", "random_seed", "processing_time_ms", "metric_name",
        "metric_value",
    )
    with log_path.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        for row in rows:
            writer.writerow({
                "run_id": uuid.uuid4().hex[:12],
                "date_utc": metadata["date_utc"],
                "author": args.author,
                "split": "external_test",
                "pipeline": selected,
                "stage": "generalization",
                "method": selected,
                "parameters": json.dumps({"dataset": "CrackForest", "seed": None}),
                "random_seed": "",
                "processing_time_ms": f"{row['processing_time_ms']:.6f}",
                "metric_name": "IoU",
                "metric_value": f"{row['IoU']:.8f}",
            })
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
