"""Time the frozen final method over the full held-out set on Colab CPU."""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from python.src.data import create_dataset_split, load_image_and_mask  # noqa: E402
from python.src.metrics import calculate_iou  # noqa: E402
from python.src.pipeline import process_image  # noqa: E402

DATA_IMAGES = ROOT / "data" / "dataset" / "images"
DATA_MASKS = ROOT / "data" / "dataset" / "masks"
CONFIG_PATH = ROOT / "configs" / "final.json"
EXPECTED_TEST_IMAGES = 114
TIME_LIMIT_SECONDS = 10 * 60


def is_google_colab() -> bool:
    """Return whether the current Python runtime is hosted by Google Colab."""
    try:
        import google.colab  # noqa: F401
    except ImportError:
        return False
    return True


def run_benchmark(allow_local: bool = False) -> dict:
    """Measure load, inference, and metric time without tuning any parameters."""
    colab = is_google_colab()
    if not colab and not allow_local:
        raise RuntimeError(
            "Run this command in Google Colab, or pass --allow-local for a "
            "local timing that is not Colab evidence."
        )
    if not DATA_IMAGES.is_dir() or not DATA_MASKS.is_dir():
        raise FileNotFoundError(
            "Concrete400 is missing. Run `python data/download_dataset.py` first."
        )

    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    method = config["selected_method"]
    seed = int(config["seed"])
    names, _, test_names = create_dataset_split(DATA_IMAGES, seed=seed)
    if len(test_names) != EXPECTED_TEST_IMAGES:
        raise ValueError(
            f"Expected {EXPECTED_TEST_IMAGES} held-out images; found "
            f"{len(test_names)}. Confirm the dataset and split before timing."
        )

    rows = []
    scores = []
    wall_start = time.perf_counter()
    started_utc = datetime.now(timezone.utc).isoformat(timespec="seconds")
    for index, filename in enumerate(test_names, start=1):
        image_start = time.perf_counter()
        image_rgb, _, ground_truth = load_image_and_mask(
            filename, DATA_IMAGES, DATA_MASKS
        )
        result = process_image(image_rgb, method)
        score = calculate_iou(result["mask"] > 0, ground_truth > 0)
        wall_ms = (time.perf_counter() - image_start) * 1000
        rows.append(
            {
                "image": filename,
                "method": method,
                "iou": f"{score:.8f}",
                "wall_time_ms": f"{wall_ms:.4f}",
                "pipeline_time_ms": f"{result['processing_time_ms']:.4f}",
            }
        )
        scores.append(score)
        print(f"[{index}/{len(test_names)}] {filename}: {wall_ms:.2f} ms")

    total_seconds = time.perf_counter() - wall_start
    output_dir = ROOT / "experiments" / "results" / "colab"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_csv = output_dir / "colab_feasibility_per_image.csv"
    with output_csv.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "execution_environment": "Google Colab CPU" if colab else "local (not Colab)",
        "colab_requirement_validated": colab,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "opencv": cv2.__version__,
        "dataset": "Concrete400",
        "images": len(names),
        "development_images": len(names) - len(test_names),
        "test_images": len(test_names),
        "split_seed": seed,
        "selected_method": method,
        "selection_source": "configs/final.json; frozen before this benchmark",
        "started_utc": started_utc,
        "total_wall_time_seconds": round(total_seconds, 4),
        "mean_wall_time_ms_per_image": round(
            1000 * total_seconds / len(test_names), 4
        ),
        "mean_iou": float(np.mean(scores)),
        "within_10_minute_target": total_seconds < TIME_LIMIT_SECONDS,
        "timing_includes": "image/mask loading, frozen inference, and IoU calculation",
        "timing_excludes": "package installation and dataset download",
        "per_image_csv": "experiments/results/colab/colab_feasibility_per_image.csv",
    }
    output_json = output_dir / "colab_feasibility_benchmark.json"
    output_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--allow-local",
        action="store_true",
        help="Allow a local timing run, clearly marked as non-Colab evidence.",
    )
    args = parser.parse_args()
    run_benchmark(allow_local=args.allow_local)


if __name__ == "__main__":
    main()
