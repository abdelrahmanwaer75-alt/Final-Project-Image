"""Command-line interface for concrete-crack segmentation."""

from __future__ import annotations

import argparse
from pathlib import Path

from .pipeline import AVAILABLE_METHODS, process_file, save_result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Detect concrete cracks in an input image."
    )
    parser.add_argument("image", help="Path to an input image")
    parser.add_argument(
        "--method",
        choices=AVAILABLE_METHODS,
        default="Baseline 1",
        help="Segmentation method (default: Baseline 1)",
    )
    parser.add_argument(
        "--output",
        default="python/app/outputs",
        help="Directory for generated mask and overlay",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    result = process_file(args.image, args.method)

    image_stem = Path(args.image).stem
    mask_path, overlay_path = save_result(
        result,
        args.output,
        image_stem=image_stem,
    )

    measurements = result["measurements"]
    print(f"Method: {result['method']}")
    print(
        "Image size: "
        f"{measurements['image_width']} x {measurements['image_height']}"
    )
    print(f"Predicted crack pixels: {measurements['crack_pixel_count']}")
    print(
        "Predicted crack area: "
        f"{measurements['crack_area_fraction'] * 100:.2f}%"
    )
    print(f"Connected regions: {measurements['object_count']}")
    print("Largest predicted component boxes (x, y, width, height, area):")
    components = sorted(
        measurements['objects'], key=lambda item: item['area'], reverse=True
    )[:10]
    for item in components:
        print(
            f"  ({item['x']}, {item['y']}, {item['width']}, "
            f"{item['height']}, {item['area']})"
        )
    print(f"Mask saved to: {mask_path}")
    print(f"Overlay saved to: {overlay_path}")


if __name__ == "__main__":
    main()
