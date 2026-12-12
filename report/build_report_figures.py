"""Create source-linked report figures from committed experiment artifacts."""

from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "report" / "figures"
FAILURES = ROOT / "experiments" / "failures"
DEST.mkdir(parents=True, exist_ok=True)

FONT = ImageFont.load_default()
INK = (21, 45, 37)
GREEN = (23, 107, 75)
PALE = (242, 247, 242)


def load_rgb(path: Path) -> Image.Image:
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise FileNotFoundError(path)
    if image.max(initial=0) <= 1:
        image = image * 255
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    elif image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2RGB)
    else:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return Image.fromarray(image)


def contain(image: Image.Image, size: tuple[int, int]) -> Image.Image:
    image = image.copy()
    image.thumbnail(size, Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", size, (232, 238, 233))
    canvas.paste(image, ((size[0] - image.width) // 2,
                         (size[1] - image.height) // 2))
    return canvas


def make_spectrum_figure() -> None:
    path = ROOT / "data" / "dataset" / "images" / "image_001.jpg"
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(path)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    values = gray.astype(np.float32)
    spectrum = np.fft.fftshift(np.fft.fft2(values))
    rows, cols = gray.shape
    u = np.arange(rows) - rows // 2
    v = np.arange(cols) - cols // 2
    vv, uu = np.meshgrid(v, u)
    d0 = 30.0
    transfer = np.exp(-((uu ** 2 + vv ** 2) / (2 * d0 ** 2)))
    filtered_spectrum = spectrum * transfer
    filtered = np.real(np.fft.ifft2(np.fft.ifftshift(filtered_spectrum)))
    filtered = np.clip(filtered, 0, 255).astype(np.uint8)

    def spectrum_image(value: np.ndarray) -> Image.Image:
        magnitude = np.log1p(np.abs(value))
        low, high = magnitude.min(), magnitude.max()
        scaled = ((magnitude - low) * 255 / max(float(high - low), 1e-8))
        return Image.fromarray(np.clip(scaled, 0, 255).astype(np.uint8)).convert("RGB")

    panels = [
        ("Input grayscale", Image.fromarray(gray).convert("RGB")),
        ("Centered log spectrum (before)", spectrum_image(spectrum)),
        ("Gaussian low-pass, D0=30", Image.fromarray(filtered).convert("RGB")),
        ("Centered log spectrum (after)", spectrum_image(filtered_spectrum)),
    ]
    cell_w, cell_h, label_h = 380, 310, 34
    sheet = Image.new("RGB", (cell_w * 2, (cell_h + label_h) * 2), "white")
    draw = ImageDraw.Draw(sheet)
    for index, (label, image) in enumerate(panels):
        x = (index % 2) * cell_w
        y = (index // 2) * (cell_h + label_h)
        draw.text((x + 12, y + 8), label, font=FONT, fill=INK)
        sheet.paste(contain(image, (cell_w - 24, cell_h - 24)), (x + 12, y + label_h))
        draw.rectangle((x + 5, y + 3, x + cell_w - 5, y + cell_h + label_h - 3),
                       outline=(210, 223, 214), width=1)
    sheet.save(DEST / "spectrum_before_after.png")


def make_failure_figure() -> None:
    examples = ["image_117", "image_002"]
    labels = ["Original", "Ground truth", "Prediction", "Grayscale stage", "Threshold stage"]
    cell, label_h = 225, 27
    margin = 10
    sheet = Image.new("RGB", (margin + 5 * (cell + margin),
                              margin + 2 * (cell + label_h + margin)), "white")
    draw = ImageDraw.Draw(sheet)
    for row, name in enumerate(examples):
        folder = FAILURES / name
        files = ["original.png", "ground_truth.png", "prediction.png",
                 "stage_00.png", "stage_01.png"]
        y0 = margin + row * (cell + label_h + margin)
        for col, filename in enumerate(files):
            x0 = margin + col * (cell + margin)
            image = contain(load_rgb(folder / filename), (cell, cell))
            sheet.paste(image, (x0, y0 + label_h))
            draw.text((x0 + 2, y0 + 7), labels[col], font=FONT, fill=INK)
            draw.rectangle((x0, y0 + label_h, x0 + cell, y0 + label_h + cell),
                           outline=(205, 218, 209), width=1)
        draw.text((margin, y0 + label_h + cell - 15), name, font=FONT, fill=GREEN)
    sheet.save(DEST / "failure_examples.png")


if __name__ == "__main__":
    make_spectrum_figure()
    make_failure_figure()
    print(f"Report figures saved under {DEST}")
