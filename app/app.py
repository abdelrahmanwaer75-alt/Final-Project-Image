"""Small desktop demo for the Concrete Crack Detection project."""

from __future__ import annotations

import json
import os
import sys
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.pipeline import AVAILABLE_METHODS, process_file, save_result


CONFIG_PATH = PROJECT_ROOT / "configs" / "default.json"
OUTPUT_DIR = PROJECT_ROOT / "app" / "outputs"


def load_config() -> dict:
    with CONFIG_PATH.open("r", encoding="utf-8") as config_file:
        return json.load(config_file)


class CrackDetectionApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.config = load_config()
        self.image_path: Path | None = None

        root.title(self.config.get("window_title", "Concrete Crack Detection"))
        root.geometry("650x390")
        root.minsize(560, 340)

        container = ttk.Frame(root, padding=24)
        container.pack(fill="both", expand=True)

        ttk.Label(
            container,
            text="Concrete Crack Detection",
            font=("Segoe UI", 19, "bold"),
        ).pack(anchor="w")

        ttk.Label(
            container,
            text="Choose a concrete image and run one of the project's "
                 "classical segmentation methods.",
            wraplength=590,
        ).pack(anchor="w", pady=(8, 22))

        self.file_label = ttk.Label(
            container,
            text="No image selected",
            wraplength=590,
        )
        self.file_label.pack(anchor="w", pady=(0, 12))

        ttk.Button(
            container,
            text="Choose Image",
            command=self.choose_image,
        ).pack(anchor="w")

        ttk.Label(container, text="Segmentation method").pack(
            anchor="w", pady=(22, 6)
        )

        self.method_var = tk.StringVar(
            value=self.config.get("default_method", "Baseline 1")
        )
        self.method_box = ttk.Combobox(
            container,
            textvariable=self.method_var,
            values=list(AVAILABLE_METHODS),
            state="readonly",
            width=32,
        )
        self.method_box.pack(anchor="w")

        ttk.Button(
            container,
            text="Run Crack Detection",
            command=self.run_detection,
        ).pack(anchor="w", pady=(22, 14))

        self.status_label = ttk.Label(
            container,
            text="Ready",
            wraplength=590,
        )
        self.status_label.pack(anchor="w")

        ttk.Label(
            container,
            text="Note: the highlighted regions are algorithm predictions, "
                 "not a professional structural safety assessment.",
            wraplength=590,
        ).pack(anchor="w", side="bottom", pady=(24, 0))

    def choose_image(self) -> None:
        selected = filedialog.askopenfilename(
            title="Select a concrete image",
            filetypes=[
                ("Image files", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff"),
                ("All files", "*.*"),
            ],
        )
        if selected:
            self.image_path = Path(selected)
            self.file_label.config(text=str(self.image_path))
            self.status_label.config(text="Image selected. Ready to process.")

    def run_detection(self) -> None:
        if self.image_path is None:
            messagebox.showwarning("No image", "Please choose an image first.")
            return

        method = self.method_var.get()
        try:
            result = process_file(self.image_path, method)
            mask_path, overlay_path = save_result(
                result,
                OUTPUT_DIR,
                image_stem=self.image_path.stem,
            )
            metrics = result["measurements"]
            self.status_label.config(
                text=(
                    f"Finished with {method}. "
                    f"Predicted crack area: "
                    f"{metrics['crack_area_fraction'] * 100:.2f}%. "
                    f"Results saved in: {OUTPUT_DIR}"
                )
            )
            messagebox.showinfo(
                "Detection complete",
                "Processing finished.\n\n"
                f"Predicted crack pixels: {metrics['crack_pixel_count']}\n"
                f"Predicted crack area: "
                f"{metrics['crack_area_fraction'] * 100:.2f}%\n\n"
                f"Mask: {mask_path}\n"
                f"Overlay: {overlay_path}",
            )
            if os.name == "nt":
                os.startfile(str(overlay_path))
                os.startfile(str(mask_path))
        except Exception as error:
            messagebox.showerror("Processing error", str(error))


def main() -> None:
    root = tk.Tk()
    CrackDetectionApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
