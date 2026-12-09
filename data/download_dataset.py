
from pathlib import Path
from urllib.request import urlretrieve
from zipfile import ZipFile
import shutil

DATA_DIR = Path(__file__).resolve().parent
ZIP_PATH = DATA_DIR / "Concrete400.zip"
TEMP_DIR = DATA_DIR / "_download_temp"
TARGET_DIR = DATA_DIR / "dataset"

ZENODO_URL = (
    "https://zenodo.org/records/21193945/files/Concrete400.zip"
    "?download=1"
)

EXPECTED_COUNT = 379


def dataset_is_ready():
    images_dir = TARGET_DIR / "images"
    masks_dir = TARGET_DIR / "masks"

    if not images_dir.is_dir() or not masks_dir.is_dir():
        return False

    images = {p.name for p in images_dir.glob("*.jpg")}
    masks = {p.name for p in masks_dir.glob("*.jpg")}

    return (
        len(images) == EXPECTED_COUNT
        and len(masks) == EXPECTED_COUNT
        and images == masks
    )


def download_dataset():
    if dataset_is_ready():
        print("Dataset already exists and is complete.")
        print("Images: 379 | Masks: 379")
        return

    if TARGET_DIR.exists():
        raise FileExistsError(
            "Dataset folder exists but is incomplete. "
            "Please check it before downloading."
        )

    try:
        print("Downloading Concrete400...")
        urlretrieve(ZENODO_URL, ZIP_PATH)

        TEMP_DIR.mkdir(parents=True, exist_ok=True)

        with ZipFile(ZIP_PATH, "r") as archive:
            names = archive.namelist()

            image_files = [
                n for n in names
                if n.startswith("Segmentation/Image/")
                and n.lower().endswith(".jpg")
            ]
            mask_files = [
                n for n in names
                if n.startswith("Segmentation/Masks/")
                and n.lower().endswith(".jpg")
            ]

            if (
                len(image_files) != EXPECTED_COUNT
                or len(mask_files) != EXPECTED_COUNT
            ):
                raise ValueError("Unexpected dataset file count.")

            if {
                Path(n).name for n in image_files
            } != {
                Path(n).name for n in mask_files
            }:
                raise ValueError("Image and mask filenames do not match.")

            for name in image_files + mask_files:
                archive.extract(name, TEMP_DIR)

        source = TEMP_DIR / "Segmentation"

        TARGET_DIR.mkdir(parents=True)

        shutil.copytree(
            source / "Image",
            TARGET_DIR / "images"
        )
        shutil.copytree(
            source / "Masks",
            TARGET_DIR / "masks"
        )

        print("Dataset downloaded successfully!")
        print("Images: 379 | Masks: 379")

    finally:
        if TEMP_DIR.exists():
            shutil.rmtree(TEMP_DIR)

        if ZIP_PATH.exists():
            ZIP_PATH.unlink()


if __name__ == "__main__":
    download_dataset()
