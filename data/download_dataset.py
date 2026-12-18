from pathlib import Path
from urllib.request import urlretrieve
from zipfile import ZipFile
import shutil

DATA_DIR = Path(__file__).resolve().parent
ZIP_PATH = DATA_DIR / "Concrete400.zip"
TARGET_DIR = DATA_DIR / "dataset"

ZENODO_URL = (
    "https://zenodo.org/records/21193945/files/Concrete400.zip"
    "?download=1"
)

EXPECTED_COUNT = 379
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png")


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


def segmentation_members(names, folder):
    """Archive members inside a Segmentation/<folder> directory.

    The published archive nests the segmentation part under a top-level
    folder (``Concrete400/Segmentation/Image/...``), while other builds store
    it directly (``Segmentation/Image/...``). Both are accepted, the folder
    name is matched case-insensitively, and the returned list is sorted so the
    image and mask lists can be compared position by position.
    """
    wanted = folder.lower()
    selected = []
    for name in names:
        parts = name.replace("\\", "/").split("/")
        for index, part in enumerate(parts[:-1]):
            if part.lower() == "segmentation" and parts[index + 1].lower() == wanted:
                if name.lower().endswith(IMAGE_SUFFIXES):
                    selected.append(name)
                break
    return sorted(selected)


def extract_members(archive, members, destination):
    destination.mkdir(parents=True, exist_ok=True)
    for member in members:
        target = destination / Path(member).name
        with archive.open(member) as source, target.open("wb") as output:
            shutil.copyfileobj(source, output)


def download_dataset():
    if dataset_is_ready():
        print("Dataset already exists and is complete.")
        print(f"Images: {EXPECTED_COUNT} | Masks: {EXPECTED_COUNT}")
        return

    if TARGET_DIR.exists():
        raise FileExistsError(
            "Dataset folder exists but is incomplete. "
            "Please check it before downloading."
        )

    downloaded_here = not ZIP_PATH.exists()
    try:
        if downloaded_here:
            print("Downloading Concrete400...")
            urlretrieve(ZENODO_URL, ZIP_PATH)
            print(f"Downloaded archive: {ZIP_PATH} "
                  f"({ZIP_PATH.stat().st_size} bytes)")
        else:
            print(f"Using existing archive: {ZIP_PATH}")

        with ZipFile(ZIP_PATH, "r") as archive:
            names = archive.namelist()

            image_files = segmentation_members(names, "Image")
            mask_files = segmentation_members(names, "Masks")

            print(f"Segmentation images in archive: {len(image_files)}")
            print(f"Segmentation masks in archive: {len(mask_files)}")

            if (
                len(image_files) != EXPECTED_COUNT
                or len(mask_files) != EXPECTED_COUNT
            ):
                raise ValueError(
                    "Unexpected dataset file count: "
                    f"{len(image_files)} images and {len(mask_files)} masks, "
                    f"expected {EXPECTED_COUNT} of each."
                )

            if (
                {Path(n).name for n in image_files}
                != {Path(n).name for n in mask_files}
            ):
                raise ValueError("Image and mask filenames do not match.")

            TARGET_DIR.mkdir(parents=True)
            extract_members(archive, image_files, TARGET_DIR / "images")
            extract_members(archive, mask_files, TARGET_DIR / "masks")

        print("Dataset downloaded successfully!")
        print(f"Images: {EXPECTED_COUNT} | Masks: {EXPECTED_COUNT}")
        print(f"Saved under: {TARGET_DIR}")
    finally:
        if downloaded_here and ZIP_PATH.exists():
            ZIP_PATH.unlink()


if __name__ == "__main__":
    download_dataset()
