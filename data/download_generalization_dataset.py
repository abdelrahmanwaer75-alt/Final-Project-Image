"""Download and prepare the public CrackForest (CFD) generalization dataset."""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path, PurePosixPath
from urllib.request import Request, urlopen
from zipfile import ZipFile

import cv2
import numpy as np
from scipy.io import loadmat

DATA_DIR = Path(__file__).resolve().parent
TARGET = DATA_DIR / "generalization" / "cfd"
ARCHIVE_URL = (
    "https://github.com/cuilimeng/CrackForest-dataset/archive/refs/heads/master.zip"
)
EXPECTED_IMAGES = 118


def _prepare_mask(mat_path: Path) -> np.ndarray:
    """Read the published MATLAB label object; value 2 denotes crack pixels."""
    values = loadmat(mat_path).get("groundTruth")
    if values is None:
        raise ValueError(f"No groundTruth variable in {mat_path.name}")
    segmentation = np.asarray(values[0][0][0])
    if segmentation.ndim != 2:
        raise ValueError(f"Unexpected label dimensions in {mat_path.name}")
    return (segmentation == 2).astype(np.uint8) * 255


def download_dataset():
    """Download only images and pixel labels, leaving the source archive out."""
    images_dir = TARGET / "images"
    masks_dir = TARGET / "masks"
    if images_dir.is_dir() and masks_dir.is_dir():
        images = sorted(images_dir.glob("*.jpg"))
        masks = sorted(masks_dir.glob("*.png"))
        if len(images) == len(masks) == EXPECTED_IMAGES:
            print(f"CrackForest is ready: {len(images)} image-mask pairs.")
            return
        raise FileExistsError("The existing CrackForest folder is incomplete.")

    TARGET.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="cfd_", dir=TARGET.parent) as temp_name:
        temp = Path(temp_name)
        archive_path = temp / "crackforest.zip"
        extracted = temp / "source"
        extracted.mkdir()
        print("Downloading CrackForest dataset from its official repository...")
        request = Request(ARCHIVE_URL, headers={"User-Agent": "CSE281-course-project"})
        with urlopen(request, timeout=30) as response, archive_path.open("wb") as target:
            shutil.copyfileobj(response, target)
        with ZipFile(archive_path) as archive:
            image_names = [
                name for name in archive.namelist()
                if "/image/" in name and name.lower().endswith(".jpg")
            ]
            label_names = [
                name for name in archive.namelist()
                if "/groundTruth/" in name and name.lower().endswith(".mat")
            ]
            image_by_stem = {Path(name).stem: name for name in image_names}
            label_by_stem = {Path(name).stem: name for name in label_names}
            pair_stems = sorted(set(image_by_stem) & set(label_by_stem))
            if len(pair_stems) != EXPECTED_IMAGES or len(label_names) != EXPECTED_IMAGES:
                raise ValueError(
                    "Unexpected CrackForest archive contents: "
                    f"images={len(image_names)}, labels={len(label_names)}, "
                    f"sample={archive.namelist()[:12]}"
                )
            selected_members = [
                member for stem in pair_stems
                for member in (image_by_stem[stem], label_by_stem[stem])
            ]
            for member in selected_members:
                relative = PurePosixPath(member)
                if relative.is_absolute() or ".." in relative.parts:
                    raise ValueError("Unsafe dataset archive member path")
                target_path = extracted.joinpath(*relative.parts[1:])
                target_path.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(member) as source, target_path.open("wb") as target_file:
                    shutil.copyfileobj(source, target_file)

        prepared = temp / "prepared"
        images_dir = prepared / "images"
        masks_dir = prepared / "masks"
        images_dir.mkdir(parents=True)
        masks_dir.mkdir(parents=True)
        for image_path in sorted((extracted / "image").glob("*.jpg")):
            label_path = extracted / "groundTruth" / f"{image_path.stem}.mat"
            bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if bgr is None:
                raise ValueError(f"Could not read {image_path.name}")
            mask = _prepare_mask(label_path)
            if mask.shape != bgr.shape[:2]:
                raise ValueError(f"Image and mask sizes differ for {image_path.name}")
            shutil.copy2(image_path, images_dir / image_path.name)
            if not cv2.imwrite(str(masks_dir / f"{image_path.stem}.png"), mask):
                raise OSError(f"Could not save mask for {image_path.name}")
        TARGET.mkdir(parents=True)
        shutil.move(str(images_dir), str(TARGET / "images"))
        shutil.move(str(masks_dir), str(TARGET / "masks"))
    print(f"Prepared {EXPECTED_IMAGES} CrackForest image-mask pairs at {TARGET}.")


if __name__ == "__main__":
    download_dataset()
