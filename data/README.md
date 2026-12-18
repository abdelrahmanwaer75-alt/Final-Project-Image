# Datasets

## Concrete400 (primary dataset)

- 379 images with corresponding pixel-level binary crack masks.
- Source: <https://zenodo.org/records/21193945>
- DOI: <https://doi.org/10.5281/zenodo.21193945>
- License: CC BY 4.0.

Download and prepare the dataset with:

```bash
python data/download_dataset.py
```

The downloader looks for the `Segmentation/Image` and `Segmentation/Masks`
folders inside the archive wherever they sit, so it accepts both the published
`Concrete400/Segmentation/...` nesting and a direct `Segmentation/...` layout,
and it matches the folder names case-insensitively. It requires 379 images and
379 masks with matching filenames, extracts them to `data/dataset/images/` and
`data/dataset/masks/`, reuses `data/Concrete400.zip` when that archive is
already present, and deletes the archive after a successful extraction. Running
it again on a complete dataset reports that the dataset is already there. Raw
data stays out of Git.

## CrackForest (generalization bonus)

The optional generalization study uses 118 manually annotated pavement images.
The dataset authors limit use to non-commercial research. The downloader
converts the published MATLAB annotations to binary PNG masks and keeps the
result under `data/generalization/cfd/`, which is ignored by Git.

```bash
python data/download_generalization_dataset.py
python -m experiments.scripts.run_generalization
```

Source: <https://github.com/cuilimeng/CrackForest-dataset>. Cite Shi et al.,
"Automatic road crack detection using random structured forests," IEEE
Transactions on Intelligent Transportation Systems, 2016.
