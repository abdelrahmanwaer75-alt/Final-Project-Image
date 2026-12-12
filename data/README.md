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

The downloader supports both the published archive's
`Concrete400/Segmentation/...` layout and a direct `Segmentation/...` layout.
It reuses an existing local archive and stores prepared files under
`data/dataset/images/` and `data/dataset/masks/`. Raw data stays out of Git.

## CrackForest (generalization bonus)

The optional generalization study uses 118 manually annotated pavement images.
The dataset authors limit use to non-commercial research. The downloader
converts the published MATLAB annotations to binary PNG masks and keeps the
result under `data/generalization/cfd/`, which is ignored by Git.

```bash
python data/download_generalization_dataset.py
python -m experiments.run_generalization
```

Source: <https://github.com/cuilimeng/CrackForest-dataset>. Cite Shi et al.,
"Automatic road crack detection using random structured forests," IEEE
Transactions on Intelligent Transportation Systems, 2016.
