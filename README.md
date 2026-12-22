# Concrete Crack Detection and Segmentation

A Digital Image Processing project for detecting and segmenting cracks in concrete surfaces using classical image processing techniques.

The project is developed using Python, NumPy, and OpenCV as part of the CSE281 Digital Image Processing course at Alamein International University.

## 1. Project Overview

Concrete cracks can affect the safety and durability of buildings and infrastructure. Detecting these cracks from images can help identify damaged areas and support maintenance decisions.

The goal of this project is to analyze concrete images and detect crack regions using classical image processing techniques.

The project focuses on:

- Image analysis and preprocessing.
- Image enhancement and restoration.
- Spatial and frequency-domain processing.
- Image segmentation.
- Morphological operations.
- Quantitative evaluation using segmentation metrics.

This project uses traditional image processing methods rather than deep learning models.

## 2. Dataset

The project uses the **Concrete400** dataset.

**Dataset information:**
- 379 concrete images.
- 379 corresponding pixel-level binary masks.
- Image resolution: 512 × 512 pixels.
- Images and masks are used for crack segmentation.
- The dataset is publicly available under the Creative Commons Attribution 4.0 International license (CC BY 4.0).

**Dataset source:**

https://zenodo.org/records/21193945

**DOI:** https://doi.org/10.5281/zenodo.21193945

### Dataset Split

The project uses a custom seeded split:

| Split | Number of Images |
|---|---:|
| Development | 265 |
| Test | 114 |
| Total | 379 |

The split uses random seed 42.

The raw dataset is not included in this GitHub repository because of its size. It can be downloaded using the provided script.

### Downloading the Dataset

After cloning the repository and installing the requirements, run:

```bash
python data/download_dataset.py
```

The script downloads and extracts the dataset into:

```text
data/
└── dataset/
    ├── images/
    └── masks/
```

If the dataset already exists and is complete, the script detects it and skips downloading it again.

For more information, see `data/README.md`.

## 3. Image Processing Techniques

The project explores several classical image processing techniques:

### Image Enhancement
- Contrast enhancement.
- Histogram-based enhancement.
- Image sharpening.

### Image Restoration
- Noise reduction.
- Smoothing filters.
- Restoration techniques.

### Frequency-Domain Processing
- Discrete Fourier Transform (DFT).
- Frequency spectrum analysis.
- Frequency-domain filtering.

### Segmentation
- Global thresholding.
- Otsu thresholding.
- Adaptive thresholding.
- Different segmentation approaches.

### Morphological Operations
- Erosion.
- Dilation.
- Opening.
- Closing.

### Evaluation
The segmentation methods are evaluated using:

- Intersection over Union (IoU).
- Precision.
- Recall.
- F1-score.

## 4. Project Structure

```text
Final-Project-Image/
│
├── python/
│   ├── app/
│   │   ├── app.py
│   │   └── server.py
│   └── src/
│       ├── data.py
│       ├── enhancement.py
│       ├── evaluate.py
│       ├── frequency.py
│       ├── metrics.py
│       ├── pipeline.py
│       ├── compression.py
│       ├── morphology.py
│       ├── restoration.py
│       ├── run_pipeline.py
│       └── segmentation.py
│
├── frontend/
│   ├── app.js
│   ├── index.html
│   └── styles.css
│
├── archive/
│   └── Concrete_Crack_Final_original_no_outputs.ipynb
│
├── configs/
│   ├── baseline_1.json
│   ├── baseline_2.json
│   ├── default.json
│   ├── final.json
│   ├── pipeline_a.json
│   ├── pipeline_b.json
│   └── pipeline_c.json
│
├── docs/
│   ├── build_pipeline_diagram.py
│   └── pipeline-block-diagram.svg
│
├── data/
│   ├── README.md
│   ├── download_dataset.py
│   └── download_generalization_dataset.py
│
├── experiments/
│   ├── scripts/
│   │   ├── benchmark_colab.py
│   │   ├── hand_worked_examples.py
│   │   ├── run_generalization.py
│   │   ├── run_image_analysis_studies.py
│   │   └── run_required_experiments.py
│   └── results/
│       ├── analysis/
│       ├── compression/
│       ├── evaluation/
│       │   └── failures/
│       ├── generalization/
│       ├── metadata/
│       └── robustness/
│
├── Milestone/
│   ├── Milestone 1 _Image.pdf
│   ├── Milestone 2 _Image.pdf
│   ├── Milestone 3 _Image.pdf
│   └── Milestone 4 _Image.pdf
|
├── notebooks/
│   ├── 01_image_analysis.ipynb
│   └── 02_results.ipynb
│
├── report/
│   ├── CSE281_Technical Report.pdf
│   ├── Presentation.pptx
│   └── SUBMISSION_LINKS.md
|
├── tests/
│   ├── test_src_smoke.py
│   ├── test_pipeline.py
│   ├── test_requirements.py
│   └── test_web_app.py
│
├── .gitignore
├── README.md
├── requirements-web.txt
├── render.yaml
└── requirements.txt
```

## 5. Source Code Modules

| Module | Description |
|---|---|
| `data.py` | Dataset loading and data preparation |
| `enhancement.py` | Image enhancement techniques |
| `restoration.py` | Image restoration and noise reduction |
| `frequency.py` | Frequency-domain processing |
| `segmentation.py` | Crack segmentation methods |
| `morphology.py` | Morphological image operations |
| `metrics.py` | Segmentation evaluation metrics |
| `evaluate.py` | Evaluation and comparison utilities |
| `pipeline.py` | Unified image-processing entry point and result overlay |
| `run_pipeline.py` | Command-line interface for running segmentation |

## 6. Experimental Results

The following table presents the final test-set results.

| Method | Mean IoU | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Baseline 1 | 0.1322 | 0.1779 | 0.7803 | 0.2172 |
| Pipeline B (C=33) | 0.1092 | 0.1725 | 0.4768 | 0.1874 |
| Baseline 2 | 0.0812 | 0.0830 | 0.8822 | 0.1454 |
| Pipeline A | 0.0563 | 0.0568 | 0.9447 | 0.1044 |
| Pipeline C | 0.0467 | 0.0538 | 0.8166 | 0.0827 |

### Main Observations

- Baseline 1 achieved the highest Mean IoU on the test set.
- Pipeline B achieved the second-highest Mean IoU.
- The methods show different precision and recall trade-offs.
- High recall does not necessarily mean accurate segmentation, since false positive pixels can reduce precision and IoU.
- The results demonstrate that more complex processing does not always produce better segmentation.

The results are reported as measured, including the limitations of the evaluated methods.
Per-image IoU, standard deviation, best/worst images, and failure examples are saved
in `experiments/results/evaluation/test_summary.csv` and `experiments/results/evaluation/test_failure_analysis_worst20.csv`.

## Pipeline Stages and Data Ranges

The block diagram shows every configured stage, its image type and numeric range.
Regenerate it after changing a pipeline with `python docs/build_pipeline_diagram.py`.

![Block diagram of the five configured pipelines](docs/pipeline-block-diagram.svg)

## 7. Installation and Setup

### Requirements

- Python 3
- NumPy
- OpenCV
- scikit-image
- Matplotlib
- Pandas
- SciPy
- Jupyter Notebook

The required package versions are listed in `requirements.txt`.

### Clone the Repository

```bash
git clone https://github.com/abdelrahmanwaer75-alt/Final-Project-Image.git
```

### Enter the Project Directory

```bash
cd Final-Project-Image
```

### Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### Download the Dataset

```bash
python data/download_dataset.py
```

### Run the Notebooks

Start Jupyter Notebook:

```bash
jupyter notebook
```

Then open:

1. `notebooks/01_image_analysis.ipynb`
2. `notebooks/02_results.ipynb`

Run the notebook cells to explore the image analysis, experiments, and evaluation results.


## 8. Running the Demo App

The easiest option on Windows is the project launcher from PowerShell:

```powershell
cd "Final-Project-Image"
.\run-project.ps1
```

It creates `.venv` if needed, checks the web dependencies, opens the browser, and
runs the local app in the same PowerShell window. Keep that window open while using
the app; press `Ctrl+C` there to stop the server. If script execution is
restricted for the current shell, launch it with:

```powershell
powershell -ExecutionPolicy Bypass -File .\run-project.ps1
```

Optional work can run before the app starts:

```powershell
.\run-project.ps1 -RunTests -NoBrowser
.\run-project.ps1 -RunExperiments
.\run-project.ps1 -RunGeneralization
```

Use `-DownloadData` with either experiment switch when its dataset is missing.
Use `-InstallDependencies` to reinstall the pinned packages. Experiment switches
run the full study and can take considerably longer than starting the demo.

The equivalent direct Python command is:

```bash
python -m python.app.app
```

Open `http://127.0.0.1:8000`, choose one image, several images, or a folder, then
select a method and click **Process images**. The folder picker includes images in
subfolders. Results are processed in order and grouped vertically by filename; each
result includes the prediction mask, overlay, measurements, component boxes, and
expandable intermediate stages with per-stage timings. Images are processed in
memory and are not saved by the demo server. The service can be deployed from
`render.yaml`.

To evaluate a labeled dataset from the same page, switch to **Evaluate a dataset**
and add one image, several images, or a whole image folder. Add the matching masks
using the same choices. Files are paired by relative path (with a unique-filename fallback). The app runs the frozen
method from `configs/final.json` on every pair and reports per-image and aggregate
IoU, precision, recall, F1, processing time, and lossless RLE compression results.
Use **Download per-image CSV** to save the detailed results. This evaluation does
not tune parameters on the uploaded dataset.

The results for **Inspect photos** and **Evaluate a dataset** are kept separately;
switching between the two views does not clear either result set.

The highlighted pixels are algorithm predictions and are not a professional
structural safety assessment.

### Run from the Command Line

```bash
python -m python.src.run_pipeline path/to/concrete_image.jpg --method "Baseline 1"
```

Optional arguments:

- `--method`: `Baseline 1`, `Baseline 2`, `Pipeline A`, `Pipeline B (C=33)`,
  or `Pipeline C`.
- `--output`: output directory (default: `python/app/outputs`).

## 9. Reproduce Experiments and Final Evaluation

Run development tuning, restoration comparisons, noise robustness, and the held-out
test evaluation from the project root:

```bash
python -m experiments.scripts.run_required_experiments --author "Team member name"
```

The command tunes only on the fixed Development split, selects the method there,
then evaluates the held-out Test split. It saves the unified run log, parameter
sweeps, per-image results, mean and standard deviation, best and worst images,
failure examples and stage timings under the matching subfolders in `experiments/results/`, and writes the selected
parameters to `configs/final.json`.
The unified run log is saved to `experiments/results/metadata/experiment_log.csv`,
with a JSON copy at `experiments/results/metadata/experiment_log.json`.
The same run compares point and directional line masks, Canny before and after
edge linking, and a rasterized Hough-line mask against Development ground truth;
per-method IoU is saved in `experiments/results/analysis/edge_methods/point_line_edge_comparison.csv`.

Recreate the resolution and gray-level reduction analysis on a representative
Development image (the script defines task feasibility as retaining at least 90%
of that image's full-resolution IoU):

```bash
python -m experiments.scripts.run_image_analysis_studies
```

It writes the IoU table and comparison figures under the matching subfolders in `experiments/results/`.
In the current run, image `image_253.jpg` retained at least 90% of its original
IoU at the lowest tested settings: 32 × 32 pixels and 2 gray levels. This is a
single-image diagnostic, not a claim that all dataset images work at those settings.

Run the separate generalization test by downloading CrackForest and evaluating the
method selected on Concrete400 Development. CrackForest is restricted by its
authors to non-commercial research use; the download script keeps data out of Git.

```bash
python data/download_generalization_dataset.py
python -m experiments.scripts.run_generalization --author "Team member name"
```

The second dataset is used for testing only. No parameters are tuned on it.

### Check the Colab CPU Runtime Requirement

After opening this repository in a free Google Colab CPU runtime and downloading
Concrete400, run:

```bash
python -m pip install -r requirements.txt
python data/download_dataset.py
python -m experiments.scripts.benchmark_colab
```

The benchmark runs the frozen method in `configs/final.json` over all 114 Test
images; it does not tune parameters.

## 10. Running Tests

Tests include worked metric/filter examples, NumPy/OpenCV agreement checks,
compression round trips, pipeline outputs, and the HTTP demo endpoints. GitHub
Actions runs the same suite on pushes and pull requests.

Run:

```bash
python -m unittest discover -s tests -v
```

## 11. Bonus Work and Deployment

The repository includes a Render Blueprint for a public demo, unit tests with
continuous integration, a second-dataset generalization runner, lossless RLE
encoding and decoding, and a vectorized encoder benchmark. The experiment command
saves per-mask compression ratios and reference-versus-vectorized encoding times.
Across the 114 held-out masks, RLE round-trips were lossless; median compression
was 1.94× and median vectorized-encoder speedup was 292×. The separate CFD check
measured mean IoU 0.0533 over 118 labelled images. The method was selected on
Concrete400 Development and was not tuned on CFD. Public hosting requires
connecting this repository to a Render account and creating the service from the Blueprint.

## 12. Reproducibility

To support reproducibility:

- The custom dataset split uses random seed 42.
- Package versions are specified in `requirements.txt`.
- Experiment runs, test metrics, robustness summaries and compression results are
  saved in the matching `experiments/results/` subfolders. The committed copies under `experiments/results/` are
the ones produced by `python -m experiments.scripts.run_required_experiments`, and
that command is the source of record: the notebook writes its own copies under
`experiments/results/notebook/` so it never overwrites them.
- The dataset download script checks whether the dataset is already available before downloading it again.


## 13. Team and Course Information

**Course:** CSE281 - Digital Image Processing

**University:** Alamein International University

**Project:** Concrete Crack Detection and Segmentation

## 14. References

1. Le, Hoai Nam, et al. "Concrete400: A Multi-Task Pixel-Level Crack Dataset from Urban Infrastructure in Vietnam." Data in Brief (2026). https://doi.org/10.1016/j.dib.2026.113246

2. Concrete400 Dataset. Zenodo. https://zenodo.org/records/21193945

3. CrackForest Dataset. https://github.com/cuilimeng/CrackForest-dataset

## Project Repository

https://github.com/abdelrahmanwaer75-alt/Final-Project-Image

## Final Submission

The final project report, presentation slides, and demonstration video link are available in the `report/` directory.

- [Final Technical Report](report/CSE281_Technical%20Report.pdf)
- [Presentation Slides](report/Presentation.pptx)
- [Demo Video and Submission Links](report/SUBMISSION_LINKS.md)

Final Version: v1.0