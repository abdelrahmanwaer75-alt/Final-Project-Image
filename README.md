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
├── app/
│   └── app.py
│
├── archive/
│   └── Concrete_Crack_Final_original_no_outputs.ipynb
│
├── configs/
│   └── default.json
│
├── data/
│   ├── README.md
│   └── download_dataset.py
│
├── experiments/
│   ├── ablation_study_results.csv
│   ├── development_method_summary.csv
│   ├── experiment_log.json
│   ├── final_test_iou_comparison.png
│   ├── processing_times.csv
│   ├── smoothing_kernel_sweep.csv
│   ├── test_failure_analysis_worst20.csv
│   └── test_method_summary.csv
│
├── Milestone 1 _Image.pdf
├── Milestone 2 _Image.pdf
├── Milestone 3 _Image.pdf
│
├── notebooks/
│   ├── 01_image_analysis.ipynb
│   └── 02_results.ipynb
│
├── report/
│
├── src/
│   ├── data.py
│   ├── enhancement.py
│   ├── evaluate.py
│   ├── frequency.py
│   ├── metrics.py
│   ├── pipeline.py
│   ├── run_pipeline.py
│   ├── morphology.py
│   ├── restoration.py
│   └── segmentation.py
│
├── tests/
│   ├── test_src_smoke.py
│   └── test_pipeline.py
│
├── .gitignore
├── README.md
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
| Pipeline B (C=33) | 0.1088 | 0.1717 | 0.4782 | 0.1868 |
| Baseline 2 | 0.0809 | 0.0827 | 0.8826 | 0.1450 |
| Pipeline C | 0.0483 | 0.0547 | 0.6847 | 0.0863 |
| Pipeline A | 0.0480 | 0.0491 | 0.8336 | 0.0906 |

### Main Observations

- Baseline 1 achieved the highest Mean IoU on the test set.
- Pipeline B achieved the second-highest Mean IoU.
- The methods show different precision and recall trade-offs.
- High recall does not necessarily mean accurate segmentation, since false positive pixels can reduce precision and IoU.
- The results demonstrate that more complex processing does not always produce better segmentation.

The results are reported as measured, including the limitations of the evaluated methods.

## 7. Installation and Setup

### Requirements

- Python 3
- NumPy
- OpenCV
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

Launch the desktop interface from the project root:

```bash
python app/app.py
```

Choose an image, select one of the five existing segmentation methods, and click
**Run Crack Detection**. The predicted binary mask and red-highlighted overlay are
saved in `app/outputs/`. On Windows, the saved images open automatically.

The highlighted pixels are algorithm predictions and are not a professional
structural safety assessment.

### Run from the Command Line

```bash
python -m src.run_pipeline path/to/concrete_image.jpg --method "Baseline 1"
```

Optional arguments:

- `--method`: `Baseline 1`, `Baseline 2`, `Pipeline A`, `Pipeline B (C=33)`,
  or `Pipeline C`.
- `--output`: output directory (default: `app/outputs`).

## 9. Running Tests

The project includes basic tests for important source-code functionality.

Run:

```bash
python -m unittest discover -s tests -v
```

## 10. Reproducibility

To support reproducibility:

- The custom dataset split uses random seed 42.
- Package versions are specified in `requirements.txt`.
- Experiment results are saved in the `experiments/` directory.
- The dataset download script checks whether the dataset is already available before downloading it again.

## 11. Team and Course Information

**Course:** CSE281 - Digital Image Processing

**University:** Alamein International University

**Project:** Concrete Crack Detection and Segmentation

## 12. References

1. Le, Hoai Nam, et al. "Concrete400: A Multi-Task Pixel-Level Crack Dataset from Urban Infrastructure in Vietnam." Data in Brief (2026). https://doi.org/10.1016/j.dib.2026.113246

2. Concrete400 Dataset. Zenodo. https://zenodo.org/records/21193945

## Project Repository

https://github.com/abdelrahmanwaer75-alt/Final-Project-Image