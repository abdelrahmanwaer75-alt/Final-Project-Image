
# Concrete Crack Detection and Segmentation

## Project Overview
This project focuses on detecting and segmenting cracks in concrete images using classical Digital Image Processing techniques.

The project does not use Machine Learning or Deep Learning models.

## Dataset
- Dataset: Concrete400
- Total images: 379
- Image size: 512 × 512
- Images are divided into Development and Test sets.
- Development set: 265 images
- Test set: 114 images

## Project Structure

```text
Final-Project-Image/
├── Milestone/
├── configs/
├── data/
├── notebooks/
├── src/
├── tests/
├── experiments/
├── app/
├── report/
├── README.md
└── requirements.txt
```

## Main Techniques
- Image Enhancement
- Noise Removal and Restoration
- Frequency Domain Filtering
- Image Segmentation
- Morphological Operations
- Performance Evaluation

## Team
This project is developed as a team project for the Image Processing course.

## Project Status
Currently under development.


## Source Modules
The final notebook imports reusable implementations from `src/` rather than redefining them in later experiment sections.

- `data.py`: image/mask loading, deterministic Development/Test split, and dataset validation.
- `enhancement.py`: spatial enhancement and NumPy filtering implementations.
- `restoration.py`: controlled noise generation and spatial restoration.
- `frequency.py`: ideal, Butterworth, and Gaussian frequency filters.
- `segmentation.py`: Baselines 1–2, Pipelines A–C, ablation variants, edge operators, and the RGB inference entry point.
- `morphology.py`: binary morphology, hole filling, component cleanup, and measurements.
- `metrics.py`: MSE, PSNR, IoU, Precision, Recall, F1, and method evaluation.
- `evaluate.py`: additional reusable evaluation and comparison utilities.

## Running the Notebook
The notebook expects the dataset at `/content/drive/MyDrive/concrete_project/dataset/` when run in Google Colab. It adds the project repository to Python's import path (cloning the repository in Colab if it is not already present), then imports the implementations from `src/`. Run the notebook from top to bottom so the Development-only model selection occurs before the held-out Test evaluation.

### Quick source-module check
From the repository root, run `python -m unittest discover -s tests -v` to execute the synthetic smoke tests. These tests check imports, binary-mask handling, segmentation output shapes, and core metrics; they do not replace a full run against the Concrete400 dataset.


## Local workflow (VS Code)

1. Install dependencies with `python -m pip install -r requirements.txt`.
2. Extract the Concrete400 dataset so the folders are `data/dataset/images` and `data/dataset/masks`.
3. Open the project folder in VS Code and select the Python environment containing the requirements.
4. Run `notebooks/01_image_analysis.ipynb` for dataset exploration and image-processing examples.
5. Run `notebooks/02_results.ipynb` for Development evaluation, ablation, held-out Test evaluation, failure analysis, and experiment exports.

The notebooks import processing and evaluation functions from `src/`. Generated CSV files, JSON metadata, and the final comparison plot are saved under `experiments/`. Dataset files and generated experiment outputs are not committed by default.
