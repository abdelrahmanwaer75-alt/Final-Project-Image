# Concrete Crack Detection and Segmentation

## Project Overview
A Digital Image Processing project for detecting and segmenting cracks in concrete images using classical image-processing techniques.

The project uses traditional image-processing methods and does not rely on Machine Learning or Deep Learning models.

## Dataset
- Dataset: Concrete400
- Total images: 379
- Image dimensions: 512 × 512
- Development set: 265 images
- Test set: 114 images

**Note:** The dataset is not included in this repository. Download and extract it locally before running the notebooks.

Expected dataset structure:

```text
data/
└── dataset/
    ├── images/
    └── masks/
```

## Project Structure

```text
Final-Project-Image/
├── Milestone/
├── archive/
├── configs/
├── data/
├── experiments/
├── notebooks/
│   ├── 01_image_analysis.ipynb
│   └── 02_results.ipynb
├── src/
├── tests/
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

## Source Modules
Reusable implementations are organized inside `src/`:

- `data.py`: Dataset loading, splitting, and validation.
- `enhancement.py`: Image enhancement and spatial filtering.
- `restoration.py`: Noise generation and image restoration.
- `frequency.py`: Frequency-domain filters.
- `segmentation.py`: Segmentation baselines and pipelines.
- `morphology.py`: Morphological operations and component processing.
- `metrics.py`: MSE, PSNR, IoU, Precision, Recall, and F1-score.
- `evaluate.py`: Evaluation and comparison utilities.

## Running the Project

1. Install the required dependencies:

   ```bash
   python -m pip install -r requirements.txt
   ```

2. Place the dataset in `data/dataset/` using the structure shown above.

3. Open the project folder in VS Code and select the Python environment containing the dependencies.

4. Run the notebooks in order:
   - `01_image_analysis.ipynb`: Dataset exploration and image-processing analysis.
   - `02_results.ipynb`: Method evaluation, ablation study, test evaluation, failure analysis, and experiment results.

## Running Tests

From the repository root, run:

```bash
python -m unittest discover -s tests -v
```

The test suite includes synthetic smoke tests for the source modules and segmentation functionality.

## Experiments
Selected experiment summaries, CSV files, JSON metadata, and comparison plots are included in the `experiments/` directory.

## Project Status
The core implementation, experiments, and notebook evaluations have been completed for the Image Processing course project.

## Team
Developed as a team project for the Image Processing course.س