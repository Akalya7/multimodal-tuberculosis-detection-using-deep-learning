# Multimodal Tuberculosis Detection Using Deep Learning

**Research project by Akalya A. and Saranya K. G.**

This project is a reconstructed implementation based on the research paper *A Multimodal Approach to Detect the Tuberculosis Using Deep Learning Technique*.

The objective is to explore tuberculosis detection by combining chest X-ray images with clinical patient information using deep learning.

## Project Architecture

The proposed multimodal architecture contains the following components:

1. **Image Feature Extraction**
   - DenseNet121
   - MobileNetV2
   - Extracts features from chest X-ray images.

2. **Clinical Feature Processing**
   - Transformer branch
   - Graph Neural Network (GNN) branch
   - Processes clinical information such as age and symptoms.

3. **Multimodal Fusion**
   - Attention-based fusion combines image and clinical features.
   - A final classification layer produces the prediction.

## Current Implementation

The repository contains the reconstructed multimodal model and its supporting modules.

The implementation includes:
- Clinical data preprocessing.
- Image and clinical dataset loading.
- DenseNet121 and MobileNetV2 feature extraction.
- Clinical Transformer and GNN branches.
- Attention-based multimodal fusion.
- Training and evaluation pipeline.

This is a reconstructed implementation and is not guaranteed to reproduce the original research code exactly.

## Dataset

The dataset is not included in this repository.

Prepare your dataset in the following structure:

```text
data/
├── images/
│   ├── image_001.png
│   ├── image_002.png
│   └── ...
├── train.csv
├── validation.csv
└── test.csv
```

Each CSV file must contain these columns:

| Column | Description |
|---|---|
| image_path | Relative path to the chest X-ray image |
| age | Patient age |
| gender | Binary encoded gender value |
| cough | 0 or 1 |
| fever | 0 or 1 |
| weight_loss | 0 or 1 |
| chest_pain | 0 or 1 |
| night_sweats | 0 or 1 |
| fatigue | 0 or 1 |
| breathlessness | 0 or 1 |
| label | Classification label: 0 or 1 |

Use consistent binary encoding for clinical features and document the gender encoding used by your dataset.

The expected label mapping is:

- 0 – Normal
- 1 – Tuberculosis

Example image path in a CSV:

```text
images/image_001.png
```

The dataset loader uses `data/` as the image root directory.

Keep the training, validation, and test sets separate. Where patient identifiers are available, use patient-wise separation to reduce data leakage.

Do not upload medical images or patient information to GitHub unless the dataset licence and privacy requirements explicitly permit it.

## Installation

Python 3.10, 3.11, or 3.12 is recommended for the listed TensorFlow dependency range.

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

Activate it on macOS/Linux:

```bash
source .venv/bin/activate
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

## Training

From the project root directory, run:

```bash
python main.py
```

The training script uses:

- `data/train.csv`
- `data/validation.csv`
- `data/test.csv`

The model is trained using the training dataset, monitored using the validation dataset, and evaluated using the separate test dataset.

## Output

The trained model and related outputs are stored in:

```text
artifacts/
```

The main multimodal model is saved as:

```text
artifacts/multimodal_tb.keras
```

Generated model files and artifacts are excluded from GitHub through `.gitignore`.

## Research Reference

*A Multimodal Approach to Detect the Tuberculosis Using Deep Learning Technique.*

Saranya K. G. and Akalya A.

Journal of Soft Computing Paradigm, 2025, Volume 7, Issue 4, pages 362–385.

DOI: https://doi.org/10.36548/jscp.2025.4.004

The research paper reports 96% accuracy for its proposed multimodal approach. This is the result reported in the paper and has **not been independently reproduced or verified by this reconstructed implementation**.

## Disclaimer

This repository is an academic learning and research project. It is not a medical device and must not be used for clinical diagnosis or treatment decisions. Model performance must be evaluated on an appropriate, independently held-out dataset before drawing research conclusions.
