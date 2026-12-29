# Multimodal Tuberculosis Detection Using Deep Learning

**Individual Master's Project by Akalya A.**  
**Project Guide: Dr. Saranya K. G.**

## Project Overview

This is an individual Master's project focused on tuberculosis detection using a multimodal deep learning approach.

The project explores combining chest X-ray images with clinical patient information to classify cases as Normal or Tuberculosis (TB).

The implementation is a reconstructed version based on the research paper *A Multimodal Approach to Detect the Tuberculosis Using Deep Learning Technique*.

## Project Architecture

The proposed multimodal architecture consists of the following components:

### 1. Image Feature Extraction
- DenseNet121
- MobileNetV2
- Extracts image features from chest X-ray images.

### 2. Clinical Feature Processing
- Transformer branch
- Graph Neural Network (GNN) branch
- Processes clinical information such as age and symptoms.

### 3. Multimodal Fusion
- Attention-based fusion combines image and clinical features.
- A final classification layer generates the prediction.

## Current Implementation

The repository contains the reconstructed multimodal model and its supporting modules.

The implementation includes:

- Clinical data preprocessing.
- Image and clinical dataset loading.
- DenseNet121 and MobileNetV2 feature extraction.
- Clinical Transformer and GNN branches.
- Attention-based multimodal fusion.
- Model training and evaluation.
- Model saving and reloading.

This implementation has been tested using a small synthetic dataset to verify the data-loading, training, prediction, saving and evaluation pipeline.

**The synthetic dataset is used only for code testing. It does not represent real chest X-ray images or demonstrate actual tuberculosis detection performance.**

This is a reconstructed implementation and is not guaranteed to reproduce the original research code or results exactly.

## Dataset

The dataset is **not included** in this repository.

Users must obtain an appropriate chest X-ray dataset with reliable labels and prepare the corresponding clinical information before training the model.

### Expected Dataset Structure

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

### Required CSV Columns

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

Use consistent encoding for clinical features and document the gender encoding used by your dataset.

### Label Mapping

- `0` – Normal
- `1` – Tuberculosis

Example image path in a CSV:

```text
images/image_001.png
```

The dataset loader uses `data/` as the image root directory.

Keep the training, validation and test sets separate. Where patient identifiers are available, use patient-wise separation to reduce data leakage.

Do not upload medical images or patient information to GitHub unless the dataset licence and privacy requirements explicitly permit it.

## Installation

Python 3.10–3.13 is suitable for the listed dependency versions. The implementation has been tested in Google Colab using Python 3.13.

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

After preparing the dataset in the expected format, run the following command from the project root directory:

```bash
python main.py
```

The training script uses:

- `data/train.csv`
- `data/validation.csv`
- `data/test.csv`

The model is trained using the training dataset, monitored using the validation dataset, and evaluated using the separate test dataset.

## Output

The trained model and related evaluation outputs are stored in:

```text
artifacts/
```

The main multimodal model is saved as:

```text
artifacts/multimodal_tb.keras
```

Other outputs include training history, evaluation metrics, classification report and confusion matrix.

Generated model files and artifacts are excluded from GitHub through `.gitignore`.

## Research Reference

*A Multimodal Approach to Detect the Tuberculosis Using Deep Learning Technique.*

Saranya K. G. and Akalya A.

Journal of Soft Computing Paradigm, 2025, Volume 7, Issue 4, pages 362–385.

DOI: https://doi.org/10.36548/jscp.2025.4.004

The research paper reports 96% accuracy for its proposed multimodal approach. This is the result reported in the published paper and has **not been independently reproduced or verified by this reconstructed implementation**.

## Disclaimer

This repository is an academic learning and research project. It is not a medical device and must not be used for clinical diagnosis or treatment decisions.

The model's actual TB detection performance must be evaluated using an appropriate, independently held-out real-world dataset before drawing research or clinical conclusions.
