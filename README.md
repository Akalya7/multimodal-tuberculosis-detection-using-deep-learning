# Multimodal Tuberculosis Detection Using Deep Learning

Research project by **Akalya A.** and Saranya K. G.  
This repository is being reconstructed from the research paper *A Multimodal Approach to Detect the Tuberculosis Using Deep Learning Technique*.

## Current implementation status

This first runnable version is an **image-only baseline** using transfer learning with DenseNet121 and MobileNetV2. It is not yet the complete multimodal system described in the paper.

The paper reports 96% accuracy for its multimodal ensemble. That is a paper-reported result, **not a result reproduced by this repository**. Your results will be generated from the dataset and training run you perform.

## Dataset

The dataset is not included in this repository. Obtain the chest X-ray images from the original data provider and follow its access, attribution, and redistribution conditions.

For the first baseline, arrange images like this:

```text
data/
└── chest_xray/
    ├── Normal/
    │   ├── image_001.png
    │   └── ...
    └── TB/
        ├── image_001.png
        └── ...
```

The folder names are case-sensitive. Do not upload the images to GitHub.

The paper describes Montgomery County, Shenzhen Hospital, Qatar University, and NIH data sources. The official NLM page describes the Montgomery and Shenzhen collections and their restrictions. Dataset counts and labels should be checked against the exact dataset version you obtain.

## Setup

Python 3.10 or 3.11 is recommended.

```bash
python -m venv .venv
```

Activate the environment:

Windows:
```bash
.venv\\Scripts\\activate
```

macOS/Linux:
```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Train

From the repository root:

```bash
python main.py
```

The script trains DenseNet121 and MobileNetV2 separately, evaluates both on the held-out validation split, and evaluates a simple average-probability ensemble.

## Output

Trained model files and evaluation results are written under `artifacts/`. These files are ignored by Git by default; do not commit large model weights unless you intentionally choose an appropriate model-hosting method.

## Important evaluation note

This starter uses an image-level random split because a patient identifier file has not yet been configured. If the dataset provides patient IDs, use a patient-wise split before treating results as a research evaluation. Never tune on the held-out test set.

This is an academic learning project, not a medical device or diagnostic tool. Predictions must not be used for clinical decisions.

## Research reference

A Multimodal Approach to Detect the Tuberculosis Using Deep Learning Technique.  
Saranya K. G. and Akalya A.  
Journal of Soft Computing Paradigm, 2025, DOI: https://doi.org/10.36548/jscp.2025.4.004

The paper is licensed CC BY-NC 4.0. Retain attribution and check the terms for any third-party dataset or code before redistribution.
