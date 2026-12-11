from pathlib import Path
import csv
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay,
)


def _collect_predictions(model, dataset):
    y_true, probabilities = [], []
    for images, labels in dataset:
        probs = model.predict(images, verbose=0).reshape(-1)
        probabilities.extend(probs.tolist())
        y_true.extend(labels.numpy().reshape(-1).astype(int).tolist())
    return np.asarray(y_true), np.asarray(probabilities)


def _save_metrics(y_true, y_pred, name, output_dir):
    metrics = {
        "model": name,
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1_score": f1_score(y_true, y_pred, zero_division=0),
    }

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(output_dir / f"{name.lower()}_metrics.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=metrics.keys())
        writer.writeheader()
        writer.writerow(metrics)

    print(f"\n{name} results")
    print(classification_report(
        y_true, y_pred, target_names=["Normal", "TB"], zero_division=0
    ))
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    display = ConfusionMatrixDisplay(cm, display_labels=["Normal", "TB"])
    display.plot(cmap="Blues", values_format="d")
    plt.title(f"{name} confusion matrix")
    plt.tight_layout()
    plt.savefig(output_dir / f"{name.lower()}_confusion_matrix.png", dpi=150)
    plt.close()
    return metrics


def evaluate_model(model, dataset, name, output_dir):
    y_true, probabilities = _collect_predictions(model, dataset)
    y_pred = (probabilities >= 0.5).astype(int)
    metrics = _save_metrics(y_true, y_pred, name, output_dir)
    return metrics, probabilities, y_true


def evaluate_average_ensemble(y_true, probs_a, probs_b, output_dir):
    # Simple probability averaging baseline. It is not the paper's full multimodal fusion.
    ensemble_probs = (probs_a + probs_b) / 2.0
    y_pred = (ensemble_probs >= 0.5).astype(int)
    return _save_metrics(y_true, y_pred, "DenseNet_MobileNet_Average", output_dir)
