
from pathlib import Path
import json

import numpy as np
import tensorflow as tf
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

from src.multimodal import build_full_multimodal_model
from src.multimodal_data import load_multimodal_dataset


def save_training_history(history, output_dir):
    output_dir = Path(output_dir)

    # Save training history as JSON
    history_data = {
        key: [float(value) for value in values]
        for key, values in history.history.items()
    }

    with open(output_dir / "training_history.json", "w") as file:
        json.dump(history_data, file, indent=4)

    # Plot training and validation accuracy/loss
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(history.history["accuracy"], label="Training")
    axes[0].plot(history.history["val_accuracy"], label="Validation")
    axes[0].set_title("Model Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()

    axes[1].plot(history.history["loss"], label="Training")
    axes[1].plot(history.history["val_loss"], label="Validation")
    axes[1].set_title("Model Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(output_dir / "training_history.png", dpi=150)
    plt.close()


def evaluate_multimodal_model(model, dataset, output_dir):
    y_true = []
    probabilities = []

    # Collect predictions from image and clinical inputs
    for (images, clinical_data), labels in dataset:
        predictions = model.predict(
            [images, clinical_data],
            verbose=0
        )

        probabilities.extend(
            predictions.reshape(-1).tolist()
        )

        y_true.extend(
            labels.numpy().reshape(-1).astype(int).tolist()
        )

    y_true = np.asarray(y_true)
    probabilities = np.asarray(probabilities)

    y_pred = (probabilities >= 0.5).astype(int)

    # Calculate evaluation metrics
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(
            precision_score(y_true, y_pred, zero_division=0)
        ),
        "recall": float(
            recall_score(y_true, y_pred, zero_division=0)
        ),
        "f1_score": float(
            f1_score(y_true, y_pred, zero_division=0)
        ),
    }

    # Save metrics as JSON
    with open(output_dir / "evaluation_results.json", "w") as file:
        json.dump(metrics, file, indent=4)

    # Save detailed classification report
    report = classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=["Normal", "TB"],
        zero_division=0
    )

    with open(output_dir / "classification_report.txt", "w") as file:
        file.write(report)

    # Save confusion matrix
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Normal", "TB"]
    )

    display.plot(cmap="Blues", values_format="d")
    plt.title("Multimodal TB Detection - Confusion Matrix")
    plt.tight_layout()
    plt.savefig(
        output_dir / "confusion_matrix.png",
        dpi=150
    )
    plt.close()

    print("\nIndependent test evaluation:")
    for name, value in metrics.items():
        print(f"{name}: {value:.4f}")

    print("\nClassification Report:")
    print(report)

    return metrics


def train_multimodal_model(
    train_csv,
    validation_csv,
    test_csv,
    image_root="data",
    output_dir="artifacts",
    epochs=10,
    batch_size=8,
    weights="imagenet"
):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load datasets
    train_ds = load_multimodal_dataset(
        train_csv,
        image_root=image_root,
        batch_size=batch_size,
        training=True
    )

    val_ds = load_multimodal_dataset(
        validation_csv,
        image_root=image_root,
        batch_size=batch_size
    )

    test_ds = load_multimodal_dataset(
        test_csv,
        image_root=image_root,
        batch_size=batch_size
    )

    # Build the complete multimodal model
    model = build_full_multimodal_model(weights=weights)

    model_path = output_dir / "multimodal_tb.keras"

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            str(model_path),
            monitor="val_loss",
            save_best_only=True,
            verbose=1
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=3,
            restore_best_weights=True,
            verbose=1
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.2,
            patience=2,
            min_lr=1e-7,
            verbose=1
        )
    ]

    # Train the model
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        callbacks=callbacks
    )

    # Save training graphs and history
    save_training_history(history, output_dir)

    # Reload the best saved model
    model = tf.keras.models.load_model(model_path)

    # Evaluate on the separate test dataset
    test_metrics = model.evaluate(
        test_ds,
        return_dict=True,
        verbose=1
    )

    print("\nTest loss and accuracy:")
    for name, value in test_metrics.items():
        print(f"{name}: {value:.4f}")

    # Calculate additional classification metrics
    classification_metrics = evaluate_multimodal_model(
        model,
        test_ds,
        output_dir
    )

    return model, history, {
        "test_metrics": test_metrics,
        "classification_metrics": classification_metrics
    }
