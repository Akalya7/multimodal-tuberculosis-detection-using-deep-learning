from pathlib import Path

from src.data import make_datasets
from src.models import build_densenet, build_mobilenet
from src.train import train_model
from src.evaluate import evaluate_model, evaluate_average_ensemble

DATA_DIR = Path("data/chest_xray")
ARTIFACT_DIR = Path("artifacts")
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 16
EPOCHS = 10
SEED = 42


def main():
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

    train_ds, val_ds, class_names = make_datasets(
        DATA_DIR,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        seed=SEED,
    )

    print("Class order:", class_names)
    if class_names != ["Normal", "TB"]:
        raise ValueError(
            "Expected class folders named exactly 'Normal' and 'TB'. "
            f"Found: {class_names}"
        )

    densenet = build_densenet(IMAGE_SIZE)
    mobilenet = build_mobilenet(IMAGE_SIZE)

    densenet_path = ARTIFACT_DIR / "densenet121.keras"
    mobilenet_path = ARTIFACT_DIR / "mobilenetv2.keras"

    train_model(densenet, train_ds, val_ds, densenet_path, EPOCHS)
    train_model(mobilenet, train_ds, val_ds, mobilenet_path, EPOCHS)

    densenet_metrics, densenet_probs, labels = evaluate_model(
        densenet, val_ds, "DenseNet121", ARTIFACT_DIR
    )
    mobilenet_metrics, mobilenet_probs, labels_2 = evaluate_model(
        mobilenet, val_ds, "MobileNetV2", ARTIFACT_DIR
    )

    if not (labels == labels_2).all():
        raise RuntimeError("Validation label order differs between model evaluations.")

    evaluate_average_ensemble(
        labels,
        densenet_probs,
        mobilenet_probs,
        ARTIFACT_DIR,
    )

    print("\nTraining and evaluation complete.")
    print("Metrics are saved in:", ARTIFACT_DIR.resolve())
    print("Remember: these are your run's results, not automatically the paper's 96%.")


if __name__ == "__main__":
    main()
