
from pathlib import Path

from src.multimodal_train import train_multimodal_model


# Dataset paths
TRAIN_CSV = Path("data/train.csv")
VALIDATION_CSV = Path("data/validation.csv")
TEST_CSV = Path("data/test.csv")

# Image folder
IMAGE_ROOT = Path("data")

# Training settings
ARTIFACT_DIR = Path("artifacts")
EPOCHS = 10
BATCH_SIZE = 8


def main():
    # Create output folder
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

    # Check whether the dataset files exist
    required_files = [
        TRAIN_CSV,
        VALIDATION_CSV,
        TEST_CSV,
    ]

    for file_path in required_files:
        if not file_path.exists():
            raise FileNotFoundError(
                f"Dataset file not found: {file_path}"
            )

    print("Starting multimodal tuberculosis detection training...")

    # Train and evaluate the complete multimodal model
    train_multimodal_model(
        train_csv=str(TRAIN_CSV),
        validation_csv=str(VALIDATION_CSV),
        test_csv=str(TEST_CSV),
        image_root=str(IMAGE_ROOT),
        output_dir=str(ARTIFACT_DIR),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        weights="imagenet",
    )

    print("\nMultimodal training and evaluation completed.")
    print("Model and evaluation outputs:", ARTIFACT_DIR.resolve())
    print(
        "Note: Results from this run are not automatically "
        "the 96% accuracy reported in the research paper."
    )


if __name__ == "__main__":
    main()
