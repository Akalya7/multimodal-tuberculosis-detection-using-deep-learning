
from pathlib import Path
import tensorflow as tf

from src.multimodal import build_full_multimodal_model
from src.multimodal_data import load_multimodal_dataset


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

    # Load separate datasets.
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

    # Build complete multimodal model.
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

    # Train.
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        callbacks=callbacks
    )

    # Load the best checkpoint.
    model = tf.keras.models.load_model(model_path)

    # Evaluate only on the independent test dataset.
    test_results = model.evaluate(
        test_ds,
        return_dict=True,
        verbose=1
    )

    print("\nIndependent test results:")
    for metric, value in test_results.items():
        print(f"{metric}: {value:.4f}")

    return model, history, test_results
