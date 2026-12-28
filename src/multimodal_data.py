
from pathlib import Path
import pandas as pd
import tensorflow as tf

CLINICAL_COLUMNS = [
    "age",
    "gender",
    "cough",
    "fever",
    "weight_loss",
    "chest_pain",
    "night_sweats",
    "fatigue",
    "breathlessness"
]

REQUIRED_COLUMNS = ["image_path"] + CLINICAL_COLUMNS + ["label"]


def load_multimodal_dataset(
    csv_path,
    image_root=".",
    image_size=(224, 224),
    batch_size=8,
    training=False,
    seed=42
):
    csv_path = Path(csv_path)
    image_root = Path(image_root)

    if not csv_path.exists():
        raise FileNotFoundError(f"CSV not found: {csv_path}")

    df = pd.read_csv(csv_path)

    missing = set(REQUIRED_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Missing CSV columns: {sorted(missing)}")

    if df.empty:
        raise ValueError("Dataset CSV is empty.")

    if df[REQUIRED_COLUMNS].isnull().any().any():
        raise ValueError("Dataset contains missing required values.")

    if not df["label"].isin([0, 1]).all():
        raise ValueError("Labels must be 0 (Normal) or 1 (TB).")

    if not df["gender"].isin([0, 1]).all():
        raise ValueError("Gender must be encoded consistently as 0 or 1.")

    binary_columns = CLINICAL_COLUMNS[1:]

    for column in binary_columns:
        if not df[column].isin([0, 1]).all():
            raise ValueError(
                f"{column} must contain only 0 or 1."
            )

    if not pd.to_numeric(df["age"], errors="coerce").between(0, 120).all():
        raise ValueError("Age must be a numeric value between 0 and 120.")

    image_paths = [
        str((image_root / path).resolve())
        if not Path(path).is_absolute()
        else str(Path(path))
        for path in df["image_path"]
    ]

    for path in image_paths:
        if not Path(path).is_file():
            raise FileNotFoundError(f"Image not found: {path}")

    clinical = df[CLINICAL_COLUMNS].to_numpy(dtype="float32")
    clinical[:, 0] /= 120.0

    labels = df["label"].to_numpy(dtype="float32")

    dataset = tf.data.Dataset.from_tensor_slices(
        (image_paths, clinical, labels)
    )

    def load_image(path, features, label):
        image = tf.io.read_file(path)
        image = tf.io.decode_image(
            image,
            channels=3,
            expand_animations=False
        )
        image.set_shape([None, None, 3])
        image = tf.image.resize(image, image_size)

        # Keep pixel values in [0, 255].
        # The image models perform their own preprocessing.
        return (image, features), label

    dataset = dataset.map(
        load_image,
        num_parallel_calls=tf.data.AUTOTUNE
    )

    if training:
        dataset = dataset.shuffle(
            buffer_size=len(df),
            seed=seed,
            reshuffle_each_iteration=True
        )

    dataset = dataset.batch(batch_size)
    dataset = dataset.prefetch(tf.data.AUTOTUNE)

    return dataset
