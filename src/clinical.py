
import numpy as np

CLINICAL_FEATURES = [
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


def prepare_clinical_data(data):
    """
    Prepare clinical information for the TB model.

    Expected feature order:
    age, gender, cough, fever, weight_loss,
    chest_pain, night_sweats, fatigue, breathlessness.

    Binary features must be encoded as 0 or 1.
    Gender encoding must be documented consistently
    with the actual dataset.
    """

    data = np.asarray(data, dtype=np.float32)

    if data.ndim == 1:
        data = data.reshape(1, -1)

    if data.shape[1] != len(CLINICAL_FEATURES):
        raise ValueError(
            f"Expected {len(CLINICAL_FEATURES)} clinical features, "
            f"received {data.shape[1]}."
        )

    if not np.isfinite(data).all():
        raise ValueError("Clinical data contains missing or invalid values.")

    # Scale age to a 0-1 range.
    data[:, 0] = np.clip(data[:, 0], 0, 120) / 120.0

    # Validate binary features.
    binary_features = data[:, 1:]

    if not np.isin(binary_features, [0, 1]).all():
        raise ValueError("Binary clinical features must contain only 0 or 1.")

    return data.astype(np.float32)
