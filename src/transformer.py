
import tensorflow as tf
from tensorflow.keras import layers, Model


def build_clinical_transformer(
    num_features=9,
    embed_dim=32,
    num_heads=4,
    ff_dim=64,
    output_dim=64
):

    inputs = layers.Input(
        shape=(num_features,),
        name="clinical_input"
    )

    # Convert each clinical feature into a token.
    x = layers.Reshape((num_features, 1))(inputs)
    x = layers.Dense(embed_dim, activation="relu")(x)

    # Transformer attention block.
    attention = layers.MultiHeadAttention(
        num_heads=num_heads,
        key_dim=embed_dim // num_heads
    )(x, x)

    x = layers.Add()([x, attention])
    x = layers.LayerNormalization()(x)

    # Feed-forward network.
    ff = layers.Dense(ff_dim, activation="relu")(x)
    ff = layers.Dense(embed_dim)(ff)

    x = layers.Add()([x, ff])
    x = layers.LayerNormalization()(x)

    # Convert feature tokens into one clinical representation.
    x = layers.GlobalAveragePooling1D()(x)
    outputs = layers.Dense(
        output_dim,
        activation="relu",
        name="clinical_transformer_features"
    )(x)

    return Model(
        inputs,
        outputs,
        name="clinical_transformer"
    )
