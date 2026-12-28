
import tensorflow as tf
from tensorflow.keras import layers, Model


def build_multimodal_fusion_model(
    image_feature_dim=2304,
    clinical_feature_dim=64,
    gnn_feature_dim=64
):

    image_input = layers.Input(
        shape=(image_feature_dim,),
        name="image_features"
    )

    transformer_input = layers.Input(
        shape=(clinical_feature_dim,),
        name="transformer_features"
    )

    gnn_input = layers.Input(
        shape=(gnn_feature_dim,),
        name="gnn_features"
    )

    # Project all modalities into the same dimension.
    image = layers.Dense(128, activation="relu")(image_input)
    clinical = layers.Dense(128, activation="relu")(
        transformer_input
    )
    graph = layers.Dense(128, activation="relu")(gnn_input)

    # Create three modality tokens.
    x = layers.Concatenate(axis=1)([
        layers.Reshape((1, 128))(image),
        layers.Reshape((1, 128))(clinical),
        layers.Reshape((1, 128))(graph)
    ])

    # Attention across the three modalities.
    attention = layers.MultiHeadAttention(
        num_heads=4,
        key_dim=32
    )(x, x)

    x = layers.Add()([x, attention])
    x = layers.LayerNormalization()(x)

    # Combine attended modality information.
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.3)(x)

    output = layers.Dense(
        1,
        activation="sigmoid",
        name="tb_probability"
    )(x)

    model = Model(
        inputs=[
            image_input,
            transformer_input,
            gnn_input
        ],
        outputs=output,
        name="multimodal_tb_fusion"
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )

    return model
