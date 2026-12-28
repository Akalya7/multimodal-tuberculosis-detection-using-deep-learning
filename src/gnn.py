
import tensorflow as tf
from tensorflow.keras import layers, Model


def build_clinical_gnn(
    num_features=9,
    hidden_dim=32,
    output_dim=64
):

    inputs = layers.Input(
        shape=(num_features,),
        name="gnn_clinical_input"
    )

    # Each clinical feature becomes a graph node.
    x = layers.Reshape((num_features, 1))(inputs)
    x = layers.Dense(hidden_dim, activation="relu")(x)

    # Fully connected prototype adjacency matrix.
    adjacency = tf.ones(
        (num_features, num_features),
        dtype=tf.float32
    )

    # Normalize connections.
    adjacency = adjacency / tf.reduce_sum(
        adjacency, axis=-1, keepdims=True
    )

    # Aggregate information from connected nodes.
    x = layers.Lambda(
        lambda features: tf.matmul(adjacency, features),
        name="graph_aggregation_1"
    )(x)

    x = layers.Dense(hidden_dim, activation="relu")(x)

    x = layers.Lambda(
        lambda features: tf.matmul(adjacency, features),
        name="graph_aggregation_2"
    )(x)

    x = layers.GlobalAveragePooling1D()(x)

    outputs = layers.Dense(
        output_dim,
        activation="relu",
        name="clinical_gnn_features"
    )(x)

    return Model(
        inputs,
        outputs,
        name="clinical_gnn"
    )
