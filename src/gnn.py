
import tensorflow as tf
from tensorflow.keras import layers, Model


@tf.keras.utils.register_keras_serializable(package="TB")
class GraphAggregation(layers.Layer):

    def __init__(self, num_features, **kwargs):
        super().__init__(**kwargs)

        self.num_features = num_features

    def call(self, inputs):
        adjacency = tf.ones(
            (self.num_features, self.num_features),
            dtype=inputs.dtype
        )

        adjacency = adjacency / tf.reduce_sum(
            adjacency,
            axis=-1,
            keepdims=True
        )

        return tf.matmul(adjacency, inputs)

    def get_config(self):
        config = super().get_config()
        config.update({
            "num_features": self.num_features
        })
        return config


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

    # Aggregate information from connected nodes.
    x = GraphAggregation(
        num_features,
        name="graph_aggregation_1"
    )(x)

    x = layers.Dense(hidden_dim, activation="relu")(x)

    x = GraphAggregation(
        num_features,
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
