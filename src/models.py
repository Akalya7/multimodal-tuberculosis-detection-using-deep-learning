import tensorflow as tf
from tensorflow.keras import layers, Model


def _build_transfer_model(backbone_builder, preprocess_input, input_shape, name):
    inputs = layers.Input(shape=input_shape, name="xray_image")
    # image_dataset_from_directory returns float pixel values in [0, 255].
    x = layers.Lambda(preprocess_input, name=f"{name}_preprocessing")(inputs)

    base = backbone_builder(
        include_top=False,
        weights="imagenet",
        input_shape=input_shape,
    )
    base.trainable = False
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.30)(x)
    outputs = layers.Dense(1, activation="sigmoid", name="tb_probability")(x)

    model = Model(inputs, outputs, name=name)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
        loss="binary_crossentropy",
        metrics=[
            tf.keras.metrics.BinaryAccuracy(name="accuracy"),
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
        ],
    )
    return model


def build_densenet(image_size=(224, 224)):
    return _build_transfer_model(
        backbone_builder=tf.keras.applications.DenseNet121,
        preprocess_input=tf.keras.applications.densenet.preprocess_input,
        input_shape=(*image_size, 3),
        name="densenet121_tb",
    )


def build_mobilenet(image_size=(224, 224)):
    return _build_transfer_model(
        backbone_builder=tf.keras.applications.MobileNetV2,
        preprocess_input=tf.keras.applications.mobilenet_v2.preprocess_input,
        input_shape=(*image_size, 3),
        name="mobilenetv2_tb",
    )
