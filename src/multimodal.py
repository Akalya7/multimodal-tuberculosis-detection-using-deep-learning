
import tensorflow as tf
from tensorflow.keras import layers, Model

from src.transformer import build_clinical_transformer
from src.gnn import build_clinical_gnn
from src.fusion import build_multimodal_fusion_model


@tf.keras.utils.register_keras_serializable(package="TB")
def densenet_preprocess_input(images):
    return tf.keras.applications.densenet.preprocess_input(images)


@tf.keras.utils.register_keras_serializable(package="TB")
def mobilenet_preprocess_input(images):
    return tf.keras.applications.mobilenet_v2.preprocess_input(images)


def build_image_feature_extractor(
    image_size=(224, 224),
    weights="imagenet"
):
    image_input = layers.Input(
        shape=(*image_size, 3),
        name="xray_image"
    )

    # DenseNet121 branch
    dense_input = layers.Lambda(
        densenet_preprocess_input,
        name="densenet_preprocessing"
    )(image_input)

    dense_base = tf.keras.applications.DenseNet121(
        include_top=False,
        weights=weights,
        input_shape=(*image_size, 3)
    )
    dense_base.trainable = False

    dense_features = dense_base(dense_input, training=False)
    dense_features = layers.GlobalAveragePooling2D()(dense_features)

    # MobileNetV2 branch
    mobile_input = layers.Lambda(
        mobilenet_preprocess_input,
        name="mobilenet_preprocessing"
    )(image_input)

    mobile_base = tf.keras.applications.MobileNetV2(
        include_top=False,
        weights=weights,
        input_shape=(*image_size, 3)
    )
    mobile_base.trainable = False

    mobile_features = mobile_base(mobile_input, training=False)
    mobile_features = layers.GlobalAveragePooling2D()(mobile_features)

    # Combine image features
    combined = layers.Concatenate(name="combined_image_features")([
        dense_features,
        mobile_features
    ])

    return Model(
        image_input,
        combined,
        name="image_feature_extractor"
    )


def build_full_multimodal_model(
    image_size=(224, 224),
    weights="imagenet"
):
    image_input = layers.Input(
        shape=(*image_size, 3),
        name="xray_input"
    )

    clinical_input = layers.Input(
        shape=(9,),
        name="clinical_input"
    )

    # Image feature extraction
    image_encoder = build_image_feature_extractor(
        image_size=image_size,
        weights=weights
    )
    image_features = image_encoder(image_input)

    # Clinical feature extraction
    transformer = build_clinical_transformer()
    gnn = build_clinical_gnn()

    transformer_features = transformer(clinical_input)
    gnn_features = gnn(clinical_input)

    # Multimodal fusion
    fusion = build_multimodal_fusion_model()

    output = fusion([
        image_features,
        transformer_features,
        gnn_features
    ])

    model = Model(
        inputs=[image_input, clinical_input],
        outputs=output,
        name="complete_multimodal_tb_model"
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )

    return model
