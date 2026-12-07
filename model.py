"""Base CNN for the GTSRB traffic sign project (team member B).

Every image is a 32 x 32 RGB picture scaled to [0, 1] by utils.preprocess().
The model returns one probability for each of the 43 German sign classes.

The layer order follows the Keras image classification tutorial, adapted to
the small 32 x 32 images of this dataset.
# Source: https://keras.io/examples/vision/image_classification_from_scratch/
# Source: https://www.tensorflow.org/tutorials/images/cnn
"""

from tensorflow.keras import layers, models, optimizers

IMAGE_SHAPE = (32, 32, 3)
NUM_CLASSES = 43


def build_augmentation() -> models.Sequential:
    """Small random changes, so the model does not memorise single photos."""
    return models.Sequential(
        [
            layers.RandomRotation(0.06, fill_mode="nearest"),
            layers.RandomTranslation(0.08, 0.08, fill_mode="nearest"),
            layers.RandomZoom(0.08, fill_mode="nearest"),
            layers.RandomContrast(0.10),
        ],
        name="augmentation",
    )


def _conv_block(x, filters: int, dropout: float, name: str):
    """Two 3x3 convolutions, then pooling, then dropout."""
    x = layers.Conv2D(filters, 3, padding="same", use_bias=False, name=f"{name}_conv1")(x)
    x = layers.BatchNormalization(name=f"{name}_bn1")(x)
    x = layers.Activation("relu", name=f"{name}_relu1")(x)

    x = layers.Conv2D(filters, 3, padding="same", use_bias=False, name=f"{name}_conv2")(x)
    x = layers.BatchNormalization(name=f"{name}_bn2")(x)
    x = layers.Activation("relu", name=f"{name}_relu2")(x)

    x = layers.MaxPooling2D(pool_size=2, name=f"{name}_pool")(x)
    x = layers.Dropout(dropout, name=f"{name}_drop")(x)
    return x


def build_base_cnn(
    num_classes: int = NUM_CLASSES,
    image_shape: tuple = IMAGE_SHAPE,
    augmentation: bool = True,
    learning_rate: float = 1e-3,
) -> models.Model:
    """Build and compile the base convolutional network.

    Three convolution blocks shrink 32x32 -> 16x16 -> 8x8 -> 4x4, then a
    fully connected head gives the class probabilities.
    """
    inputs = layers.Input(shape=image_shape, name="image")
    x = inputs
    if augmentation:
        x = build_augmentation()(x)

    x = _conv_block(x, 32, 0.25, name="block1")
    x = _conv_block(x, 64, 0.25, name="block2")
    x = _conv_block(x, 128, 0.35, name="block3")

    x = layers.Flatten(name="flatten")(x)
    x = layers.Dense(256, use_bias=False, name="fc1")(x)
    x = layers.BatchNormalization(name="fc1_bn")(x)
    x = layers.Activation("relu", name="fc1_relu")(x)
    x = layers.Dropout(0.5, name="fc1_drop")(x)

    outputs = layers.Dense(num_classes, activation="softmax", name="class_prob")(x)
    model = models.Model(inputs, outputs, name="base_cnn")

    model.compile(
        optimizer=optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


if __name__ == "__main__":
    build_base_cnn().summary()