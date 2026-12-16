from tensorflow.keras import layers, models, regularizers

INPUT_SHAPE = (28, 28, 1)
NUM_CLASSES = 10


def residual_block(x, filters, stride=1, drop_rate=0.0):
    regularizer = regularizers.l2(1e-5)
    shortcut = x

    x = layers.Conv2D(filters, 3, strides=stride, padding="same", use_bias=False,
                       kernel_regularizer=regularizer)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    if drop_rate:
        x = layers.Dropout(drop_rate)(x)

    x = layers.Conv2D(filters, 3, padding="same", use_bias=False,
                       kernel_regularizer=regularizer)(x)
    x = layers.BatchNormalization()(x)

    if stride != 1 or shortcut.shape[-1] != filters:
        shortcut = layers.Conv2D(filters, 1, strides=stride, padding="same", use_bias=False,
                                  kernel_regularizer=regularizer)(shortcut)
        shortcut = layers.BatchNormalization()(shortcut)

    x = layers.Add()([x, shortcut])
    return layers.Activation("relu")(x)


def build_residual_cnn():
    inputs = layers.Input(shape=INPUT_SHAPE)
    x = layers.Conv2D(48, 3, padding="same", use_bias=False,
                       kernel_regularizer=regularizers.l2(1e-5))(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)

    for filters, stride, dropout in [
        (48, 1, 0.10), (48, 1, 0.10),
        (96, 2, 0.15), (96, 1, 0.15),
        (192, 2, 0.20), (192, 1, 0.20),
    ]:
        x = residual_block(x, filters, stride=stride, drop_rate=dropout)

    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.30)(x)
    outputs = layers.Dense(NUM_CLASSES, activation="softmax")(x)

    return models.Model(inputs, outputs, name="Residual_CNN")
