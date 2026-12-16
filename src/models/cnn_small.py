"""STARTER (Mudassar owns and may change this): small CNN trained from scratch.

Input: float32 (H, W, 3) in [0, 1]  ->  output: softmax over n_classes.
Four Conv-BatchNorm-ReLU-MaxPool blocks, global average pooling, dropout, dense softmax.
The last convolution's activation is named "last_conv" (used by Grad-CAM).
"""
from __future__ import annotations

from src import config


def build_small_cnn(n_classes: int, input_shape=(config.IMG_SIZE, config.IMG_SIZE, 3),
                    filters=(32, 64, 128, 128), dropout: float = 0.4):
    import tensorflow as tf
    L = tf.keras.layers

    inputs = tf.keras.Input(shape=input_shape)
    x = inputs
    for i, f in enumerate(filters):
        x = L.Conv2D(f, 3, padding="same", use_bias=False)(x)
        x = L.BatchNormalization()(x)
        x = L.Activation("relu", name="last_conv" if i == len(filters) - 1 else None)(x)
        x = L.MaxPooling2D()(x) if i < len(filters) - 1 else x
    x = L.GlobalAveragePooling2D()(x)
    x = L.Dropout(dropout)(x)
    outputs = L.Dense(n_classes, activation="softmax")(x)
    return tf.keras.Model(inputs, outputs, name="small_cnn")
