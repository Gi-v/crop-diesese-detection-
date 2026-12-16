"""STARTER (Mudassar owns and may change this): MobileNetV2 transfer learning.

Input: float32 (H, W, 3) in [0, 1]. The model rescales to [-1, 1] itself (what MobileNetV2 expects), so callers never do.
The base is built directly into the graph (input_tensor=...), not nested, so Grad-CAM can reach its last conv layer "out_relu".

Two-stage recipe:  1) build_mobilenet(..., freeze_base=True) and train the head;
                   2) unfreeze_top(model, n_layers=30) and fine-tune with a LOW learning rate (e.g. 1e-5).
"""
from __future__ import annotations

from src import config


def build_mobilenet(n_classes: int, input_shape=(config.IMG_SIZE, config.IMG_SIZE, 3),
                    weights: str | None = "imagenet", freeze_base: bool = True, dropout: float = 0.3):
    import tensorflow as tf
    L = tf.keras.layers

    inputs = tf.keras.Input(shape=input_shape)
    x = L.Rescaling(2.0, offset=-1.0, name="to_minus1_1")(inputs)          # [0,1] -> [-1,1]
    base = tf.keras.applications.MobileNetV2(include_top=False, weights=weights, input_tensor=x)
    base.trainable = not freeze_base
    y = L.GlobalAveragePooling2D()(base.output)
    y = L.Dropout(dropout)(y)
    outputs = L.Dense(n_classes, activation="softmax")(y)
    return tf.keras.Model(inputs, outputs, name="mobilenetv2_transfer")


def unfreeze_top(model, n_layers: int = 30) -> None:
    """Make the last n_layers of the MobileNet base trainable (BatchNorm layers stay frozen, which is the safe default)."""
    import tensorflow as tf
    base_layers = [l for l in model.layers if l.name not in ("to_minus1_1",)]
    for l in base_layers[-n_layers:]:
        if not isinstance(l, tf.keras.layers.BatchNormalization):
            l.trainable = True
