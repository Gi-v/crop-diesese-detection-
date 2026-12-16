"""Grad-CAM heatmaps (Selvaraju et al., 2017): which image regions pushed the model towards its prediction.

    heat = gradcam(model, img01)                 # (H, W) float in [0, 1] for the top-1 class
    heat = gradcam(model, img01, class_index=3)  # for a chosen class
Works with the flat models from cnn_small.py / mobilenet.py (last conv layers "last_conv" / "out_relu").
"""
from __future__ import annotations

import numpy as np

_CANDIDATES = ("last_conv", "out_relu")


def _find_conv_layer(model, layer_name: str | None):
    if layer_name:
        return model.get_layer(layer_name)
    for name in _CANDIDATES:
        try:
            return model.get_layer(name)
        except ValueError:
            pass
    for layer in reversed(model.layers):                       # fallback: last layer with a 4-D (spatial) output
        shape = getattr(layer, "output", None)
        if shape is not None and len(getattr(shape, "shape", ())) == 4:
            return layer
    raise ValueError("No convolutional layer found; pass layer_name=")


def gradcam(model, img01: np.ndarray, class_index: int | None = None, layer_name: str | None = None) -> np.ndarray:
    import tensorflow as tf

    layer = _find_conv_layer(model, layer_name)
    grad_model = tf.keras.Model(model.inputs, [layer.output, model.output])
    x = tf.convert_to_tensor(img01[None, ...], dtype=tf.float32)
    with tf.GradientTape() as tape:
        conv, preds = grad_model(x, training=False)
        idx = int(tf.argmax(preds[0])) if class_index is None else class_index
        score = preds[:, idx]
    grads = tape.gradient(score, conv)
    weights = tf.reduce_mean(grads, axis=(0, 1, 2))
    cam = tf.nn.relu(tf.reduce_sum(conv[0] * weights, axis=-1)).numpy()
    h, w = img01.shape[:2]
    cam = tf.image.resize(cam[..., None], (h, w)).numpy()[..., 0]
    cam = cam - cam.min()
    return (cam / cam.max() if cam.max() > 0 else cam).astype(np.float32)
