"""The real Predictor (implements src.models.interface.Predictor) around a saved Keras model.

    p = KerasPredictor("models/best.keras")      # class order defaults to the processed-data folder names
    p.predict(img01)  -> [Prediction("Tomato___Late_blight", 0.93), ...]   (top 3)
    p.gradcam(img01)  -> (H, W) heatmap in [0, 1]
The app (Anas) only needs this class. Class names MUST be the same sorted order used for training (src.data.dataset.class_names);
if data/processed is not present (e.g. on the app machine) the default falls back to the sorted config.CLASSES, which is identical.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from src import config
from src.models.interface import Prediction


class KerasPredictor:
    def __init__(self, model_path: str | Path, class_names: list[str] | None = None):
        import tensorflow as tf

        self.model = tf.keras.models.load_model(str(model_path), compile=False)
        import json
        selection = config.RESULTS_DIR / "selection.json"
        self.threshold = config.LOW_CONFIDENCE
        if Path(model_path).name == "best.keras" and selection.exists():
            self.threshold = json.loads(selection.read_text())["threshold"]
        self.class_names = class_names or sorted(config.CLASSES)
        n_out = self.model.output_shape[-1]
        if n_out != len(self.class_names):
            raise ValueError(f"Model has {n_out} outputs but {len(self.class_names)} class names were given")

    def predict(self, image_rgb01: np.ndarray, top_k: int = 3) -> list[Prediction]:
        proba = self.model.predict(image_rgb01[None, ...].astype(np.float32), verbose=0)[0]
        order = np.argsort(proba)[::-1][:top_k]
        return [Prediction(self.class_names[i], float(proba[i])) for i in order]

    def gradcam(self, image_rgb01: np.ndarray) -> np.ndarray:
        from src.models.gradcam import gradcam
        return gradcam(self.model, image_rgb01.astype(np.float32))
