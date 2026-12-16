"""The contract between the MODEL (Mudassar) and the APP (Anas), so both can work in parallel.

Model side: implement `Predictor.predict` (and `gradcam`) around the trained Keras model.
App side: only use this interface. Until the real CNN exists, `DummyPredictor` returns plausible fake output
so the Streamlit screens, knowledge-base lookup and low-confidence warning can be built and tested now.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from src import config


@dataclass(frozen=True)
class Prediction:
    class_name: str       # exactly a folder name from config.CLASSES, e.g. "Tomato___Early_blight"
    confidence: float     # softmax probability, 0..1

    @property
    def crop(self) -> str:
        return self.class_name.split("___")[0].replace("_", " ")

    @property
    def condition(self) -> str:
        return self.class_name.split("___")[1].replace("_", " ")

    @property
    def is_healthy(self) -> bool:
        return self.condition.lower() == "healthy"


class Predictor(Protocol):
    def predict(self, image_rgb01: np.ndarray, top_k: int = 3) -> list[Prediction]:
        """image_rgb01: float32 (224, 224, 3) in [0,1] (use src.data.prepare.load_image). Highest confidence first."""

    def gradcam(self, image_rgb01: np.ndarray) -> np.ndarray:
        """Heatmap (224, 224) float in [0,1] for the top prediction, to overlay on the image."""


def is_low_confidence(preds: list[Prediction], threshold: float = config.LOW_CONFIDENCE) -> bool:
    """True -> the app must show the 'low confidence / not clear / consult an expert' warning."""
    return (not preds) or preds[0].confidence < threshold


class DummyPredictor:
    """Fake predictor for app development: deterministic, based on the image mean. NOT a real model."""

    def __init__(self, classes: list[str] | None = None):
        self.classes = classes or list(config.CLASSES)

    def predict(self, image_rgb01: np.ndarray, top_k: int = 3) -> list[Prediction]:
        rng = np.random.default_rng(int(float(np.mean(image_rgb01)) * 1e6) % (2 ** 32))
        p = rng.dirichlet(np.ones(len(self.classes)) * 0.3)
        order = np.argsort(p)[::-1][:top_k]
        return [Prediction(self.classes[i], float(p[i])) for i in order]

    def gradcam(self, image_rgb01: np.ndarray) -> np.ndarray:
        h, w = image_rgb01.shape[:2]
        yy, xx = np.mgrid[0:h, 0:w]
        return np.exp(-(((yy - h / 2) / (h / 4)) ** 2 + ((xx - w / 2) / (w / 4)) ** 2)).astype(np.float32)
