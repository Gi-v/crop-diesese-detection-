"""App logic WITHOUT any Streamlit code, so it can be unit-tested (Anas owns and extends this)."""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from src import config, kb as kbmod
from src.data.prepare import load_image  # noqa: F401  (re-exported for the UI)
from src.models.interface import Prediction, Predictor, is_low_confidence

DISCLAIMER = ("This tool only gives guidance. For serious outbreaks or before using any chemical treatment, "
              "confirm with an agricultural expert.")
LOW_CONFIDENCE_MESSAGE = ("The model is not confident about this photo. It may be blurry, too far away, or not a leaf of a supported crop. "
                          "Please retake the photo (see the tips) or consult an agricultural expert.")
PHOTO_TIPS = ["Photograph ONE leaf, filling most of the frame.", "Use daylight; avoid strong shadows and flash glare.",
              "Hold the camera steady so the spots are sharp.", "Include both healthy and affected parts of the leaf."]


@dataclass
class Result:
    predictions: list[Prediction]
    low_confidence: bool
    advice: dict | None                  # knowledge-base entry for the top prediction (None if low confidence)
    heatmap: np.ndarray | None = None
    notes: list[str] = field(default_factory=list)


def decode_upload(data: bytes, size: int = config.IMG_SIZE) -> np.ndarray | None:
    """Bytes of an uploaded image -> float32 RGB (size, size, 3) in [0,1]; None if it is not a readable image."""
    if not data or len(data) > 12 * 1024 * 1024:
        return None
    arr = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if arr is None:
        return None
    arr = cv2.resize(arr, (size, size), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(arr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0


def analyze(img01: np.ndarray, predictor: Predictor, kb: dict, with_heatmap: bool = True) -> Result:
    preds = predictor.predict(img01, top_k=3)
    low = is_low_confidence(preds, getattr(predictor, "threshold", config.LOW_CONFIDENCE))
    advice = None if low else kbmod.lookup(kb, preds[0].class_name)
    notes = [LOW_CONFIDENCE_MESSAGE] if low else []
    if not low and advice is None:
        notes.append(f"No advice is available yet for {preds[0].class_name}.")
    heat = predictor.gradcam(img01) if with_heatmap and preds else None
    return Result(preds, low, advice, heat, notes)


def overlay_heatmap(img01: np.ndarray, heat: np.ndarray, alpha: float = 0.4) -> np.ndarray:
    """Blend a [0,1] heatmap (jet colormap) over the image. Returns float32 RGB in [0,1]."""
    cm = cv2.applyColorMap((np.clip(heat, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_JET)
    cm = cv2.cvtColor(cm, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return np.clip((1 - alpha) * img01 + alpha * cm, 0, 1).astype(np.float32)
