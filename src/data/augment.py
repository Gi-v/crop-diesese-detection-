"""Augmentation for TRAINING images only (flip, rotate, brightness), as promised in the proposal.

Works on float32 RGB arrays in [0, 1] (the output of prepare.load_image).
Never apply to validation or test data.
"""
from __future__ import annotations

import cv2
import numpy as np


def augment(img: np.ndarray, rng: np.random.Generator, max_rotation: float = 25.0,
            brightness: float = 0.25) -> np.ndarray:
    out = img
    if rng.random() < 0.5:
        out = out[:, ::-1]                                   # horizontal flip
    if rng.random() < 0.5:
        out = out[::-1, :]                                   # vertical flip (leaves have no "up")
    angle = rng.uniform(-max_rotation, max_rotation)
    h, w = out.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    out = cv2.warpAffine(np.ascontiguousarray(out), m, (w, h), borderMode=cv2.BORDER_REFLECT)
    out = out * rng.uniform(1 - brightness, 1 + brightness)  # brightness change
    return np.clip(out, 0.0, 1.0).astype(np.float32)
