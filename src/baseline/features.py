"""Hand-crafted features for the NON-deep-learning baseline: HSV colour histograms."""
from __future__ import annotations

import cv2
import numpy as np

BINS = 16
N_FEATURES = 3 * BINS


def color_histogram(img_rgb: np.ndarray, bins: int = BINS) -> np.ndarray:
    """img_rgb: float32 [0,1] (H,W,3). Returns concatenated, normalised H/S/V histograms."""
    hsv = cv2.cvtColor((img_rgb * 255).astype(np.uint8), cv2.COLOR_RGB2HSV)
    ranges = [(0, 180), (0, 256), (0, 256)]
    feats = []
    for ch, rng in enumerate(ranges):
        h, _ = np.histogram(hsv[:, :, ch], bins=bins, range=rng)
        feats.append(h / max(h.sum(), 1))
    return np.concatenate(feats).astype(np.float32)
