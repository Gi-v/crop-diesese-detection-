"""Shared evaluation code, used for the baseline AND the CNNs so the comparison is fair.

Metrics promised in the proposal: accuracy, macro F1, per-class precision/recall,
confusion matrix, top-3 accuracy, and a check that confidence matches correctness (ECE).
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support


def top_k_accuracy(y_true: np.ndarray, proba: np.ndarray, k: int = 3) -> float:
    topk = np.argsort(proba, axis=1)[:, -k:]
    return float(np.mean([t in row for t, row in zip(y_true, topk)]))


def expected_calibration_error(y_true: np.ndarray, proba: np.ndarray, bins: int = 10) -> float:
    """Average gap between confidence and accuracy over confidence bins (0 = perfectly calibrated)."""
    conf = proba.max(axis=1)
    correct = (proba.argmax(axis=1) == y_true).astype(float)
    edges = np.linspace(0, 1, bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (conf > lo) & (conf <= hi)
        if mask.any():
            ece += mask.mean() * abs(correct[mask].mean() - conf[mask].mean())
    return float(ece)


def compute_metrics(y_true, y_pred, labels: list[str], proba: np.ndarray | None = None) -> dict:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    idx = list(range(len(labels)))
    p, r, f, support = precision_recall_fscore_support(y_true, y_pred, labels=idx, zero_division=0)
    out = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=idx, average="macro", zero_division=0)),
        "per_class": {labels[i]: {"precision": float(p[i]), "recall": float(r[i]),
                                  "f1": float(f[i]), "support": int(support[i])} for i in idx},
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=idx).tolist(),
    }
    if proba is not None:
        out["top3_accuracy"] = top_k_accuracy(y_true, np.asarray(proba), 3)
        out["ece"] = expected_calibration_error(y_true, np.asarray(proba))
    return out
