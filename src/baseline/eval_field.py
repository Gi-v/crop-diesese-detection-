"""Evaluate a trained baseline on the real FIELD-photo test set (data/field) - never used for training.

Usage:  python -m src.baseline.eval_field
Classes with no field images (Potato healthy, Corn healthy in PlantDoc) are left out of the macro-F1.
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import f1_score

from src import config
from src.baseline.features import color_histogram
from src.data.prepare import is_image, load_image
from src.evaluation.metrics import compute_metrics


def run(field_dir: Path, results_dir: Path, models_dir: Path, labels: list[str]) -> dict:
    X, y = [], []
    for ci, cls in enumerate(labels):
        for p in sorted((field_dir / cls).glob("*")) if (field_dir / cls).is_dir() else []:
            if is_image(p):
                X.append(color_histogram(load_image(p)))
                y.append(ci)
    X, y = np.array(X), np.array(y)
    rf = joblib.load(models_dir / "baseline_rf.joblib")
    proba = np.zeros((len(X), len(labels)))
    proba[:, rf.classes_] = rf.predict_proba(X)
    m = compute_metrics(y, proba.argmax(1), labels, proba)
    present = sorted(set(y.tolist()))
    m["macro_f1_present_classes"] = float(f1_score(y, proba.argmax(1), labels=present, average="macro", zero_division=0))
    m["n_images"] = int(len(y))
    m["classes_present"] = [labels[i] for i in present]
    (results_dir / "baseline_field_metrics.json").write_text(json.dumps(m, indent=2), encoding="utf-8")
    return m


def main() -> None:
    labels = sorted(d.name for d in (config.PROCESSED_DIR / "train").iterdir() if d.is_dir())
    m = run(config.FIELD_DIR, config.RESULTS_DIR, config.MODELS_DIR, labels)
    print(f"field n={m['n_images']}  acc={m['accuracy']:.3f}  macro-F1(present)={m['macro_f1_present_classes']:.3f}  top3={m['top3_accuracy']:.3f}")


if __name__ == "__main__":
    main()
