"""Baselines for comparison with the CNN (same splits, same metrics).

  1. Majority-class guess          (floor)
  2. HSV colour histogram + Random Forest   (simple non-deep-learning model)

Usage:  python -m src.baseline.train_baseline --data data/processed
Writes results/baseline_metrics.json, results/baseline_confusion_matrix.png, models/baseline_rf.joblib
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier

from src import config
from src.baseline.features import color_histogram
from src.data.prepare import is_image, load_image
from src.evaluation.metrics import compute_metrics


def load_split(data_dir: Path, split: str, labels: list[str]):
    X, y = [], []
    for ci, cls in enumerate(labels):
        for p in sorted((data_dir / split / cls).glob("*")):
            if is_image(p):
                X.append(color_histogram(load_image(p)))
                y.append(ci)
    return np.array(X), np.array(y)


def plot_confusion(cm, labels, path: Path, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 8))
    ax.imshow(np.array(cm), cmap="Blues")
    ax.set_xticks(range(len(labels)), labels, rotation=90, fontsize=7)
    ax.set_yticks(range(len(labels)), labels, fontsize=7)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(title)
    fig.tight_layout(); path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150); plt.close(fig)


def run(data_dir: Path, results_dir: Path, models_dir: Path, seed: int = config.SEED) -> dict:
    labels = sorted(d.name for d in (data_dir / "train").iterdir() if d.is_dir())
    Xtr, ytr = load_split(data_dir, "train", labels)
    Xva, yva = load_split(data_dir, "val", labels)
    Xte, yte = load_split(data_dir, "test", labels)

    majority = DummyClassifier(strategy="most_frequent").fit(Xtr, ytr)
    rf = RandomForestClassifier(n_estimators=300, class_weight="balanced", n_jobs=-1,
                                random_state=seed).fit(Xtr, ytr)

    def evaluate(model, X, y):
        proba = np.zeros((len(X), len(labels)))
        proba[:, model.classes_] = model.predict_proba(X)
        return compute_metrics(y, proba.argmax(1), labels, proba)

    results = {"labels": labels,
               "majority_class": {"val": evaluate(majority, Xva, yva), "test": evaluate(majority, Xte, yte)},
               "colour_hist_random_forest": {"val": evaluate(rf, Xva, yva), "test": evaluate(rf, Xte, yte)}}
    results_dir.mkdir(parents=True, exist_ok=True); models_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "baseline_metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    plot_confusion(results["colour_hist_random_forest"]["test"]["confusion_matrix"], labels,
                   results_dir / "baseline_confusion_matrix.png", "Baseline (colour hist + RF) - test")
    joblib.dump(rf, models_dir / "baseline_rf.joblib")
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default=str(config.PROCESSED_DIR))
    a = ap.parse_args()
    r = run(Path(a.data), config.RESULTS_DIR, config.MODELS_DIR)
    for name in ("majority_class", "colour_hist_random_forest"):
        t = r[name]["test"]
        print(f"{name:28s} test acc={t['accuracy']:.3f}  macro-F1={t['macro_f1']:.3f}  top3={t['top3_accuracy']:.3f}")


if __name__ == "__main__":
    main()
