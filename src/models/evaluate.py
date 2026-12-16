"""Evaluate a trained Keras model on the PlantVillage TEST split and on the real FIELD photos, with the SAME metrics code
as the baseline (src.evaluation.metrics), so the comparison in the report is fair.

    python -m src.models.evaluate --name small_cnn
Writes results/<name>_metrics.json, results/<name>_field_metrics.json and confusion-matrix PNGs.
Never tune hyper-parameters on these sets: choose models on validation only.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

from src import config
from src.baseline.train_baseline import plot_confusion
from src.data import dataset
from src.evaluation.metrics import compute_metrics


def predict_proba(model, ds) -> np.ndarray:
    return model.predict(ds, verbose=0)


def evaluate_split(model, paths, labels, names, batch_size: int = 32) -> dict:
    ds = dataset.make_tf_dataset_from_paths(paths, labels, batch_size)
    proba = predict_proba(model, ds)
    m = compute_metrics(labels, proba.argmax(1), names, proba)
    present = sorted(set(labels.tolist()))
    m["macro_f1_present_classes"] = float(f1_score(labels, proba.argmax(1), labels=present, average="macro", zero_division=0))
    m["n_images"] = int(len(labels))
    return m


def run(model_path: Path, name: str, results_dir: Path = config.RESULTS_DIR) -> dict:
    import tensorflow as tf

    model = tf.keras.models.load_model(str(model_path), compile=False)
    names = dataset.class_names()
    out = {}
    for tag, (paths, labels) in {"": dataset.list_split(config.PROCESSED_DIR, "test", names),
                                 "_field": dataset.list_field(names)}.items():
        if len(paths) == 0:
            continue
        m = evaluate_split(model, paths, labels, names)
        out[tag or "test"] = m
        (results_dir / f"{name}{tag}_metrics.json").write_text(json.dumps(m, indent=2), encoding="utf-8")
        plot_confusion(m["confusion_matrix"], names, results_dir / f"{name}{tag}_confusion_matrix.png",
                       f"{name} - {'field photos' if tag else 'PlantVillage test'}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--model-path", default=None)
    a = ap.parse_args()
    res = run(Path(a.model_path or config.MODELS_DIR / f"{a.name}.keras"), a.name)
    for k, m in res.items():
        print(f"{a.name:14s} {k:6s} n={m['n_images']}  acc={m['accuracy']:.3f}  macro-F1={m['macro_f1_present_classes']:.3f}  "
              f"top3={m['top3_accuracy']:.3f}  ECE={m['ece']:.3f}")


if __name__ == "__main__":
    main()
