"""Confidence-threshold trade-off for the trust feature (run after the experiment and ood_check).

    python -m src.evaluation.threshold_tradeoff
For thresholds 0.30-0.99 it reports, for the selected model:
  * validation (in-distribution): coverage and accuracy of accepted predictions  -> how the threshold is CHOSEN
  * field photos: coverage and accuracy of accepted predictions                     -> what a farmer would experience
  * out-of-scope (other crops' leaves + non-leaf images): share warned              -> does the warning work?
Writes results/threshold_tradeoff.json and results/threshold_tradeoff.png. The operating threshold is chosen by the
pre-stated rule in config (validation accuracy of accepted predictions >= THRESHOLD_TARGET_ACC); field/out-of-scope numbers are reported, not used.
"""
from __future__ import annotations

import json

import numpy as np

from src import config
from src.data import dataset
from src.data.prepare import is_image, load_image

THRESHOLDS = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.97, 0.99]


def proba_for(model, paths):
    ds = dataset.make_tf_dataset_from_paths(paths, np.zeros(len(paths), np.int64))
    return model.predict(ds, verbose=0)


def table(proba, labels=None):
    conf, pred = proba.max(1), proba.argmax(1)
    rows = []
    for t in THRESHOLDS:
        acc = conf >= t
        row = {"threshold": t, "coverage": float(acc.mean())}
        if labels is not None:
            row["accuracy_of_accepted"] = float((pred[acc] == labels[acc]).mean()) if acc.any() else None
        rows.append(row)
    return rows


def main() -> None:
    import tensorflow as tf
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from src.evaluation.ood_check import OOD_DIR, synthetic

    model = tf.keras.models.load_model(str(config.MODELS_DIR / "best.keras"), compile=False)
    names = sorted(config.CLASSES)
    vp, vy = dataset.list_split(config.PROCESSED_DIR, "val", names)
    fp, fy = dataset.list_field(names)
    op = sorted(p for p in OOD_DIR.rglob("*") if p.is_file() and is_image(p))
    val, field = table(proba_for(model, vp), vy), table(proba_for(model, fp), fy)
    ood_proba = np.concatenate([proba_for(model, op), model.predict(np.stack(synthetic()), verbose=0)])
    ood = [{"threshold": r["threshold"], "warned_share": 1 - r["coverage"]} for r in table(ood_proba)]
    target = config.THRESHOLD_TARGET_ACC
    # the operating threshold is the one the experiment saved (same rule on a finer 0.01 grid); this table uses coarser steps
    chosen = json.loads((config.RESULTS_DIR / "selection.json").read_text())["threshold"]
    out = {"rule": f"smallest threshold whose accepted VALIDATION predictions are >= {target:.0%} accurate", "chosen_threshold": chosen,
           "n": {"validation": len(vp), "field": len(fp), "out_of_scope": int(len(ood_proba))},
           "validation": val, "field": field, "out_of_scope": ood}
    (config.RESULTS_DIR / "threshold_tradeoff.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    fig, ax = plt.subplots(figsize=(7, 4.2))
    ts = THRESHOLDS
    ax.plot(ts, [r["coverage"] for r in field], "o-", label="field photos given advice (coverage)")
    ax.plot(ts, [r["accuracy_of_accepted"] or 0 for r in field], "s-", label="accuracy of that advice (field)")
    ax.plot(ts, [r["warned_share"] for r in ood], "^-", label="out-of-scope images warned")
    if chosen:
        ax.axvline(chosen, c="gray", ls="--", label=f"chosen threshold {chosen}")
    ax.set_xlabel("confidence threshold")
    ax.set_ylim(0, 1.02)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(config.RESULTS_DIR / "threshold_tradeoff.png", dpi=150)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
