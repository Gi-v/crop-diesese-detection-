"""STARTER training script (Mudassar owns and may change this).

    python -m src.models.train --model small     --epochs 25 --name small_cnn
    python -m src.models.train --model mobilenet --epochs 10 --finetune-epochs 10 --name mobilenet

Trains on data/processed train, early-stops on VALIDATION loss (never on test/field), saves models/<name>.keras
and results/<name>_history.json. Then run:  python -m src.models.evaluate --name <name>
Use a GPU (Colab). Class weights handle the small classes (Potato healthy).
"""
from __future__ import annotations

import argparse
import json

from src import config
from src.data import dataset


def fit(model, train_ds, val_ds, class_weight, epochs: int, lr: float, ckpt_path, patience: int = 5):
    import tensorflow as tf

    model.compile(optimizer=tf.keras.optimizers.Adam(lr), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    cbs = [tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=patience, restore_best_weights=True),
           tf.keras.callbacks.ModelCheckpoint(str(ckpt_path), monitor="val_loss", save_best_only=True)]
    h = model.fit(train_ds, validation_data=val_ds, epochs=epochs, class_weight=class_weight, callbacks=cbs, verbose=2)
    return {k: [float(v) for v in vals] for k, vals in h.history.items()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=["small", "mobilenet"], required=True)
    ap.add_argument("--name", default=None)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--finetune-epochs", type=int, default=0, help="mobilenet only: extra epochs with top layers unfrozen")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--unweighted", action="store_true")
    ap.add_argument("--seed", type=int, default=config.SEED, help="random seed (weights init, shuffling, augmentation)")
    a = ap.parse_args()
    name = a.name or a.model

    import tensorflow as tf
    tf.keras.utils.set_random_seed(a.seed)

    names = dataset.class_names()
    train_ds = dataset.make_tf_dataset(config.PROCESSED_DIR, "train", names, a.batch_size, training=True, seed=a.seed)
    val_ds = dataset.make_tf_dataset(config.PROCESSED_DIR, "val", names, a.batch_size)
    _, y = dataset.list_split(config.PROCESSED_DIR, "train", names)
    cw = None if a.unweighted else dataset.class_weights(y, len(names))
    config.MODELS_DIR.mkdir(exist_ok=True)
    config.RESULTS_DIR.mkdir(exist_ok=True)
    ckpt = config.MODELS_DIR / f"{name}.keras"

    if a.model == "small":
        from src.models.cnn_small import build_small_cnn
        model = build_small_cnn(len(names))
        hist = {"stage1": fit(model, train_ds, val_ds, cw, a.epochs, a.lr, ckpt)}
    else:
        from src.models.mobilenet import build_mobilenet, unfreeze_top
        model = build_mobilenet(len(names))
        hist = {"stage1_head": fit(model, train_ds, val_ds, cw, a.epochs, a.lr, ckpt)}
        if a.finetune_epochs:
            unfreeze_top(model, 30)
            hist["stage2_finetune"] = fit(model, train_ds, val_ds, cw, a.finetune_epochs, 1e-5, ckpt)
    model.save(ckpt)
    (config.RESULTS_DIR / f"{name}_history.json").write_text(json.dumps(hist, indent=2), encoding="utf-8")
    print("saved", ckpt)


if __name__ == "__main__":
    main()
