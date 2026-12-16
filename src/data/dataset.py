"""Shared dataset access for the CNN (Mudassar) and evaluation. Same splits and class order for everyone.

    names = class_names(config.PROCESSED_DIR)                       # sorted folder names = label index order
    paths, labels = list_split(config.PROCESSED_DIR, "train", names)
    weights = class_weights(labels, len(names))                      # pass to model.fit(class_weight=weights)
    ds = make_tf_dataset(config.PROCESSED_DIR, "train", names, training=True)   # needs TensorFlow (Colab)
    fp, fy = list_field(names); field_ds = make_tf_dataset_from_paths(fp, fy)   # real field photos, TEST ONLY

Images are already 224x224 JPEGs. The tf dataset yields float32 RGB in [0, 1]. The model builders in src/models rescale to
[-1, 1] themselves for MobileNetV2. Augmentation only when training=True.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from src import config
from src.data.prepare import is_image


def class_names(data_dir: Path = config.PROCESSED_DIR) -> list[str]:
    """Label index = position in this sorted list. Keep this order everywhere (model, kb, app)."""
    return sorted(d.name for d in (Path(data_dir) / "train").iterdir() if d.is_dir())


def list_images(root: Path, names: list[str]) -> tuple[list[Path], np.ndarray]:
    """All images under root/<class>/ for the given class names -> (paths, integer labels)."""
    paths, labels = [], []
    for i, cls in enumerate(names):
        d = Path(root) / cls
        if d.is_dir():
            for p in sorted(d.iterdir()):
                if p.is_file() and is_image(p):
                    paths.append(p)
                    labels.append(i)
    return paths, np.array(labels, dtype=np.int64)


def list_split(data_dir: Path, split: str, names: list[str]) -> tuple[list[Path], np.ndarray]:
    return list_images(Path(data_dir) / split, names)


def list_field(names: list[str], field_dir: Path = config.FIELD_DIR) -> tuple[list[Path], np.ndarray]:
    """Real field photos (PlantDoc / own). Test only."""
    return list_images(field_dir, names)


def class_weights(labels: np.ndarray, n_classes: int) -> dict[int, float]:
    """'Balanced' weights n / (k * count_c): rare classes (e.g. Potato healthy) count more in the loss."""
    counts = np.bincount(labels, minlength=n_classes).astype(float)
    n = counts.sum()
    return {i: float(n / (n_classes * c)) if c > 0 else 0.0 for i, c in enumerate(counts)}


def make_tf_dataset_from_paths(paths, labels, batch_size: int = 32, training: bool = False,
                               seed: int = config.SEED, img_size: int = config.IMG_SIZE):
    """tf.data pipeline (lazy TensorFlow import). Shuffles + augments (flip/rotate/brightness) only if training."""
    import tensorflow as tf

    ds = tf.data.Dataset.from_tensor_slices(([str(p) for p in paths], np.asarray(labels, dtype=np.int64)))
    if training:
        ds = ds.shuffle(len(paths), seed=seed, reshuffle_each_iteration=True)

    def load(path, y):
        img = tf.io.decode_jpeg(tf.io.read_file(path), channels=3)
        img = tf.image.resize(img, (img_size, img_size))
        return tf.cast(img, tf.float32) / 255.0, y

    ds = ds.map(load, num_parallel_calls=tf.data.AUTOTUNE).batch(batch_size)
    if training:
        aug = tf.keras.Sequential([
            tf.keras.layers.RandomFlip("horizontal_and_vertical"),
            tf.keras.layers.RandomRotation(25 / 360),
            tf.keras.layers.RandomBrightness(0.25, value_range=(0.0, 1.0)),
        ])
        ds = ds.map(lambda x, y: (aug(x, training=True), y), num_parallel_calls=tf.data.AUTOTUNE)
    return ds.prefetch(tf.data.AUTOTUNE)


def make_tf_dataset(data_dir: Path, split: str, names: list[str], batch_size: int = 32,
                    training: bool = False, seed: int = config.SEED):
    paths, labels = list_split(data_dir, split, names)
    return make_tf_dataset_from_paths(paths, labels, batch_size, training, seed)
