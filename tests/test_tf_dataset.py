"""Smoke test for the tf.data pipeline. Skipped automatically where TensorFlow is not installed (e.g. Python 3.14, CI)."""
import cv2
import numpy as np
import pytest

tf = pytest.importorskip("tensorflow")

from src.data import dataset  # noqa: E402


def test_make_tf_dataset_shapes_range_and_train_only_augmentation(tmp_path):
    rng = np.random.default_rng(0)
    for split in ("train", "val"):
        for cls in ("A___x", "B___healthy"):
            d = tmp_path / split / cls
            d.mkdir(parents=True)
            for i in range(4):
                cv2.imwrite(str(d / f"{i}.jpg"), rng.integers(0, 255, (224, 224, 3), dtype=np.uint8))
    names = dataset.class_names(tmp_path)
    tr = dataset.make_tf_dataset(tmp_path, "train", names, batch_size=4, training=True)
    va = dataset.make_tf_dataset(tmp_path, "val", names, batch_size=4, training=False)
    x, y = next(iter(tr))
    assert x.shape == (4, 224, 224, 3) and x.dtype == tf.float32 and y.dtype == tf.int64
    assert 0.0 <= float(tf.reduce_min(x)) and float(tf.reduce_max(x)) <= 1.0
    a, _ = next(iter(va))
    b, _ = next(iter(va))
    assert bool(tf.reduce_all(a == b))                      # no augmentation on validation data
