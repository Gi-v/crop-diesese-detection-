"""Smoke tests for the model starters. Skipped where TensorFlow is not installed (CI / Python 3.14)."""
import numpy as np
import pytest

tf = pytest.importorskip("tensorflow")

from src.models import cnn_small, gradcam, mobilenet  # noqa: E402
from src.models.interface import Prediction  # noqa: E402
from src.models.predictor import KerasPredictor  # noqa: E402

SHAPE = (96, 96, 3)
NAMES = [f"C{i}___x" for i in range(5)]


def test_small_cnn_builds_and_gradcam_works():
    m = cnn_small.build_small_cnn(5, SHAPE, filters=(8, 8))
    img = np.random.default_rng(0).random(SHAPE).astype(np.float32)
    assert m.output_shape == (None, 5)
    heat = gradcam.gradcam(m, img)
    assert heat.shape == SHAPE[:2] and 0.0 <= heat.min() and heat.max() <= 1.0


def test_mobilenet_builds_flat_and_gradcam_finds_out_relu():
    m = mobilenet.build_mobilenet(5, SHAPE, weights=None)
    assert m.get_layer("out_relu") is not None
    assert not any(l.trainable for l in m.layers if l.name == "Conv_1")      # base frozen
    mobilenet.unfreeze_top(m, 10)
    img = np.random.default_rng(1).random(SHAPE).astype(np.float32)
    assert gradcam.gradcam(m, img).shape == SHAPE[:2]


def test_keras_predictor_roundtrip(tmp_path):
    m = cnn_small.build_small_cnn(5, SHAPE, filters=(8, 8))
    path = tmp_path / "m.keras"
    m.save(path)
    p = KerasPredictor(path, NAMES)
    img = np.random.default_rng(2).random(SHAPE).astype(np.float32)
    preds = p.predict(img)
    assert len(preds) == 3 and all(isinstance(x, Prediction) for x in preds)
    assert preds[0].confidence >= preds[1].confidence >= preds[2].confidence
    assert abs(sum(x.confidence for x in p.predict(img, top_k=5)) - 1.0) < 1e-4
    assert p.gradcam(img).shape == SHAPE[:2]
    with pytest.raises(ValueError):
        KerasPredictor(path, NAMES[:3])
