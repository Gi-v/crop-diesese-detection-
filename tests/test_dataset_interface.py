import cv2
import numpy as np

from src import config
from src.data import dataset
from src.models.interface import DummyPredictor, Prediction, is_low_confidence


def _make_processed(tmp_path):
    rng = np.random.default_rng(0)
    for split, n in (("train", 6), ("val", 2), ("test", 2)):
        for cls, k in (("A___x", n), ("B___healthy", n * 2)):
            d = tmp_path / split / cls
            d.mkdir(parents=True)
            for i in range(k):
                cv2.imwrite(str(d / f"{i}.jpg"), rng.integers(0, 255, (224, 224, 3), dtype=np.uint8))
    return tmp_path


def test_class_names_sorted_and_split_listing(tmp_path):
    root = _make_processed(tmp_path)
    names = dataset.class_names(root)
    assert names == ["A___x", "B___healthy"]
    paths, labels = dataset.list_split(root, "train", names)
    assert len(paths) == 18 and np.bincount(labels).tolist() == [6, 12]


def test_class_weights_favour_rare_classes():
    w = dataset.class_weights(np.array([0] * 10 + [1] * 90), 2)
    assert w[0] > w[1] and abs(w[0] * 10 + w[1] * 90 - 100) < 1e-6


def test_prediction_helpers_and_low_confidence():
    p = Prediction("Corn___Gray_leaf_spot", 0.9)
    assert p.crop == "Corn" and p.condition == "Gray leaf spot" and not p.is_healthy
    assert Prediction("Tomato___healthy", 0.5).is_healthy
    assert not is_low_confidence([p]) and is_low_confidence([Prediction("Corn___healthy", config.LOW_CONFIDENCE - 0.01)])
    assert is_low_confidence([])


def test_dummy_predictor_contract():
    img = np.random.default_rng(1).random((224, 224, 3)).astype(np.float32)
    preds = DummyPredictor().predict(img)
    assert len(preds) == 3 and preds[0].confidence >= preds[1].confidence >= preds[2].confidence
    assert all(p.class_name in config.CLASSES for p in preds)
    assert preds == DummyPredictor().predict(img)                      # deterministic
    hm = DummyPredictor().gradcam(img)
    assert hm.shape == (224, 224) and 0 <= hm.min() and hm.max() <= 1
