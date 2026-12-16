import cv2
import numpy as np

from src import config
from src.data import field


def test_plantdoc_mapping_targets_are_valid_classes():
    assert set(field.PLANTDOC_TO_CLASS.values()) <= set(config.CLASSES)


def test_build_field_set_maps_folders_dedupes_and_resizes(tmp_path):
    rng = np.random.default_rng(0)
    raw = tmp_path / "plantdoc"
    for split in ("train", "test"):
        d = raw / split / "Tomato leaf late blight"
        d.mkdir(parents=True)
        for i in range(2):
            cv2.imwrite(str(d / f"{split}{i}.jpg"), rng.integers(0, 255, (80, 60, 3), dtype=np.uint8))
    other = raw / "train" / "Apple leaf"
    other.mkdir(parents=True)
    cv2.imwrite(str(other / "a.jpg"), rng.integers(0, 255, (80, 60, 3), dtype=np.uint8))
    # exact duplicate of an existing file
    (raw / "test" / "Tomato leaf late blight" / "dup.jpg").write_bytes((raw / "train" / "Tomato leaf late blight" / "train0.jpg").read_bytes())

    out = tmp_path / "field"
    notes = field.build_field_set(raw, out)
    assert notes["per_class"]["Tomato___Late_blight"]["used"] == 4
    assert notes["per_class"]["Tomato___Late_blight"]["duplicate"] == 1
    assert notes["unmapped_plantdoc_folders"] == {"Apple leaf": 1}
    img = cv2.imread(str(next((out / "Tomato___Late_blight").glob("*.jpg"))))
    assert img.shape == (224, 224, 3)
