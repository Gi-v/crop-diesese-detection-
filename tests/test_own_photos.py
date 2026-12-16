import cv2
import numpy as np

from src.data import field, own_photos


def _img(path, h, w, seed):
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.random.default_rng(seed).integers(0, 255, (h, w, 3), dtype=np.uint8))


def test_own_photos_resized_deduped_and_flow_into_field_set(tmp_path):
    src, dst = tmp_path / "own_photos", tmp_path / "field_own"
    _img(src / "Potato___healthy" / "a.jpg", 2000, 1500, 1)
    _img(src / "Potato___healthy" / "b.jpg", 800, 600, 2)
    (src / "Potato___healthy" / "copy.jpg").write_bytes((src / "Potato___healthy" / "b.jpg").read_bytes())
    _img(src / "Not_a_class" / "x.jpg", 100, 100, 3)
    done = own_photos.process(src, dst)
    assert done == {"Potato___healthy": 2}                                   # duplicate dropped, unknown folder ignored
    big = cv2.imread(str(dst / "Potato___healthy" / "own_0000.jpg"))
    assert max(big.shape[:2]) == 1024

    notes = field.build_field_set(tmp_path / "no_plantdoc", tmp_path / "field", own_dir=dst)
    assert notes["per_class"]["Potato___healthy"]["used"] == 2
    assert notes["own_photos_found"] == {"Potato___healthy": 2}
    out = cv2.imread(str(next((tmp_path / "field" / "Potato___healthy").glob("*.jpg"))))
    assert out.shape == (224, 224, 3)


def test_rebuilding_field_set_keeps_own_photos(tmp_path):
    dst = tmp_path / "field_own"
    _img(dst / "Corn___healthy" / "own_0000.jpg", 300, 300, 4)
    for _ in range(2):                                                       # second run must not lose them
        notes = field.build_field_set(tmp_path / "none", tmp_path / "field", own_dir=dst)
        assert notes["per_class"]["Corn___healthy"]["used"] == 1
