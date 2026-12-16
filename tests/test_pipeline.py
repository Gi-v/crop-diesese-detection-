"""Unit + integration tests for Phase 1 (data) and the baseline, using tiny synthetic images."""
import json
import shutil

import cv2
import numpy as np
import pytest

from src import config
from src.baseline import train_baseline
from src.baseline.features import N_FEATURES, color_histogram
from src.data import augment, prepare
from src.evaluation import metrics


def _write(path, img):
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), img)


def _fake_leaf(rng, colour, size=64):
    img = np.full((size, size, 3), colour, np.uint8)
    noise = rng.integers(-40, 40, img.shape)
    return np.clip(img + noise, 0, 255).astype(np.uint8)


@pytest.fixture
def raw(tmp_path):
    """Fake raw dataset: 2 real classes (with different colours), 1 unrelated folder."""
    rng = np.random.default_rng(0)
    root = tmp_path / "raw" / "PlantVillage"
    colours = {"Tomato_Early_blight": (30, 90, 160), "Tomato___healthy": (40, 170, 50)}
    for folder, col in colours.items():
        for i in range(20):
            _write(root / folder / f"{i}.jpg", _fake_leaf(rng, col))
    _write(root / "Tomato_healthy" / "blurry.jpg", np.full((64, 64, 3), 128, np.uint8))  # flat = blurry
    shutil.copy(root / "Tomato_Early_blight" / "0.jpg", root / "Tomato_Early_blight" / "dup.jpg")  # duplicate
    _write(root / "Unrelated_folder" / "x.jpg", _fake_leaf(rng, (1, 2, 3)))
    return tmp_path / "raw"


@pytest.fixture
def small_classes(monkeypatch):
    monkeypatch.setattr(config, "CLASSES", ["Tomato___Early_blight", "Tomato___healthy"])


def test_normalize_name_handles_dataset_spellings():
    assert prepare.normalize_name("Corn_(maize)___Common_rust_") == prepare.normalize_name("Corn___Common_rust")
    assert prepare.normalize_name("Pepper,_bell___healthy") == prepare.normalize_name("Pepper_bell___healthy")


def test_all_configured_classes_match_real_plantvillage_folder_names():
    real = ["Tomato___Early_blight", "Tomato___Late_blight", "Tomato___Leaf_Mold", "Tomato___healthy",
            "Potato___Early_blight", "Potato___Late_blight", "Potato___healthy",
            "Corn_(maize)___Common_rust_", "Corn_(maize)___Northern_Leaf_Blight",
            "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot", "Corn_(maize)___healthy",
            "Pepper,_bell___Bacterial_spot", "Pepper,_bell___healthy"]
    lookup = prepare._class_lookup()
    assert sorted(lookup[prepare.normalize_name(r)] for r in real) == sorted(config.CLASSES)


def test_plantdoc_folders_never_enter_training_data(raw, small_classes):
    rng = np.random.default_rng(9)
    _write(raw / "plantdoc" / "train" / "Tomato___healthy" / "field.jpg", _fake_leaf(rng, (40, 170, 50)))
    found = prepare.find_class_dirs(raw)
    assert all("plantdoc" not in str(p.relative_to(raw)).lower() for ps in found.values() for p in ps)
    assert not any(p.name == "field.jpg" for ps in found.values() for p in ps)


def test_find_class_dirs_matches_loosely_and_ignores_others(raw, small_classes):
    found = prepare.find_class_dirs(raw)
    assert set(found) == {"Tomato___Early_blight", "Tomato___healthy"}


def test_blur_score_flat_image_is_low_textured_is_high():
    rng = np.random.default_rng(1)
    assert prepare.blur_score(np.full((64, 64, 3), 128, np.uint8)) < 1
    assert prepare.blur_score(_fake_leaf(rng, (100, 100, 100))) > 50


def test_clean_images_removes_blurry_and_duplicates(raw, small_classes):
    found = prepare.find_class_dirs(raw)
    kept, stats = prepare.clean_images(found["Tomato___Early_blight"], set())
    assert stats["duplicate"] == 1 and stats["kept"] == 20
    kept, stats = prepare.clean_images(found["Tomato___healthy"], set())
    assert stats["blurry"] == 1 and stats["kept"] == 20


def test_blur_threshold_is_relative_to_class_so_soft_classes_are_not_wiped_out():
    sharp = [3000.0] * 50 + [20.0]            # one genuinely flat image in a sharp class
    soft = [400.0] * 50 + [15.0]              # a naturally soft class: 400 is normal, 15 is flat
    assert prepare.blur_threshold(sharp) == pytest.approx(150.0)
    assert 20.0 <= prepare.blur_threshold(soft) < 400.0
    assert sum(s < prepare.blur_threshold(soft) for s in soft) == 1
    assert prepare.blur_threshold([]) == config.BLUR_ABS_FLOOR


def test_split_has_no_leakage_and_is_reproducible():
    items = [f"img{i}" for i in range(100)]
    a = prepare.split_stratified(items, seed=1)
    assert sum(len(v) for v in a.values()) == 100
    assert not (set(a["train"]) & set(a["val"]) | set(a["train"]) & set(a["test"]) | set(a["val"]) & set(a["test"]))
    assert a == prepare.split_stratified(items, seed=1)
    assert (len(a["train"]), len(a["val"]), len(a["test"])) == (70, 15, 15)


def test_group_split_never_divides_a_group():
    groups = [[f"g{g}_{i}" for i in range(size)] for g, size in enumerate([5, 4, 3, 3, 2, 2, 1, 1, 1, 1] * 5)]
    parts = prepare.split_groups(groups, seed=3)
    where = {img: name for name, imgs in parts.items() for img in imgs}
    for g in groups:
        assert len({where[img] for img in g}) == 1            # whole group in one split
    total = sum(len(g) for g in groups)
    assert sum(len(v) for v in parts.values()) == total
    assert abs(len(parts["train"]) - 0.7 * total) <= 5 and abs(len(parts["test"]) - 0.15 * total) <= 5


def test_select_groups_respects_cap_and_keeps_groups_whole():
    groups = [[f"g{g}_{i}" for i in range(3)] for g in range(20)]
    chosen = prepare.select_groups(groups, cap=30, seed=1)
    assert sum(len(g) for g in chosen) <= 30 and all(len(g) == 3 for g in chosen)


def test_near_duplicates_grouped_even_if_rotated_flipped_or_brighter(tmp_path):
    rng = np.random.default_rng(5)
    a = rng.integers(0, 255, (96, 96, 3), dtype=np.uint8)
    a = cv2.GaussianBlur(a, (9, 9), 3)                                    # smooth "leaf-like" image
    b = cv2.GaussianBlur(rng.integers(0, 255, (96, 96, 3), dtype=np.uint8), (9, 9), 3)  # a different leaf
    files = {"a.png": a, "a_rot.png": np.rot90(a).copy(), "a_flip.png": a[:, ::-1].copy(),
             "a_bright.png": np.clip(a.astype(int) + 20, 0, 255).astype(np.uint8), "b.png": b}
    paths = []
    for name, img in files.items():
        _write(tmp_path / name, img)
        paths.append(tmp_path / name)
    groups = prepare.group_near_duplicates(paths)
    sizes = sorted(len(g) for g in groups)
    assert sizes == [1, 4]                                                # 4 views of a, b alone
    assert [p.name for g in groups if len(g) == 1 for p in g] == ["b.png"]


def test_load_image_shape_range_dtype(raw, small_classes):
    p = next((raw / "PlantVillage" / "Tomato___healthy").glob("0.jpg"))
    img = prepare.load_image(p)
    assert img.shape == (224, 224, 3) and img.dtype == np.float32
    assert 0.0 <= img.min() and img.max() <= 1.0


def test_augment_keeps_shape_and_range():
    img = np.random.default_rng(0).random((224, 224, 3)).astype(np.float32)
    out = augment.augment(img, np.random.default_rng(1))
    assert out.shape == img.shape and out.dtype == np.float32
    assert 0.0 <= out.min() and out.max() <= 1.0


def test_prepare_end_to_end_then_baseline(raw, small_classes, tmp_path):
    out = tmp_path / "processed"
    notes = prepare.prepare(raw, out)
    assert notes["totals"]["used"] == 40
    assert (out / "manifest.csv").exists() and (out / "data_notes.json").exists()
    assert json.loads((out / "data_notes.json").read_text())["totals"]["duplicate"] == 1
    for split in ("train", "val", "test"):
        assert any((out / split).rglob("*.jpg"))

    res = train_baseline.run(out, tmp_path / "results", tmp_path / "models")
    rf, maj = res["colour_hist_random_forest"]["test"], res["majority_class"]["test"]
    assert rf["accuracy"] > maj["accuracy"]            # colour features separate the 2 fake classes
    assert (tmp_path / "results" / "baseline_metrics.json").exists()


def test_rerun_removes_stale_files_from_earlier_runs(raw, small_classes, tmp_path):
    out = tmp_path / "processed"
    prepare.prepare(raw, out)
    stale = out / "test" / "Tomato___healthy" / "stale_from_old_run.jpg"
    stale.write_bytes(b"x")
    prepare.prepare(raw, out)
    assert not stale.exists()
    n = sum(1 for _ in out.rglob("*.jpg"))
    assert n == 40


def test_color_histogram_is_normalised():
    f = color_histogram(np.random.default_rng(0).random((32, 32, 3)).astype(np.float32))
    assert f.shape == (N_FEATURES,) and abs(f.sum() - 3.0) < 1e-4


def test_metrics_perfect_and_wrong():
    labels = ["a", "b", "c"]
    y = np.array([0, 1, 2, 0])
    perfect = np.eye(3)[y]
    m = metrics.compute_metrics(y, y, labels, perfect)
    assert m["accuracy"] == 1.0 and m["macro_f1"] == 1.0 and m["top3_accuracy"] == 1.0 and m["ece"] == 0.0
    wrong = metrics.compute_metrics(y, (y + 1) % 3, labels)
    assert wrong["accuracy"] == 0.0


def test_top_k_and_ece():
    proba = np.array([[0.5, 0.3, 0.2, 0.0], [0.1, 0.2, 0.3, 0.4]])
    assert metrics.top_k_accuracy(np.array([1, 0]), proba, k=2) == 0.5
    assert metrics.expected_calibration_error(np.array([0, 3]), proba) > 0
