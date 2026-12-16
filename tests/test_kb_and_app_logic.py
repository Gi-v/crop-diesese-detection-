import cv2
import numpy as np

from app import logic
from src import config, kb as kbmod
from src.models.interface import DummyPredictor, Prediction


def test_template_is_structurally_valid_but_fails_strict_until_written():
    kb = kbmod.load_kb(kbmod.TEMPLATE_PATH)
    assert kbmod.validate_kb(kb) == []                                  # all 13 classes, right types
    assert set(kb) == set(config.CLASSES)
    assert any("TODO" in p for p in kbmod.validate_kb(kb, strict=True))  # not finished yet (Anas's job)
    assert kbmod.is_template(kb)


def test_validate_catches_problems():
    kb = kbmod.load_kb(kbmod.TEMPLATE_PATH)
    del kb["Corn___healthy"]
    kb["Tomato___healthy"]["symptoms"] = "not a list"
    kb["Potato___healthy"]["cause"] = ""
    kb["Made___up"] = {}
    probs = kbmod.validate_kb(kb)
    assert any("Corn___healthy: missing" in p for p in probs)
    assert any("Tomato___healthy: 'symptoms'" in p for p in probs)
    assert any("Potato___healthy: 'cause'" in p for p in probs)
    assert any("Made___up" in p for p in probs)


def test_finished_kb_passes_strict():
    good = {c: {"crop": "C", "disease": "D", "symptoms": ["s"], "cause": "c", "prevention": ["p"], "practices": ["x"],
                "sources": ["https://example.org"]} for c in config.CLASSES}
    assert kbmod.validate_kb(good, strict=True) == []


class _Fixed:
    def __init__(self, conf):
        self.conf = conf

    def predict(self, img, top_k=3):
        return [Prediction("Tomato___Late_blight", self.conf), Prediction("Tomato___Early_blight", (1 - self.conf) / 2),
                Prediction("Tomato___healthy", (1 - self.conf) / 2)]

    def gradcam(self, img):
        return DummyPredictor().gradcam(img)


def test_analyze_confident_returns_advice_and_unconfident_does_not():
    kb = kbmod.load_kb(kbmod.TEMPLATE_PATH)
    img = np.random.default_rng(0).random((224, 224, 3)).astype(np.float32)
    ok = logic.analyze(img, _Fixed(0.95), kb)
    assert not ok.low_confidence and ok.advice["crop"] == "Tomato" and ok.heatmap.shape == (224, 224)
    low = logic.analyze(img, _Fixed(config.LOW_CONFIDENCE - 0.1), kb)
    assert low.low_confidence and low.advice is None and logic.LOW_CONFIDENCE_MESSAGE in low.notes


def test_analyze_unknown_class_has_note_not_crash():
    class P(_Fixed):
        def predict(self, img, top_k=3):
            return [Prediction("Alien___plant", 0.99)]
    r = logic.analyze(np.zeros((224, 224, 3), np.float32), P(0.99), {})
    assert r.advice is None and any("No advice" in n for n in r.notes)


def test_decode_upload_valid_and_invalid_bytes():
    img = (np.random.default_rng(1).random((50, 70, 3)) * 255).astype(np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    out = logic.decode_upload(buf.tobytes())
    assert out.shape == (224, 224, 3) and out.dtype == np.float32 and 0 <= out.min() and out.max() <= 1
    assert logic.decode_upload(b"this is not an image") is None


def test_overlay_heatmap_shape_range():
    img = np.random.default_rng(2).random((224, 224, 3)).astype(np.float32)
    o = logic.overlay_heatmap(img, DummyPredictor().gradcam(img))
    assert o.shape == img.shape and 0 <= o.min() and o.max() <= 1


def test_real_kb_if_present_must_pass_strict_validation():
    # Anas: once kb/diseases.json exists, CI enforces that it is complete, sourced and free of TODO text
    if kbmod.KB_PATH.exists():
        assert kbmod.validate_kb(kbmod.load_kb(kbmod.KB_PATH), strict=True) == []


def test_empty_and_oversize_uploads():
    assert logic.decode_upload(b"") is None
    assert logic.decode_upload(bytes(12 * 1024 * 1024 + 1)) is None


def test_experiment_baseline_entry_has_metrics_shape():
    # regression: the comparison chart read baseline['colour_hist_random_forest'] (a {val,test} dict) as metrics -> KeyError
    from src.models.experiment import baseline_entry
    b = baseline_entry(config.RESULTS_DIR)
    assert 0 <= b["test"]["accuracy"] <= 1 and 0 <= b["_field"]["accuracy"] <= 1


def test_field_guide_matches_knowledge_base():
    # field-guide.html is a static copy of kb/diseases.json: every symptom and source must appear in it (catches drift)
    html = (config.ROOT / "field-guide.html").read_text(encoding="utf-8")
    kb = kbmod.load_kb(kbmod.KB_PATH)
    for entry in kb.values():
        for text in entry["symptoms"] + entry["sources"]:
            import html as _h
            assert _h.escape(text) in html, text
