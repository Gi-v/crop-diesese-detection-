"""Out-of-scope check for the trust feature (Anas): does the app warn on images it should NOT give advice for?

    python -m src.evaluation.ood_check
Inputs: leaves of crops the model was never trained on (PlantDoc apple, grape, soybean, squash, strawberry, raspberry, cherry, peach,
blueberry), fetched to data/raw/ood/ (test only), plus simple non-leaf images (flat colours, noise, gradients).
Output: results/ood_check.json -> share of images that get the low-confidence warning (ideal: 100%), using models/best.keras and the
threshold from results/selection.json. Also reports how often real in-scope field photos get the warning (the cost of the threshold).
"""
from __future__ import annotations

import json
import urllib.parse
import urllib.request

import numpy as np

from src import config
from src.data import dataset
from src.data.prepare import is_image, load_image

PD = "pratikkayal/PlantDoc-Dataset"
OOD_DIR = config.RAW_DIR / "ood"
OOD_FOLDERS = ["Apple leaf", "Apple Scab Leaf", "grape leaf", "Soyabean leaf", "Squash Powdery mildew leaf", "Strawberry leaf",
               "Raspberry leaf", "Cherry leaf", "Peach leaf", "Blueberry leaf"]


def fetch(per_folder: int = 8) -> list:
    tree = json.load(urllib.request.urlopen(f"https://api.github.com/repos/{PD}/git/trees/master?recursive=1"))
    want = {}
    for e in tree["tree"]:
        p = e["path"].split("/")
        if e["type"] == "blob" and len(p) == 3 and p[0] == "test" and p[1] in OOD_FOLDERS and is_image(OOD_DIR / p[2]):
            want.setdefault(p[1], []).append(e["path"])
    out = []
    for folder, paths in want.items():
        for path in sorted(paths)[:per_folder]:
            dst = OOD_DIR / folder / path.split("/")[-1]
            if not dst.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                try:
                    url = f"https://raw.githubusercontent.com/{PD}/master/" + urllib.parse.quote(path)
                    dst.write_bytes(urllib.request.urlopen(url, timeout=60).read())
                except Exception:
                    continue
            out.append(dst)
    return out


def synthetic(n: int = 12) -> list[np.ndarray]:
    rng = np.random.default_rng(0)
    s = config.IMG_SIZE
    imgs = [np.full((s, s, 3), c, np.float32) for c in ([.9, .9, .9], [.1, .1, .1], [.6, .4, .2], [.2, .4, .8])]
    imgs += [rng.random((s, s, 3)).astype(np.float32) for _ in range(4)]
    g = np.linspace(0, 1, s, dtype=np.float32)
    imgs += [np.stack([np.tile(g, (s, 1)) * a for a in (1, .5, .2)], -1) for _ in range(1)]
    return imgs[:n]


def main() -> None:
    from src.models.interface import is_low_confidence
    from src.models.predictor import KerasPredictor

    p = KerasPredictor(config.MODELS_DIR / "best.keras")
    thr = p.threshold

    def warned(img):
        return is_low_confidence(p.predict(img), thr)

    ood = [load_image(f) for f in fetch()]
    syn = synthetic()
    names = sorted(config.CLASSES)
    fp, _ = dataset.list_field(names)
    rng = np.random.default_rng(1)
    field_sample = [load_image(fp[i]) for i in rng.choice(len(fp), size=min(200, len(fp)), replace=False)]
    res = {"threshold": thr,
           "unsupported_crop_leaves": {"n": len(ood), "warned_share": float(np.mean([warned(i) for i in ood])) if ood else None},
           "non_leaf_synthetic": {"n": len(syn), "warned_share": float(np.mean([warned(i) for i in syn]))},
           "in_scope_field_sample": {"n": len(field_sample), "warned_share": float(np.mean([warned(i) for i in field_sample]))}}
    (config.RESULTS_DIR / "ood_check.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
