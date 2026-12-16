"""Download the datasets needed by the project into data/raw/ (they are NOT stored in git).

    python scripts/download_data.py                 # both
    python scripts/download_data.py --what plantvillage
    python scripts/download_data.py --what plantdoc

PlantVillage (Hughes & Salathe 2015): sparse git clone, only the 13 colour-image folders we use (~215 MB).
PlantDoc (Singh et al. 2020): only the 11 folders that map to our classes (~1,080 images), fetched file by file,
because the full repository is ~950 MB. Safe to re-run: existing files are skipped.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import config  # noqa: E402
from src.data.field import PLANTDOC_TO_CLASS, _norm  # noqa: E402

PV_REPO = "https://github.com/spMohanty/PlantVillage-Dataset.git"
PV_FOLDERS = [
    "Tomato___Early_blight", "Tomato___Late_blight", "Tomato___Leaf_Mold", "Tomato___healthy",
    "Potato___Early_blight", "Potato___Late_blight", "Potato___healthy",
    "Corn_(maize)___Common_rust_", "Corn_(maize)___Northern_Leaf_Blight",
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot", "Corn_(maize)___healthy",
    "Pepper,_bell___Bacterial_spot", "Pepper,_bell___healthy",
]
PD_REPO = "pratikkayal/PlantDoc-Dataset"


def download_plantvillage(raw: Path) -> None:
    dest = raw / "pv"
    if not dest.exists():
        subprocess.run(["git", "clone", "--depth", "1", "--filter=blob:none", "--sparse", PV_REPO, str(dest)], check=True)
    subprocess.run(["git", "-C", str(dest), "sparse-checkout", "set", "--no-cone",
                    *[f"raw/color/{f}" for f in PV_FOLDERS]], check=True)
    n = sum(1 for _ in (dest / "raw" / "color").rglob("*.JPG")) + sum(1 for _ in (dest / "raw" / "color").rglob("*.jpg"))
    print(f"PlantVillage ready: {n} images in {dest}")


def download_plantdoc(raw: Path) -> None:
    tree = json.load(urllib.request.urlopen(f"https://api.github.com/repos/{PD_REPO}/git/trees/master?recursive=1"))
    keep = []
    for e in tree["tree"]:
        p = e["path"].split("/")
        if e["type"] == "blob" and len(p) >= 3 and p[-1].lower().endswith((".jpg", ".jpeg", ".png")) \
                and _norm(p[1]) in PLANTDOC_TO_CLASS:
            keep.append(e["path"])
    out = raw / "plantdoc"

    def get(path: str) -> bool:
        dst = out.joinpath(*path.split("/"))
        if dst.exists() and dst.stat().st_size > 0:
            return True
        dst.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://raw.githubusercontent.com/{PD_REPO}/master/" + urllib.parse.quote(path)
        for _ in range(3):
            try:
                dst.write_bytes(urllib.request.urlopen(url, timeout=60).read())
                return True
            except Exception:
                pass
        return False

    with ThreadPoolExecutor(8) as ex:
        ok = list(ex.map(get, keep))
    print(f"PlantDoc: {sum(ok)} of {len(keep)} files downloaded to {out} (a few ~40 may fail persistently; that is expected)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--what", choices=["all", "plantvillage", "plantdoc"], default="all")
    ap.add_argument("--raw", default=str(config.RAW_DIR))
    a = ap.parse_args()
    raw = Path(a.raw)
    raw.mkdir(parents=True, exist_ok=True)
    if a.what in ("all", "plantvillage"):
        download_plantvillage(raw)
    if a.what in ("all", "plantdoc"):
        download_plantdoc(raw)
    print("Next: python -m src.data.prepare ; python -m src.data.field ; python -m src.baseline.train_baseline")


if __name__ == "__main__":
    main()
