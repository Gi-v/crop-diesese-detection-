"""Build the real-world FIELD-PHOTO test set (proposal: "tested separately on real field photos").

PlantVillage photos are lab-style (one leaf, plain background). PlantDoc photos are taken in fields/gardens or
scraped from the web, with cluttered backgrounds, so they show how the model behaves on realistic input.
This set is used ONLY for testing, never for training or tuning.

Usage:
    python -m src.data.field --raw data/raw/plantdoc --out data/field
Our own photos can be dropped into data/field/<ClassName>/ afterwards (same folder names as config.CLASSES).
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
from pathlib import Path

from src import config
from src.data import prepare

# PlantDoc folder name (normalised: lowercase letters/digits only) -> our class.
# PlantDoc has no healthy-potato or healthy-corn folders, so those two classes have no field images.
PLANTDOC_TO_CLASS = {
    "tomatoearlyblightleaf": "Tomato___Early_blight",
    "tomatoleaflateblight": "Tomato___Late_blight",
    "tomatomoldleaf": "Tomato___Leaf_Mold",
    "tomatoleaf": "Tomato___healthy",
    "potatoleafearlyblight": "Potato___Early_blight",
    "potatoleaflateblight": "Potato___Late_blight",
    "cornrustleaf": "Corn___Common_rust",
    "cornleafblight": "Corn___Northern_Leaf_Blight",
    "corngrayleafspot": "Corn___Gray_leaf_spot",
    "bellpepperleafspot": "Pepper_bell___Bacterial_spot",
    "bellpepperleaf": "Pepper_bell___healthy",
}


def _norm(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def build_field_set(raw_dir: Path, out_dir: Path, mapping: dict[str, str] = PLANTDOC_TO_CLASS,
                    dry_run: bool = False, own_dir: Path | None = None) -> dict:
    """Copy PlantDoc images (both its train/ and test/ folders; we do not train on them) into
    out_dir/<our class>/ as 224x224 JPEGs. Exact duplicates are dropped."""
    raw_dir, out_dir = Path(raw_dir), Path(out_dir)
    per_class: dict[str, list[Path]] = {}
    unmapped: dict[str, int] = {}
    for d in sorted(p for p in raw_dir.rglob("*") if p.is_dir()):
        files = [f for f in d.iterdir() if f.is_file() and prepare.is_image(f)]
        if not files:
            continue
        cls = mapping.get(_norm(d.name))
        if cls:
            per_class.setdefault(cls, []).extend(sorted(files))
        else:
            unmapped[d.name] = unmapped.get(d.name, 0) + len(files)

    # our OWN photos (committed, already resized by src.data.own_photos): field_own/<class>/*.jpg
    own_dir = Path(own_dir) if own_dir is not None else config.ROOT / "field_own"
    own_counts: dict[str, int] = {}
    for cls in config.CLASSES:
        d = own_dir / cls
        if d.is_dir():
            files = sorted(f for f in d.iterdir() if f.is_file() and prepare.is_image(f))
            own_counts[cls] = len(files)
            per_class.setdefault(cls, []).extend(files)

    if not dry_run:                      # remove stale images from earlier runs (only our class folders)
        for cls in config.CLASSES:
            if (out_dir / cls).exists():
                shutil.rmtree(out_dir / cls)

    seen: set[str] = set()
    stats, rows = {}, []
    for cls in config.CLASSES:
        paths = per_class.get(cls, [])
        kept, dup, bad = [], 0, 0
        for p in paths:
            img = prepare.read_bgr(p)
            if img is None:
                bad += 1
                continue
            h = prepare.file_hash(p)
            if h in seen:
                dup += 1
                continue
            seen.add(h)
            kept.append(p)
        stats[cls] = {"found": len(paths), "duplicate": dup, "unreadable": bad, "used": len(kept)}
        for i, src in enumerate(kept):
            dst = out_dir / cls / f"{cls}_field_{i:04d}.jpg"
            rows.append((cls, str(src), str(dst.relative_to(out_dir))))
            if not dry_run:
                prepare.save_resized(src, dst)

    notes = {"source": "PlantDoc (Singh et al., 2020) + our own photos (field_own/)", "own_photos_found": own_counts,
             "per_class": stats,
             "total_used": sum(s["used"] for s in stats.values()),
             "classes_without_field_images": [c for c, s in stats.items() if s["used"] == 0],
             "unmapped_plantdoc_folders": unmapped}
    if not dry_run:
        out_dir.mkdir(parents=True, exist_ok=True)
        with open(out_dir / "manifest.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["class", "source_path", "field_path"])
            w.writerows(rows)
        (out_dir / "field_notes.json").write_text(json.dumps(notes, indent=2), encoding="utf-8")
    return notes


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", default=str(config.RAW_DIR / "plantdoc"))
    ap.add_argument("--out", default=str(config.FIELD_DIR))
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    notes = build_field_set(Path(a.raw), Path(a.out), dry_run=a.dry_run)
    print(json.dumps({k: v for k, v in notes.items() if k != "unmapped_plantdoc_folders"}, indent=2))
    print("PlantDoc folders NOT mapped (ignored):", notes["unmapped_plantdoc_folders"])


if __name__ == "__main__":
    main()
