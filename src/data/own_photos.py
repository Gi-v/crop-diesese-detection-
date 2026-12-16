"""Prepare OUR OWN field photos for the repo.

1. Put the original phone photos (JPG/PNG, NOT HEIC) into  data/own_photos/<ClassName>/   (git-ignored, e.g. data/own_photos/Potato___healthy/)
2. python -m src.data.own_photos      -> resized copies (longest side 1024 px, no EXIF/GPS) in  field_own/<ClassName>/own_0000.jpg ... (committed)
3. python -m src.data.field           -> rebuilds data/field (PlantDoc + own) as 224x224 test images
Folder names must be exactly the class names in src/config.py. Re-running replaces the contents of field_own/<ClassName>/ for classes found in data/own_photos.
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import cv2
import numpy as np

from src import config
from src.data import prepare

SRC = config.ROOT / "data" / "own_photos"
DST = config.ROOT / "field_own"
MAX_SIDE = 1024


def process(src_root: Path = SRC, dst_root: Path = DST, max_side: int = MAX_SIDE) -> dict[str, int]:
    done: dict[str, int] = {}
    unknown = [d.name for d in src_root.iterdir() if d.is_dir() and d.name not in config.CLASSES] if src_root.exists() else []
    if unknown:
        print("WARNING - folders ignored (not a class name):", unknown)
    for cls in config.CLASSES:
        d = src_root / cls
        if not d.is_dir():
            continue
        files = sorted(f for f in d.iterdir() if f.is_file() and prepare.is_image(f))
        out = dst_root / cls
        out.mkdir(parents=True, exist_ok=True)
        for old in out.glob("own_*.jpg"):      # replace only OUR photos; web_*.jpg (Commons) files in the same folder stay
            old.unlink()
        n, seen = 0, set()
        for f in files:
            img = prepare.read_bgr(f)                       # honours the camera's rotation flag; drops EXIF/GPS on re-encode
            if img is None:
                print("skipped (unreadable):", f.name)
                continue
            h = prepare.file_hash(f)
            if h in seen:
                continue
            seen.add(h)
            s = max_side / max(img.shape[:2])
            if s < 1:
                img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])
            buf.tofile(str(out / f"own_{n:04d}.jpg"))
            n += 1
        done[cls] = n
    return done


def main() -> None:
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    done = process()
    print(done if done else f"No class folders found in {SRC}")
    print("Next: python -m src.data.field")


if __name__ == "__main__":
    main()
