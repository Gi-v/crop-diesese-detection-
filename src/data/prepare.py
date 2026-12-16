"""Phase 1 data pipeline: scan raw dataset -> clean -> group near-duplicates -> cap -> split by group -> resize.

Usage:
    python -m src.data.prepare --raw data/raw --out data/processed

Steps (match the proposal's "Preprocessing" row):
  1. find class folders (loose name matching)
  2. drop unreadable images, exact duplicates (MD5, global) and blurry images
     (blur threshold is RELATIVE to the class median: classes differ a lot in sharpness)
  3. group near-duplicate images (perceptual hash, also under rotation/flip) = "same leaf"
  4. cap images per class (whole groups, seeded)
  5. split train/val/test BY GROUP, so one leaf never appears in two splits (no leakage)
  6. resize to 224x224 and save
Augmentation is NOT done here: it is applied to training data only, at training time
(see src/data/augment.py). Pixel scaling to 0-1 happens in load_image().
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import shutil
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from src import config


def normalize_name(name: str) -> str:
    """'Corn_(maize)___Common_rust_' -> 'corncommonrust' (lowercase, alnum only, no 'maize')."""
    s = re.sub(r"[^a-z0-9]", "", name.lower())
    return s.replace("maize", "")


def _class_lookup() -> dict[str, str]:
    lookup = {}
    for cls in config.CLASSES:
        lookup[normalize_name(cls)] = cls
        for alias in config.ALIASES.get(cls, []):
            lookup[alias] = cls
    return lookup


def is_image(p: Path) -> bool:
    return p.suffix.lower() in config.IMAGE_EXTS


def find_class_dirs(raw_dir: Path) -> dict[str, list[Path]]:
    """Return {canonical class: [image paths]} for every matching folder under raw_dir.

    Folders under 'grayscale' / 'segmented' variants are skipped (we use the colour images).
    """
    lookup = _class_lookup()
    found: dict[str, list[Path]] = defaultdict(list)
    for d in sorted(p for p in Path(raw_dir).rglob("*") if p.is_dir()):
        # PlantDoc folders (field-photo TEST set, see src/data/field.py) must never enter training data
        if any(part.lower() in ("grayscale", "segmented", "plantdoc") for part in d.parts):
            continue
        cls = lookup.get(normalize_name(d.name))
        if cls:
            found[cls].extend(sorted(f for f in d.iterdir() if f.is_file() and is_image(f)))
    return dict(found)


def read_bgr(path: Path) -> np.ndarray | None:
    """cv2.imread replacement that also works for non-ASCII Windows paths."""
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    except OSError:
        return None


def blur_score(img_bgr: np.ndarray) -> float:
    """Variance of the Laplacian: low value = few edges = blurry."""
    return float(cv2.Laplacian(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())


def blur_threshold(scores, abs_floor: float = config.BLUR_ABS_FLOOR,
                   rel_fraction: float = config.BLUR_REL_FRACTION) -> float:
    """Per-class cut-off: max(absolute floor, rel_fraction * class median score)."""
    return max(abs_floor, rel_fraction * float(np.median(scores))) if len(scores) else abs_floor


def file_hash(path: Path) -> str:
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def clean_images(paths: list[Path], seen_hashes: set[str], abs_floor: float = config.BLUR_ABS_FLOOR,
                 rel_fraction: float = config.BLUR_REL_FRACTION) -> tuple[list[Path], dict]:
    """Drop unreadable, exact-duplicate and blurry images. seen_hashes is shared across classes."""
    stats = {"found": len(paths), "unreadable": 0, "duplicate": 0, "blurry": 0}
    candidates: list[tuple[Path, float, str]] = []
    for p in paths:
        img = read_bgr(p)
        if img is None:
            stats["unreadable"] += 1
            continue
        h = file_hash(p)
        if h in seen_hashes:
            stats["duplicate"] += 1
            continue
        seen_hashes.add(h)
        candidates.append((p, blur_score(img), h))
    thr = blur_threshold([s for _, s, _ in candidates], abs_floor, rel_fraction)
    kept = [p for p, s, _ in candidates if s >= thr]
    stats["blurry"] = len(candidates) - len(kept)
    stats["blur_threshold"] = round(thr, 1)
    stats["kept"] = len(kept)
    return kept, stats


# ---------- near-duplicate grouping ("same leaf") ----------

HASH_SIZE = 16   # 16x16 difference hash = 256 bits (an 8x8 hash merged unrelated leaves on black backgrounds)


def dhash_variants(img_bgr: np.ndarray) -> np.ndarray:
    """256-bit difference hash of the image under all 8 rotations/flips -> uint8 array (8, 32)."""
    n = HASH_SIZE
    g = cv2.resize(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY), (n + 1, n + 1), interpolation=cv2.INTER_AREA)
    out = []
    for flip in (False, True):
        base = g[:, ::-1] if flip else g
        for k in range(4):
            t = np.rot90(base, k)
            out.append(np.packbits((t[:n, 1:] > t[:n, :-1]).flatten()))
    return np.stack(out)


_POP = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def _hamming(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Hamming distance (bits) between packed uint8 hashes, over the last axis."""
    return _POP[np.bitwise_xor(a, b)].sum(axis=-1, dtype=np.int32)


def group_near_duplicates(paths: list[Path], max_dist: int = config.NEAR_DUP_HAMMING) -> list[list[Path]]:
    """Cluster images whose perceptual hashes (under any rotation/flip) are within max_dist bits.

    Transitive (union-find), so a chain of look-alikes ends up in one group.
    """
    n = len(paths)
    variants = np.stack([dhash_variants(read_bgr(p)) for p in paths]) if n else np.zeros((0, 8, 1), np.uint8)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(n):
        if i + 1 >= n:
            break
        # image i's base hash vs every variant of every later image
        # symmetric: (i vs all variants of j) and (j vs all variants of i); the rotation hash is not exactly symmetric
        d = np.minimum(_hamming(variants[i, 0], variants[i + 1:]).min(axis=1),
                       _hamming(variants[i + 1:, 0][:, None, :], variants[i][None, :, :]).min(axis=1))
        for j in np.nonzero(d <= max_dist)[0]:
            parent[find(i)] = find(i + 1 + int(j))
    groups: dict[int, list[Path]] = defaultdict(list)
    for i, p in enumerate(paths):
        groups[find(i)].append(p)
    return list(groups.values())


def select_groups(groups: list[list[Path]], cap: int, seed: int = config.SEED) -> list[list[Path]]:
    """Randomly pick whole groups until `cap` images are reached (never exceeding it)."""
    order = list(groups)
    random.Random(seed).shuffle(order)
    chosen, total = [], 0
    for g in order:
        if total + len(g) <= cap:
            chosen.append(g)
            total += len(g)
        if total == cap:
            break
    return chosen


def split_groups(groups: list[list[Path]], split=config.SPLIT, seed: int = config.SEED) -> dict[str, list[Path]]:
    """Assign whole groups to train/val/test so sizes follow `split`; no group is ever divided."""
    names = ["train", "val", "test"]
    order = list(groups)
    random.Random(seed).shuffle(order)
    order.sort(key=len, reverse=True)           # place big groups first, small ones fill the gaps
    total = sum(len(g) for g in order)
    target = {n: total * r for n, r in zip(names, split)}
    out: dict[str, list[Path]] = {n: [] for n in names}
    for g in order:
        name = max(names, key=lambda n: target[n] - len(out[n]))
        out[name].extend(g)
    return out


def split_stratified(paths: list[Path], split=config.SPLIT, seed=config.SEED) -> dict[str, list[Path]]:
    """Plain per-image split (each image is its own group). Kept for simple use / tests."""
    return split_groups([[p] for p in paths], split, seed)


def load_image(path: Path, size: int = config.IMG_SIZE) -> np.ndarray:
    """Load -> RGB -> resize -> float32 in [0, 1]. This is the model's input representation."""
    img = read_bgr(path)
    if img is None:
        raise ValueError(f"Cannot read image: {path}")
    img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0


def save_resized(src: Path, dst: Path, size: int = config.IMG_SIZE) -> None:
    img = read_bgr(src)
    img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    dst.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    if not ok:
        raise ValueError(f"Cannot encode {dst}")
    buf.tofile(str(dst))


def prepare(raw_dir: Path, out_dir: Path, max_per_class: int = config.MAX_PER_CLASS,
            seed: int = config.SEED, near_dup_dist: int = config.NEAR_DUP_HAMMING,
            dry_run: bool = False) -> dict:
    raw_dir, out_dir = Path(raw_dir), Path(out_dir)
    found = find_class_dirs(raw_dir)
    missing = [c for c in config.CLASSES if c not in found]
    seen: set[str] = set()
    notes = {"seed": seed, "img_size": config.IMG_SIZE, "split": config.SPLIT, "max_per_class": max_per_class,
             "blur_abs_floor": config.BLUR_ABS_FLOOR, "blur_rel_fraction": config.BLUR_REL_FRACTION,
             "near_dup_hamming": near_dup_dist, "split_unit": "near-duplicate group (leaf-level)",
             "classes_missing_in_raw": missing, "per_class": {}, "totals": {}}
    manifest_rows = []

    if not dry_run:                      # never leave files from an earlier run behind (they would silently join the data)
        for split_name in ("train", "val", "test"):
            if (out_dir / split_name).exists():
                shutil.rmtree(out_dir / split_name)

    for cls in config.CLASSES:
        if cls not in found:
            continue
        kept, stats = clean_images(found[cls], seen)
        groups = group_near_duplicates(kept, near_dup_dist)
        stats["groups"] = len(groups)
        stats["largest_group"] = max((len(g) for g in groups), default=0)
        chosen = select_groups(groups, max_per_class, seed)
        parts = split_groups(chosen, seed=seed)
        stats["used"] = sum(len(v) for v in parts.values())
        stats.update({k: len(v) for k, v in parts.items()})
        notes["per_class"][cls] = stats
        for split_name, files in parts.items():
            for i, src in enumerate(sorted(files)):
                dst = out_dir / split_name / cls / f"{cls}_{i:04d}.jpg"
                manifest_rows.append((split_name, cls, str(src), str(dst.relative_to(out_dir))))
                if not dry_run:
                    save_resized(src, dst)

    for key in ("found", "unreadable", "blurry", "duplicate", "groups", "used", "train", "val", "test"):
        notes["totals"][key] = sum(s.get(key, 0) for s in notes["per_class"].values())

    if not dry_run:
        out_dir.mkdir(parents=True, exist_ok=True)
        with open(out_dir / "manifest.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["split", "class", "source_path", "processed_path"])
            w.writerows(manifest_rows)
        (out_dir / "data_notes.json").write_text(json.dumps(notes, indent=2), encoding="utf-8")
    return notes


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", default=str(config.RAW_DIR))
    ap.add_argument("--out", default=str(config.PROCESSED_DIR))
    ap.add_argument("--max-per-class", type=int, default=config.MAX_PER_CLASS)
    ap.add_argument("--near-dup", type=int, default=config.NEAR_DUP_HAMMING,
                    help="hash distance (0-64 bits) at or below which images count as the same leaf")
    ap.add_argument("--dry-run", action="store_true", help="only report counts, write nothing")
    a = ap.parse_args()
    notes = prepare(Path(a.raw), Path(a.out), a.max_per_class, near_dup_dist=a.near_dup, dry_run=a.dry_run)
    print(json.dumps(notes["totals"], indent=2))
    if notes["classes_missing_in_raw"]:
        print("WARNING - classes not found in raw dir:", notes["classes_missing_in_raw"])


if __name__ == "__main__":
    main()
