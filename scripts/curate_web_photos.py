"""Keep only the candidate photos that were checked by eye (healthy-looking leaves/plants in field settings; no cobs, flowers, tubers, pests,
damaged leaves, herbarium sheets). The indices below are the manual selection from the contact sheets (2026-11-22, Hareem + AI-assisted viewing).
Result: field_own/<class>/web_XXXX.jpg + field_own/ATTRIBUTIONS.csv (observer, license, source URL for every kept photo). Run after fetch_web_photos.py.
"""
from __future__ import annotations

import csv
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KEEP = {
    "Potato___healthy": [5, 8, 12, 22, 25, 28, 34, 35, 38, 41, 43, 45, 46, 47, 50, 52, 56, 60, 62, 67, 68, 69],
    "Corn___healthy": [3, 7, 9, 10, 12, 15, 16, 30, 32, 35, 38, 41, 42, 54, 58, 59, 60, 64, 65, 66, 67, 69],
}


def main() -> None:
    cand = ROOT / "field_own" / "_candidates"
    meta = {r["candidate"]: r for r in csv.DictReader(open(cand / "candidates.csv", encoding="utf-8"))}
    rows = []
    for cls, idx in KEEP.items():
        out = ROOT / "field_own" / cls
        out.mkdir(parents=True, exist_ok=True)
        for old in out.glob("web_*.jpg"):
            old.unlink()
        for n, i in enumerate(idx):
            src_name = f"{cls}/cand_{i:03d}.jpg"
            shutil.copy(cand / src_name, out / f"web_{n:04d}.jpg")
            m = meta[src_name]
            rows.append([f"{cls}/web_{n:04d}.jpg", m["taxon"], m["observer"], m["license"], m["source_page"]])
    with open(ROOT / "field_own" / "ATTRIBUTIONS.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["file", "taxon", "observer", "license", "source_page"])
        w.writerows(rows)
    shutil.rmtree(cand)                      # candidates are not kept in the repo
    print({k: len(v) for k, v in KEEP.items()}, "kept; attributions written")


if __name__ == "__main__":
    main()
