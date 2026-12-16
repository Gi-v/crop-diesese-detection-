"""Fetch openly licensed leaf photos from iNaturalist for classes PlantDoc lacks (healthy potato, healthy corn).

    python scripts/fetch_web_photos.py          # candidates -> field_own/_candidates/<class>/ (+ ATTRIBUTIONS.csv rows)
Labels come only from the taxon (Solanum tuberosum / Zea mays); "healthy" is NOT guaranteed, so every candidate must be looked at and
the bad ones removed (see scripts/curate_web_photos.py). Licenses kept: CC0, CC BY, CC BY-SA, CC BY-NC (course project, non-commercial).
Used for the FIELD TEST set only. Attribution (observer, license, URL) is saved per photo in field_own/ATTRIBUTIONS.csv.
"""
from __future__ import annotations

import csv
import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
UA = "crop-disease-student-project/1.0 (course project; non-commercial)"
TAXA = {"Potato___healthy": "Solanum tuberosum", "Corn___healthy": "Zea mays"}
LICENSES = "cc0,cc-by,cc-by-sa,cc-by-nc"


def get(url: str) -> bytes:
    for attempt in range(4):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": UA}), timeout=60).read()
        except Exception:
            time.sleep(2 + 3 * attempt)
    raise RuntimeError(f"could not fetch {url}")


def candidates(taxon: str, want: int) -> list[dict]:
    out, page = [], 1
    while len(out) < want and page <= 4:
        q = {"taxon_name": taxon, "photo_license": LICENSES, "quality_grade": "research", "photos": "true",
             "per_page": 100, "page": page, "order_by": "votes"}
        data = json.loads(get("https://api.inaturalist.org/v1/observations?" + urllib.parse.urlencode(q)))
        for o in data.get("results", []):
            for ph in o.get("photos", [])[:1]:                   # first photo of each observation only (different plants)
                if ph.get("license_code"):
                    out.append({"url": ph["url"].replace("square", "large"), "license": ph["license_code"].upper(),
                                "author": (o.get("user") or {}).get("login", ""), "page": o.get("uri", "")})
        page += 1
    return out[:want]


def main(want: int = 70) -> None:
    rows = []
    for cls, taxon in TAXA.items():
        d = ROOT / "field_own" / "_candidates" / cls
        d.mkdir(parents=True, exist_ok=True)
        n = 0
        for c in candidates(taxon, want):
            try:
                img = cv2.imdecode(np.frombuffer(get(c["url"]), np.uint8), cv2.IMREAD_COLOR)
            except RuntimeError:
                continue
            if img is None or min(img.shape[:2]) < 300:
                continue
            ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])
            fn = f"cand_{n:03d}.jpg"
            buf.tofile(str(d / fn))
            rows.append([f"{cls}/{fn}", taxon, c["author"], c["license"], c["page"]])
            n += 1
            time.sleep(0.3)
        print(cls, n, "candidates")
    with open(ROOT / "field_own" / "_candidates" / "candidates.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["candidate", "taxon", "observer", "license", "source_page"])
        w.writerows(rows)


if __name__ == "__main__":
    main()
