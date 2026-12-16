# Data notes (Phase 1)

> Numbers below come from `python -m src.data.prepare` (full JSON: `results/data_notes.json`). Re-run and re-copy if the settings change. Do not estimate.

## Sources

| Dataset | Use | Where to get it | License / notes |
|---|---|---|---|
| PlantVillage (Hughes & Salathé, 2015) | train / val / test (lab-style images, plain background) | GitHub mirror `spMohanty/PlantVillage-Dataset` (use the `raw/color` folder) or the Kaggle "PlantVillage" / "New Plant Diseases" mirrors | CC0 on the mirrors; cite the paper |
| PlantDoc (Singh et al., 2020) and/or our own photos | extra **realistic field-photo test set** only | GitHub `pratikkayal/PlantDoc-Dataset`; own photos in `data/field/<class>/` | cite paper; own photos contain no people |

Download into `data/raw/` (any sub-folder depth is fine; folder names are matched loosely, see `src/data/prepare.py`).

## Proposed classes (4 crops, 13 classes) - to be confirmed after inspecting the data

Tomato (Early blight, Late blight, Leaf Mold, healthy) · Potato (Early blight, Late blight, healthy) ·
Corn (Common rust, Northern Leaf Blight, Gray leaf spot, healthy) · Pepper, bell (Bacterial spot, healthy).
Cap = 600 images per class → at most ~7,800 images (proposal target 5,000-8,000).
Known imbalance: PlantVillage has only ~152 healthy potato leaves → class weights in training.

## Preprocessing (as implemented)

1. Match class folders; skip `grayscale` / `segmented` variants.
2. Remove unreadable images and exact duplicates (MD5, across all classes).
3. Remove blurry images with a **per-class relative threshold**: Laplacian variance below
   `max(10, 5% of the class median)`. (A single fixed threshold of 50 removed 147 Corn healthy images, because that class is
   naturally softer, median 447 vs 1,500+ for the others, while barely touching the other classes. The relative rule removes 95 images
   spread across classes.)
4. **Group near-duplicate images ("same leaf")**: a 256-bit perceptual (difference) hash computed under all 8 rotations/flips;
   images within 45 bits are linked (transitively) into one group. Chosen by sweeping 10-50 bits: at or below 30 the re-shots of one
   leaf were missed, at 50 and above groups became huge (221 images). At 45, roughly 1.6% of images sit in multi-image groups and the largest has 112
   (a cluster of black-background tomato leaves, over-merged, which is harmless). The distance check is symmetric (i vs j and j vs i).
5. Seeded random cap of `MAX_PER_CLASS` (600) per class, choosing whole groups.
6. **Split by group**, 70 / 15 / 15 (train / val / test), seed 42: a leaf group is never divided between splits.
7. Resize to 224x224 (area interpolation); pixels scaled to [0,1] at load time.
8. Augmentation (flip, rotation +-25 deg, brightness +-25%) on **training data only**, applied at training time.

## Results of the run (PlantVillage `raw/color`, seed 42; full JSON in `results/data_notes.json`)

| Class | found | unreadable | exact dup. | blurry | leaf groups | largest group | used | train | val | test |
|---|---|---|---|---|---|---|---|---|---|---|
| Tomato___Early_blight | 1000 | 0 | 0 | 2 | 998 | 1 | 600 | 420 | 90 | 90 |
| Tomato___Late_blight | 1909 | 0 | 8 | 14 | 1706 | 112 | 600 | 420 | 90 | 90 |
| Tomato___Leaf_Mold | 952 | 0 | 0 | 4 | 948 | 1 | 600 | 420 | 90 | 90 |
| Tomato___healthy | 1591 | 0 | 6 | 17 | 1565 | 2 | 600 | 420 | 90 | 90 |
| Potato___Early_blight | 1000 | 0 | 0 | 0 | 999 | 2 | 600 | 420 | 90 | 90 |
| Potato___Late_blight | 1000 | 0 | 0 | 0 | 1000 | 1 | 600 | 420 | 90 | 90 |
| Potato___healthy | 152 | 0 | 0 | 0 | 152 | 1 | 152 | 106 | 23 | 23 |
| Corn___Common_rust | 1192 | 0 | 0 | 0 | 1172 | 9 | 600 | 420 | 90 | 90 |
| Corn___Northern_Leaf_Blight | 985 | 0 | 0 | 0 | 979 | 2 | 600 | 420 | 90 | 90 |
| Corn___Gray_leaf_spot | 513 | 0 | 0 | 0 | 513 | 1 | 513 | 359 | 77 | 77 |
| Corn___healthy | 1162 | 0 | 0 | 48 | 1101 | 10 | 600 | 420 | 90 | 90 |
| Pepper_bell___Bacterial_spot | 997 | 0 | 0 | 5 | 991 | 2 | 600 | 420 | 90 | 90 |
| Pepper_bell___healthy | 1478 | 0 | 0 | 5 | 1462 | 2 | 600 | 420 | 90 | 90 |
| **Total** | **13931** | **0** | **14** | **95** | **13586** | | **7265** | **5085** | **1090** | **1090** |

Raw size 215 MB for these 13 classes; processed 224x224 set about 175 MB. Neither is committed.

## Assumptions and limitations

- PlantVillage images are lab-style (single leaf, plain background); accuracy on them overstates field performance, so the
  separate field-photo test set exists and any drop is reported honestly.
- **Leakage check:** after the group split, 0 of 1,090 test images have a near-duplicate (within 45 bits, symmetric check) in train/val. (An earlier asymmetric check left 2.) This only covers *visually near-identical* shots: PlantVillage gives no leaf IDs, so a perfect leaf-level split is not possible.
- Smallest classes: Potato healthy (152 images, 23 in test) and Corn Gray leaf spot (513): per-class test numbers are noisy; use class weights.
- The perceptual hash can merge different leaves with black backgrounds (over-grouping). That is safe for leakage, but it makes
  split sizes slightly uneven.

## Baseline context (why the field test set matters)

HSV colour histogram + Random Forest scores **93.2% accuracy / 0.933 macro-F1** on the test split (majority class: 8.3%).
(Earlier version, with per-image split and no near-duplicate grouping: 94.8% / 0.944, so about 1.6 points of that score were leakage.)
It is still high because lab-style PlantVillage images separate by colour. "CNN clearly beats the baseline" must therefore be shown mainly on the
**field-photo test set** (PlantDoc / own photos). We report what we measure.

## Field-photo test set (real-world, test only)

Built with `python -m src.data.field` from **PlantDoc** (Singh et al., 2020): photos taken in fields/gardens or from the web,
with cluttered backgrounds, hands, soil, other leaves. Used ONLY for testing, never for training or tuning. Only the 11 PlantDoc
folders matching our classes are used (mapping in `src/data/field.py`); the others (apple, grape, soybean, other tomato diseases...) are ignored.
Both PlantDoc train/ and test/ folders are used, since we never train on them. Resized to 224x224.


Limits: PlantDoc has no healthy-potato or healthy-corn images; those two classes use 22 web photos each (see the update below).
41 of the 1,083 matching files could not be downloaded (persistent errors), 7 exact duplicates were dropped. PlantDoc's labels are
web-sourced and sometimes noisy, and "Tomato leaf" is mapped to healthy. Our own photos can be added to `data/field/<class>/` later.

**Baseline on field photos: 7.8% accuracy, macro-F1 0.059 (13-class chance is 7.7%), vs 93.2% on the PlantVillage test split.**
The colour-histogram model collapses on real photos, as predicted. This is the test where the CNN has to show it is clearly better
(`results/baseline_field_metrics.json`).

**Contamination guard:** `find_class_dirs` ignores any folder under a `plantdoc` directory, so field photos can never enter training/validation data (PlantDoc has a 'Corn Gray leaf spot' folder whose name matches our PlantVillage class; an unguarded run briefly mixed 64 of them into training and was fixed and re-run).

**Stale-file guard:** `prepare` and `field` now delete their previous output folders before writing. An earlier run had left 9 extra test images (and extra training images) from a contaminated run in `data/processed`, which the first baseline numbers included; found because a smoke test evaluated 1,099 test images instead of 1,090. Re-run, numbers corrected, disk counts verified (5,085 / 1,090 / 1,090 and 1,077 field).

### Field set update (2026-11-22): web photos for the two classes PlantDoc lacks

The field set now has **1,077 photos covering all 13 classes**: 1,033 from PlantDoc plus **44 openly licensed iNaturalist photos** (22 healthy potato, 22 healthy corn;
CC0 / CC BY / CC BY-SA / CC BY-NC) in `field_own/`, with observer, licence and URL for every photo in `field_own/ATTRIBUTIONS.csv`.
They were found with `scripts/fetch_web_photos.py` (taxon search: *Solanum tuberosum*, *Zea mays*; 70 candidates each) and kept after a visual check of contact sheets
(`scripts/curate_web_photos.py` lists the selection): healthy-looking leaves/plants in field settings; flowers, tubers, cobs, pests, damaged or unclear images were dropped.
Caveats to state in the report: "healthy" was judged by eye from the photo (no expert check, observers' IDs only confirm the species); these photos come from many countries, not
only Pakistan; 22 per class is a small sample, so those two classes' field numbers are noisy; they are web photos, not our own (our own photos can still be added with
`python -m src.data.own_photos`; `field_own/web_*.jpg` and `own_*.jpg` coexist). Baseline on the full field set: **7.8% accuracy, macro-F1 0.059, top-3 31.3%** (13-class chance 7.7%).
