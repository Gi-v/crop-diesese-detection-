# Individual contribution statement (required by the guidelines; goes into the report appendix)

Keep this honest and current. The instructor may check commits and ask for code walkthroughs; marks can differ within a group.
Add concrete items (files, commits/PRs), not adjectives. Everyone must still understand the whole system.

## Hareem Ahmad (2024217) - data, baseline, repo
- Repo, structure, README, CI, docs; shared config and metrics (`src/config.py`, `src/evaluation/metrics.py`)
- Data pipeline: class matching, cleaning, per-class blur threshold, near-duplicate grouping, group-aware split (`src/data/prepare.py`)
- Field-photo test set from PlantDoc (`src/data/field.py`), dataset download script (`scripts/download_data.py`), shared loaders (`src/data/dataset.py`)
- Baselines (majority class, colour-histogram Random Forest) and their evaluation incl. field photos (`src/baseline/`)
- Report: title page, sections 1-2, 4.1-4.2, assembly of the full report; slides 1-5; reproducibility (clean-clone check)
- AI assistance used for this part: see the disclosure in README.md

## M Mudassar Shahbaz (2024425) - models (owner)
- Owner of the model work: small CNN, MobileNetV2 transfer learning and fine-tuning, the 4-model experiment with validation-based selection and
  confidence threshold (`src/models/`, `src/models/experiment.py`), evaluation, Grad-CAM figures, failure analysis (`src/evaluation/analysis.py`)
- Report sections 3, 4.3, 6; slides 6-8
- AI assistance used for this part: see the disclosure in README.md

## Muhammad Anas (2024694) - knowledge base and app (owner)
- Owner of the knowledge base (`kb/diseases.json` built by `scripts/build_kb.py` from University of Minnesota Extension and Crop Protection Network pages;
  offline `field-guide.html`), the Streamlit app (`app/`), the low-confidence / out-of-scope handling (`src/evaluation/ood_check.py`), app tests, demo script
- Report sections 5, 7; slides 9-11
- AI assistance used for this part: see the disclosure in README.md
