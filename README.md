# AI-Based Crop Disease Detection and Farming Assistant

**CS351 Artificial Intelligence – Semester Project (SE track)** · Ghulam Ishaq Khan Institute (GIKI) · Instructor: Dr. Muhammad Fawad

| Student ID | Name | Role |
|---|---|---|
| 2024217 | Hareem Ahmad | Data & baseline lead, repo/README |
| 2024425 | M Mudassar Shahbaz | Model lead (CNN, transfer learning, Grad-CAM, metrics) |
| 2024694 | Muhammad Anas | App & knowledge-base lead (Streamlit, advice KB, tests) |

A web tool where a farmer uploads a photo of a crop leaf and gets: the top-3 likely diseases with confidence
scores, a Grad-CAM heatmap of what the model looked at, preventive measures, and recommended farming practices.
Low-confidence or non-leaf images get a warning. The tool only gives guidance; a farmer or agricultural expert
makes the final decision. No personal data is collected or stored.


## Pipeline

```
leaf image -> preprocessing (224x224, scale 0-1, augment train only) -> CNN -> top-3 + confidence
           -> knowledge-base lookup (symptoms, prevention, practices) -> Streamlit results screen + Grad-CAM
```

## Repository layout

```
src/config.py            all shared settings (classes, image size, split, seed, thresholds)
src/data/prepare.py      Phase 1: find -> clean (blur/duplicates) -> group same-leaf images -> cap -> split by group -> resize
src/data/field.py        builds the real field-photo test set from PlantDoc
src/data/augment.py      flip / rotate / brightness (training data only)
src/baseline/            colour-histogram + Random Forest baseline, majority-class baseline
src/evaluation/metrics.py  accuracy, macro-F1, per-class P/R, confusion matrix, top-3, calibration (ECE)
src/data/dataset.py      shared loaders, class order, class weights, tf.data pipeline
src/models/interface.py  contract model <-> app (Prediction, Predictor, DummyPredictor, low-confidence check)
src/models/              cnn_small, mobilenet, train, evaluate, gradcam, predictor (starters; Phase 2, Mudassar)
src/kb.py                knowledge-base loader + validator (Anas)
kb/                      disease knowledge base (template now; Anas writes diseases.json), separate from code
app/                     Streamlit app (logic.py + app.py, runs in demo mode; Anas)
scripts/download_data.py downloads PlantVillage + PlantDoc subsets into data/raw
notebooks/               Colab setup + training notebooks
tests/                   unit + integration tests
results/                 metrics JSON and plots cited in the report
docs/                    roles/workflow, data notes, AI-use disclosure
```

## Setup

```powershell
git clone <this repo>; cd crop-disease-detection
python -m venv .venv; .\.venv\Scripts\Activate.ps1
pip install -r requirements-data.txt     # data pipeline + baseline + tests (any recent Python)
pip install -r requirements.txt          # full env: + TensorFlow/Streamlit (Python 3.10-3.12, or use Colab)
python -m pytest                          # all tests should pass (35 with TensorFlow, fewer where it is not installed)
```

## Reproducing the results

1. **Get the data** (not stored in git): `python scripts/download_data.py` (PlantVillage + PlantDoc subsets into `data/raw/`). Sources and details: [docs/DATA_NOTES.md](docs/DATA_NOTES.md).
   Our own field photos: `python -m src.data.own_photos`.
2. **Prepare** (clean, group same-leaf images, cap, split by group, resize): `python -m src.data.prepare` → `data/processed/{train,val,test}/<class>/`,
   plus `manifest.csv` and `data_notes.json` (exact counts removed/kept, for the report).
3. **Baseline**: `python -m src.baseline.train_baseline` → `results/baseline_metrics.json`, confusion matrix PNG.
3b. **Field-photo test set**: download PlantDoc folders into `data/raw/plantdoc/`, then `python -m src.data.field` and `python -m src.baseline.eval_field`.
4. **CNN training** (Phase 2, Colab GPU): see `notebooks/` – same splits, same `src.evaluation.metrics`.
4b. **Models**: `python -m src.models.train --model small --epochs 25 --name small_cnn`, then `python -m src.models.evaluate --name small_cnn`.
5. **App**: `streamlit run app/app.py` (demo mode until `models/best.keras` exists).

Everything is seeded (`SEED = 42` in `src/config.py`), so splits and baseline numbers are reproducible.

## Project status (Phases from the proposal)

- [x] Repo, config, shared metrics, tests
- [x] Phase 1 code: data pipeline (needs the real dataset downloaded to run on real data)
- [x] Baseline run: majority 8.3%, colour-hist RF 93.2% acc / 0.933 macro-F1 (test)
- [x] Phase 1: run on real PlantVillage (7,265 images, 13 classes); data notes written. blur filter made per-class, split is leaf-group-aware
- [x] Field-photo test set (PlantDoc, 1,077 images, 13 classes); baseline gets 7.8% there vs 93.2% on PlantVillage
- [x] Phase 2: 4 models trained; fine-tuned MobileNetV2 selected (94.1% lab, 27.7% field); Grad-CAM; threshold 0.92
- [x] Phase 3: verified knowledge base, Streamlit app with real model, low-confidence warning, out-of-scope check
- [x] Phase 4 drafts: field evaluation, failure analysis, report, slides (submitted separately); [ ] rehearsal, recording, final polish

Who did what: [docs/CONTRIBUTIONS.md](docs/CONTRIBUTIONS.md).

## Responsible AI use and references

Generative AI assistants were used for development support: Claude (Anthropic, via Claude Code) for code, tests, experiment runs and documentation drafts, and OpenAI Codex for part of the knowledge base and the experiment script. Datasets, libraries and any borrowed code are cited below
and extended as we go.

- Hughes & Salathé (2015). *An open access repository of images on plant health to enable the development of mobile disease diagnostics* (PlantVillage). arXiv:1511.08060
- Singh et al. (2020). *PlantDoc: A dataset for visual plant disease detection*. CoDS-COMAD.
- Sandler et al. (2018). *MobileNetV2: Inverted Residuals and Linear Bottlenecks*. CVPR.
- Selvaraju et al. (2017). *Grad-CAM: Visual Explanations from Deep Networks*. ICCV.
- Libraries: TensorFlow/Keras, NumPy, OpenCV, scikit-learn, matplotlib, Streamlit.


## Delivery status and entry points

- **App:** `streamlit run app/app.py` (uses the committed `models/best.keras` and the threshold in `results/selection.json`).
- **Offline advice page:** open `field-guide.html` (generated from `kb/diseases.json` by `scripts/build_field_guide.py`).
- **Experiment:** `python -m src.models.experiment` trains 4 candidates, selects by validation macro-F1, sets the confidence threshold on validation,
  saves `best.keras` + `selection.json`, evaluates on held-out lab and field photos and renders figures (run 2026-12-08 on an RTX 5060, ~55 min).
  Then `python -m src.evaluation.analysis`, `python -m src.evaluation.ood_check`, `python -m src.evaluation.threshold_tradeoff`.
