"""Central configuration shared by every module (data, baseline, CNN, app).

Keep all "magic numbers" here so the whole group uses the same values and the
report can cite one place.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"            # downloaded PlantVillage / PlantDoc (git-ignored)
PROCESSED_DIR = ROOT / "data" / "processed"  # output of src.data.prepare (git-ignored)
FIELD_DIR = ROOT / "data" / "field"        # real field photos / PlantDoc test images (git-ignored)
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"

SEED = 42
IMG_SIZE = 224                 # CNN input is IMG_SIZE x IMG_SIZE x 3, pixels scaled to 0-1
SPLIT = (0.70, 0.15, 0.15)     # train / val / test, stratified per class
MAX_PER_CLASS = 600            # cap per class -> ~7-8k images total (proposal target 5-8k)
BLUR_ABS_FLOOR = 10.0          # Laplacian variance below this is blurry/flat for any class
BLUR_REL_FRACTION = 0.05       # ...or below 5% of the class median (classes differ a lot in sharpness)
NEAR_DUP_HAMMING = 45          # 256-bit perceptual-hash distance at/below which two images are the "same leaf"
                               # (chosen by sweeping 10-50: <=30 missed re-shots of the same leaf, >=50 made huge groups)
LOW_CONFIDENCE = 0.60          # fallback only; the app uses results/selection.json (chosen on validation)
THRESHOLD_TARGET_ACC = 0.99    # rule for the confidence threshold: accepted VALIDATION predictions must be >= 99% accurate
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}

# Proposed 4 crops / 13 classes. Canonical name = "<Crop>___<Condition>".
# Folder names in the downloaded dataset are matched loosely (see prepare.normalize_name),
# so "Tomato_Early_blight" and "Tomato___Early_blight" both work.
# NOTE: final list is to be confirmed once the data has been inspected (docs/DATA_NOTES.md).
CLASSES = [
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Tomato___Leaf_Mold",
    "Tomato___healthy",
    "Potato___Early_blight",
    "Potato___Late_blight",
    "Potato___healthy",
    "Corn___Common_rust",
    "Corn___Northern_Leaf_Blight",
    "Corn___Gray_leaf_spot",
    "Corn___healthy",
    "Pepper_bell___Bacterial_spot",
    "Pepper_bell___healthy",
]

# Extra folder-name spellings used by some PlantVillage mirrors (already normalised form).
ALIASES = {
    "Corn___Gray_leaf_spot": ["corncercosporaleafspotgrayleafspot", "corncercosporaleafspot"],
}
