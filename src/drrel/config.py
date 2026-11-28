import os
from pathlib import Path

DATA_ROOT = Path(os.environ.get("DRREL_DATA", Path(__file__).resolve().parents[3] / "data"))

BRSET_DIR = DATA_ROOT / "raw" / "BRSET" / "1.0.2"
BRSET_LABELS = BRSET_DIR / "label_brset.csv"
BRSET_IMAGES = BRSET_DIR / "fundus_photos"

MBRSET_DIR = DATA_ROOT / "raw" / "mBRSET"
MBRSET_LABELS = MBRSET_DIR / "labels_mbrset.csv"
MBRSET_IMAGES = MBRSET_DIR / "images"

OUTPUT_DIR = Path(__file__).resolve().parents[2] / "outputs"
SPLITS_DIR = OUTPUT_DIR / "splits"

BRSET_COLS = {
    "image_id": "image_id",
    "patient_id": "patient_id",
    "camera": "camera",
    "icdr": "DR_ICDR",
    "edema": "macular_edema",
    "quality": "quality",
    "diabetes": "diabetes",
    "focus": "focus",
    "illumination": "illumination",
    "image_field": "image_field",
    "artifacts": "artifacts",
}

MBRSET_COLS = {
    "image_id": "file",
    "patient_id": "patient",
    "icdr": "final_icdr",
    "edema": "final_edema",
    "quality": "final_quality",
}

SPLIT_SEED = 2026
BRSET_FRACTIONS = {"train": 0.70, "val": 0.15, "test": 0.15}
RQ2_SUBSET_FRACTIONS = (0.10, 0.25, 0.50)
MBRSET_POOL_FRACTION = 0.50
