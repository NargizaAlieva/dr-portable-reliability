import os
from pathlib import Path

DATA_ROOT = Path(os.environ.get("DRREL_DATA", Path(__file__).resolve().parents[3] / "data"))

BRSET_DIR = DATA_ROOT / "raw" / "BRSET" / "1.0.2"
BRSET_LABELS = BRSET_DIR / "label_brset.csv"
BRSET_IMAGES = BRSET_DIR / "fundus_photos"

MBRSET_DIR = DATA_ROOT / "raw" / "mBRSET"
MBRSET_IMAGES = MBRSET_DIR / "images"
MBRSET_LABELS = MBRSET_DIR / "labels_mbrset.csv"

PROCESSED_DIR = Path(os.environ.get("DRREL_PROCESSED", DATA_ROOT / "processed"))

OUTPUT_DIR = Path(os.environ.get("DRREL_OUTPUT", Path(__file__).resolve().parents[2] / "outputs"))
RUNS_DIR = OUTPUT_DIR / "runs"
SPLITS_DIR = OUTPUT_DIR / "splits"
EVAL_DIR = OUTPUT_DIR / "eval"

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
    "artifacts": "artifacts"
}

MBRSET_COLS = {
    "image_id": "file",
    "patient_id": "patient",
    "icdr": "final_icdr",
    "edema": "final_edema",
    "quality": "final_quality"
}

SPLIT_SEED = 2026
MBRSET_POOL_FRACTION = 0.50
BRSET_FRACTIONS = {"train": 0.70, "val": 0.15, "test": 0.15}
RQ2_SUBSET_FRACTIONS = (0.10, 0.25, 0.50)

IMAGE_SIZE = 224
FOV_THRESHOLD = 15
FOV_MIN_FRACTION = 0.02
MASK_BAND = 0.76
MASK_RADIUS = 0.92
JPEG_QUALITY = 95
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)

MODELS = {
    "resnet50": {
        "timm": "resnet50.tv_in1k", 
        "lr": 1e-4, 
        "batch_size": 32, 
        "mean": MEAN, 
        "std": STD
    },
    "vit_b16": {
        "timm": "vit_base_patch16_224.augreg2_in21k_ft_in1k", 
        "lr": 3e-5, 
        "batch_size": 32,
        "mean": (0.5, 0.5, 0.5), 
        "std": (0.5, 0.5, 0.5)
    },
    "dinov3": {
        "timm": "vit_base_patch16_dinov3.lvd1689m", 
        "lr": 1e-5, 
        "batch_size": 32, 
        "mean": MEAN, 
        "std": STD,
        "warmup_epochs": 1, 
        "clip_grad": 1, 
        "kwargs": {"img_size": IMAGE_SIZE}
    },
    "retfound": {
        "timm": "vit_large_patch16_224", 
        "lr": 1e-4, 
        "lr_full": 2e-5, 
        "batch_size": 16, 
        "mean": MEAN, 
        "std": STD
    },
}
RETFOUND_TRAINABLE_BLOCKS = 4

WEIGHT_DECAY = 0.05
MAX_EPOCHS = 30
PATIENCE = 5

TARGET_SENSITIVITY = 0.90
ECE_BINS = 15
N_BOOTSTRAP = 1000
RECAL_SIZES = (25, 50, 100, 200, 400)
RECAL_REPEATS = 100
RECAL_SELECTION_TARGET = 0.90
RECAL_EXTRA_TARGETS = (0.95,)
RECAL_METHODS = ("fixed", "threshold", "platt", "temperature", "prior")