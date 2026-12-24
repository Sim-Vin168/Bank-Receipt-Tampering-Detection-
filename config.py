"""Project-wide paths and default settings."""

import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
DATASET_DIR = Path(os.environ.get("RECEIPT_DATASET_DIR", PROJECT_ROOT / "dataset"))
REAL_RECEIPTS_DIR = DATASET_DIR / "real-receipt"
EDITED_RECEIPTS_DIR = DATASET_DIR / "edited-receipt"
RAW_DATA_DIR = DATASET_DIR / "raw"
PROCESSED_DATA_DIR = DATASET_DIR / "processed"
TRAIN_DATA_DIR = DATASET_DIR / "train"
VALIDATION_DATA_DIR = DATASET_DIR / "validation"
TEST_DATA_DIR = DATASET_DIR / "test"

CHECKPOINTS_DIR = PROJECT_ROOT / "models" / "checkpoints"
FINAL_MODELS_DIR = PROJECT_ROOT / "models" / "final"
CONFUSION_MATRIX_DIR = PROJECT_ROOT / "results" / "confusion_matrix"
PLOTS_DIR = PROJECT_ROOT / "results" / "plots"
METRICS_DIR = PROJECT_ROOT / "results" / "metrics"

RECEIPT_MODEL_PATH = FINAL_MODELS_DIR / "efficientnet_b0_receipt_multitask.pth"
RANDOM_SEED = 42
