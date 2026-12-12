"""Shared project paths and settings."""

from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
REPORTS_DIR = PROJECT_ROOT / "reports"
MODELS_DIR = PROJECT_ROOT / "models"

DATASET_REPORT_PATH = REPORTS_DIR / "dataset_report.csv"
CLASS_NAMES_PATH = REPORTS_DIR / "class_names.json"
SPLIT_MANIFEST_PATH = REPORTS_DIR / "dataset_split.csv"
EMBEDDINGS_PATH = PROCESSED_DIR / "facenet_embeddings.npy"
EMBEDDING_METADATA_PATH = REPORTS_DIR / "embedding_metadata.csv"

IMAGE_SIZE = 160
MIN_FACES_PER_PLAYER = 15
TEST_IMAGES_PER_PLAYER = 4
RANDOM_SEED = 42
FACE_DETECTION_CONFIDENCE = 0.90
NEAR_DUPLICATE_HAMMING_DISTANCE = 5
BATCH_SIZE = 32

# These are shared by the later embedding, model-selection, and calibration phases.
FACENET_PRETRAINED_WEIGHTS = "vggface2"
CV_FOLDS = 3
MAX_PLAYERS: int | None = None
SCALING_PLAYER_COUNTS = (15, 50, 100)
SVM_C_VALUES = (0.1, 1.0, 10.0, 100.0)
RBF_GAMMA_VALUES = ("scale", 0.001, 0.01, 0.1, 1.0)
UNKNOWN_SIMILARITY_THRESHOLD: float | None = None
CONFUSION_MATRIX_PLAYERS: tuple[str, ...] = ()

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
# MTCNN adaptive pooling fails on MPS with the project's PyTorch version.
DETECTOR_DEVICE = "cpu"


def display_name_for_folder(folder_name: str) -> str:
    """Convert a dataset folder slug to its human-readable display name."""
    import re

    cleaned_name = re.sub(r"\d+$", "", folder_name).replace("_", " ").strip()
    return cleaned_name.title()
