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
FLIPPED_EMBEDDINGS_PATH = PROCESSED_DIR / "facenet_flipped_embeddings.npy"
MODEL_PATH = MODELS_DIR / "best_classifier.joblib"
LABEL_ENCODER_PATH = MODELS_DIR / "label_encoder.joblib"
MODEL_COMPARISON_PATH = REPORTS_DIR / "model_comparison.csv"
PER_CLASS_METRICS_PATH = REPORTS_DIR / "per_class_metrics.csv"
TOP_CONFUSIONS_PATH = REPORTS_DIR / "top_confusions.csv"
IMPROVEMENT_RESULTS_PATH = REPORTS_DIR / "improvement_results.csv"
IMPROVEMENT_SELECTION_PATH = REPORTS_DIR / "improvement_selection.json"
FINAL_MODEL_PATH = MODELS_DIR / "final_classifier.joblib"
FINAL_LABEL_ENCODER_PATH = MODELS_DIR / "final_label_encoder.joblib"
CLASS_DISPLAY_NAMES_PATH = MODELS_DIR / "class_display_names.joblib"
FINAL_SETTINGS_PATH = MODELS_DIR / "final_model_settings.joblib"
REFERENCE_EMBEDDINGS_PATH = MODELS_DIR / "final_reference_embeddings.npz"
FINAL_METRICS_PATH = REPORTS_DIR / "final_metrics.json"
FINAL_PIPELINE_TEST_PATH = REPORTS_DIR / "final_pipeline_test.json"
FINAL_PER_CLASS_METRICS_PATH = REPORTS_DIR / "per_class_metrics_final.csv"
FINAL_TOP_CONFUSIONS_PATH = REPORTS_DIR / "top_confusions_final.csv"
F1_BEST_WORST_PLOT_PATH = REPORTS_DIR / "f1_best_worst.png"
CONFUSION_MATRIX_PLOT_PATH = REPORTS_DIR / "selected_confusion_matrix.png"
UNKNOWN_TRADEOFF_PATH = REPORTS_DIR / "unknown_tradeoff.csv"
UNKNOWN_PLOT_PATH = REPORTS_DIR / "unknown_tradeoff.png"
UNKNOWN_CALIBRATION_PATH = REPORTS_DIR / "unknown_calibration.json"
SCALING_RESULTS_PATH = REPORTS_DIR / "scaling_results.csv"
SCALING_PLOT_PATH = REPORTS_DIR / "scaling.png"

IMAGE_SIZE = 160
EMBEDDING_NORMALIZATION_MEAN = (0.5, 0.5, 0.5)
EMBEDDING_NORMALIZATION_STD = (0.5, 0.5, 0.5)
MIN_FACES_PER_PLAYER = 15
TEST_IMAGES_PER_PLAYER = 4
RANDOM_SEED = 42
FACE_DETECTION_CONFIDENCE = 0.90
NEAR_DUPLICATE_HAMMING_DISTANCE = 5
BATCH_SIZE = 32

# These are shared by the later embedding, model-selection, and calibration phases.
FACENET_PRETRAINED_WEIGHTS = "vggface2"
CV_FOLDS = 3
PROBABILITY_CALIBRATION_FOLDS = 3
SVC_CACHE_SIZE_MB = 512
MAX_PLAYERS: int | None = None
SVM_C_VALUES = (0.1, 1.0, 10.0, 100.0)
RBF_GAMMA_VALUES = ("scale", 0.001, 0.01, 0.1, 1.0)
KNN_NEIGHBOR_COUNTS = (3, 5, 7, 9, 11)
CV_N_JOBS = 1
# Keep the Phase 4 CV-selected C fixed while retuning gamma, KNN k, and cleaning
# thresholds on train-only folds for each intervention.
IMPROVEMENT_SVM_C_VALUES = (10.0,)
IMPROVEMENT_RBF_GAMMA_VALUES = ("scale", 0.1)
IMPROVEMENT_KNN_NEIGHBOR_COUNTS = (3, 5)
OUTLIER_SIMILARITY_THRESHOLDS = (0.75, 0.80, 0.85, 0.90)
MIN_TRAIN_FACES_AFTER_CLEANING = 10
KNN_CLEAR_CV_MARGIN = 0.01
UNKNOWN_HOLDOUT_PLAYERS = 30
UNKNOWN_SIMILARITY_THRESHOLD_CANDIDATES = tuple(
    i / 100 for i in range(-100, 101, 5)
)
UNKNOWN_CURVE_POINTS = 41
MIN_KNOWN_FACE_ACCEPTANCE = 0.85
UNKNOWN_SIMILARITY_THRESHOLD_MIN = -1.0
UNKNOWN_SIMILARITY_THRESHOLD_MAX = 1.0
UNKNOWN_SIMILARITY_METHOD = "nearest_training"
UNKNOWN_SIMILARITY_THRESHOLD: float | None = 0.6396822333335876
MAX_PREDICT_IMAGE_SIDE = 1280
DEFAULT_TOP_K = 5
SCALING_PLAYER_COUNTS = (15, 50, 100, 200, None)
SCALING_SEEDS = (42, 43, 44)
CONFUSION_MATRIX_PLAYERS = (
    "virat_kohli",
    "rohit_sharma",
    "m_s_dhoni1",
    "sachin_tendulkar",
    "sourav_ganguly1",
    "rahul_dravid2",
    "anil_kumble1",
    "yuvraj_singh1",
    "suresh_raina",
    "harbhajan_singh1",
    "ravindra_jadeja",
    "jasprit_bumrah",
    "hardik_pandya",
    "kl_rahul",
    "shubman_gill",
)
TOP_CONFUSED_PAIRS = 20

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
# MTCNN adaptive pooling fails on MPS with the project's PyTorch version.
DETECTOR_DEVICE = "cpu"


def display_name_for_folder(folder_name: str) -> str:
    """Convert a dataset folder slug to its human-readable display name."""
    import re

    cleaned_name = re.sub(r"\d+$", "", folder_name).replace("_", " ").strip()
    return cleaned_name.title()
