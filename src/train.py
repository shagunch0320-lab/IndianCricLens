"""Tune candidate classifiers on training data and evaluate once on the test set."""

from __future__ import annotations

import csv
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import LinearSVC, SVC

from src.config import (
    CV_FOLDS,
    CV_N_JOBS,
    EMBEDDING_METADATA_PATH,
    EMBEDDINGS_PATH,
    KNN_NEIGHBOR_COUNTS,
    LABEL_ENCODER_PATH,
    MODEL_COMPARISON_PATH,
    MODEL_PATH,
    PER_CLASS_METRICS_PATH,
    RANDOM_SEED,
    RBF_GAMMA_VALUES,
    REPORTS_DIR,
    SPLIT_MANIFEST_PATH,
    SVM_C_VALUES,
    TOP_CONFUSIONS_PATH,
)

METADATA_FIELDS = ("image_path", "folder_name", "display_name", "split")


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Required training metadata file not found: {path}")
    with path.open(newline="", encoding="utf-8") as csv_file:
        reader = csv.DictReader(csv_file)
        if reader.fieldnames is None:
            raise ValueError(f"Metadata file is empty: {path}")
        return list(reader)


def _load_training_data() -> tuple[
    tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str], dict[str, str]],
    LabelEncoder,
]:
    if not EMBEDDINGS_PATH.is_file():
        raise FileNotFoundError(
            f"FaceNet embeddings not found: {EMBEDDINGS_PATH}. "
            "Run the embedding phase before training."
        )

    metadata = _read_csv_rows(EMBEDDING_METADATA_PATH)
    split_manifest = _read_csv_rows(SPLIT_MANIFEST_PATH)
    for path, rows in (
        (EMBEDDING_METADATA_PATH, metadata),
        (SPLIT_MANIFEST_PATH, split_manifest),
    ):
        if rows and any(not all(row.get(field) for field in METADATA_FIELDS) for row in rows):
            raise ValueError(f"{path} contains a row with missing required metadata.")

    if len(metadata) != len(split_manifest):
        raise ValueError(
            "Embedding metadata and split manifest row counts differ: "
            f"{len(metadata)} != {len(split_manifest)}."
        )
    for row_number, (embedded_row, manifest_row) in enumerate(
        zip(metadata, split_manifest), start=2
    ):
        if any(embedded_row[field] != manifest_row[field] for field in METADATA_FIELDS):
            raise ValueError(
                f"Embedding metadata is not aligned with the split manifest at row "
                f"{row_number}."
            )

    features = np.load(EMBEDDINGS_PATH, allow_pickle=False)
    if features.ndim != 2 or features.shape[0] != len(metadata):
        raise ValueError(
            f"Embedding array shape {features.shape} does not match "
            f"{len(metadata)} metadata rows."
        )
    if not np.isfinite(features).all():
        raise ValueError(f"Embedding array contains NaN or infinite values: {EMBEDDINGS_PATH}")

    label_encoder = LabelEncoder()
    train_mask = np.asarray([row["split"] == "train" for row in metadata])
    test_mask = np.asarray([row["split"] == "test" for row in metadata])
    if not train_mask.any() or not test_mask.any():
        raise ValueError("Both train and test splits must contain at least one sample.")
    if any(row["split"] not in {"train", "test"} for row in metadata):
        raise ValueError("Embedding metadata contains a split other than 'train' or 'test'.")

    train_names = np.asarray([row["folder_name"] for row in metadata])[train_mask]
    test_names = np.asarray([row["folder_name"] for row in metadata])[test_mask]
    label_encoder.fit(train_names)
    unknown_test_names = sorted(set(test_names) - set(label_encoder.classes_))
    if unknown_test_names:
        raise ValueError(
            "Test split contains classes missing from training: "
            f"{unknown_test_names[:10]}"
        )

    display_names: dict[str, str] = {}
    for row in metadata:
        previous_name = display_names.setdefault(row["folder_name"], row["display_name"])
        if previous_name != row["display_name"]:
            raise ValueError(
                f"Inconsistent display names for class {row['folder_name']!r}: "
                f"{previous_name!r} and {row['display_name']!r}."
            )

    labels = label_encoder.transform(
        np.asarray([row["folder_name"] for row in metadata])
    )
    return (
        features[train_mask],
        labels[train_mask],
        features[test_mask],
        labels[test_mask],
        list(label_encoder.classes_),
        display_names,
    ), label_encoder


def _search_candidates(
    features: np.ndarray, labels: np.ndarray
) -> dict[str, GridSearchCV]:
    cross_validator = StratifiedKFold(
        n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_SEED
    )
    candidates: dict[str, GridSearchCV] = {
        "Linear SVM": GridSearchCV(
            estimator=LinearSVC(
                class_weight="balanced",
                dual="auto",
                max_iter=10_000,
                random_state=RANDOM_SEED,
            ),
            param_grid={"C": SVM_C_VALUES},
            scoring="accuracy",
            cv=cross_validator,
            n_jobs=CV_N_JOBS,
            refit=True,
            error_score="raise",
            verbose=1,
        ),
        "RBF SVM": GridSearchCV(
            estimator=SVC(
                kernel="rbf",
                class_weight="balanced",
                decision_function_shape="ovr",
                cache_size=512,
            ),
            param_grid={"C": SVM_C_VALUES, "gamma": RBF_GAMMA_VALUES},
            scoring="accuracy",
            cv=cross_validator,
            n_jobs=CV_N_JOBS,
            refit=True,
            error_score="raise",
            verbose=1,
        ),
        "Cosine KNN": GridSearchCV(
            estimator=KNeighborsClassifier(
                metric="cosine",
                weights="distance",
                n_jobs=CV_N_JOBS,
            ),
            param_grid={"n_neighbors": KNN_NEIGHBOR_COUNTS},
            scoring="accuracy",
            cv=cross_validator,
            n_jobs=CV_N_JOBS,
            refit=True,
            error_score="raise",
            verbose=1,
        ),
    }

    for name, search in candidates.items():
        print(f"\nTuning {name} with stratified {CV_FOLDS}-fold CV...")
        started_at = time.perf_counter()
        search.fit(features, labels)
        print(
            f"{name}: CV accuracy={search.best_score_:.4f}, "
            f"parameters={search.best_params_}, "
            f"elapsed={time.perf_counter() - started_at:.1f}s"
        )
    return candidates


def _class_score_matrix(estimator: Any, features: np.ndarray) -> np.ndarray:
    if hasattr(estimator, "decision_function"):
        scores = np.asarray(estimator.decision_function(features))
    elif hasattr(estimator, "predict_proba"):
        scores = np.asarray(estimator.predict_proba(features))
    else:
        raise TypeError(
            f"{type(estimator).__name__} cannot provide class scores for top-5 ranking."
        )
    if scores.ndim != 2 or scores.shape[1] != len(estimator.classes_):
        raise ValueError(
            f"Unexpected score matrix shape {scores.shape} from "
            f"{type(estimator).__name__}."
        )
    return scores


def _top_k_accuracy(
    labels: np.ndarray, class_scores: np.ndarray, k: int = 5
) -> float:
    if class_scores.shape[0] != len(labels):
        raise ValueError("Score matrix rows do not match the number of labels.")
    top_k = min(k, class_scores.shape[1])
    top_indices = np.argpartition(class_scores, -top_k, axis=1)[:, -top_k:]
    return float(np.mean(np.any(top_indices == labels[:, np.newaxis], axis=1)))


def _per_class_report(
    labels: np.ndarray,
    predictions: np.ndarray,
    class_folders: list[str],
    display_names: dict[str, str],
) -> tuple[pd.DataFrame, np.ndarray]:
    matrix = confusion_matrix(labels, predictions, labels=np.arange(len(class_folders)))
    rows: list[dict[str, object]] = []
    for class_index, folder_name in enumerate(class_folders):
        true_positive = int(matrix[class_index, class_index])
        support = int(matrix[class_index, :].sum())
        predicted_count = int(matrix[:, class_index].sum())
        precision = true_positive / predicted_count if predicted_count else 0.0
        recall = true_positive / support if support else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        )
        rows.append(
            {
                "folder_name": folder_name,
                "display_name": display_names[folder_name],
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "support": support,
            }
        )
    return pd.DataFrame(rows), matrix


def _top_confusions(
    matrix: np.ndarray,
    class_folders: list[str],
    display_names: dict[str, str],
) -> pd.DataFrame:
    pairs: list[dict[str, object]] = []
    for left_index in range(len(class_folders)):
        for right_index in range(left_index + 1, len(class_folders)):
            left_to_right = int(matrix[left_index, right_index])
            right_to_left = int(matrix[right_index, left_index])
            total = left_to_right + right_to_left
            if total:
                pairs.append(
                    {
                        "player_a_folder": class_folders[left_index],
                        "player_a": display_names[class_folders[left_index]],
                        "player_b_folder": class_folders[right_index],
                        "player_b": display_names[class_folders[right_index]],
                        "a_misclassified_as_b": left_to_right,
                        "b_misclassified_as_a": right_to_left,
                        "total_confusions": total,
                    }
                )
    pairs.sort(
        key=lambda row: (
            -int(row["total_confusions"]),
            str(row["player_a"]).casefold(),
            str(row["player_b"]).casefold(),
        )
    )
    return pd.DataFrame(
        pairs[:20],
        columns=[
            "player_a_folder",
            "player_a",
            "player_b_folder",
            "player_b",
            "a_misclassified_as_b",
            "b_misclassified_as_a",
            "total_confusions",
        ],
    )


def train_and_evaluate() -> None:
    (
        X_train,
        y_train,
        X_test,
        y_test,
        class_folders,
        display_names,
    ), label_encoder = _load_training_data()
    print(
        f"Loaded {len(X_train)} training rows and {len(X_test)} test rows "
        f"across {len(class_folders)} players."
    )
    searches = _search_candidates(X_train, y_train)

    comparison_rows: list[dict[str, object]] = []
    test_predictions: dict[str, np.ndarray] = {}
    for name, search in searches.items():
        estimator = search.best_estimator_
        predictions = estimator.predict(X_test)
        scores = _class_score_matrix(estimator, X_test)
        test_predictions[name] = predictions
        comparison_rows.append(
            {
                "model": name,
                "best_parameters": str(search.best_params_),
                "cv_accuracy": float(search.best_score_),
                "test_top1_accuracy": float(accuracy_score(y_test, predictions)),
                "test_top5_accuracy": _top_k_accuracy(y_test, scores),
                "test_macro_f1": float(
                    f1_score(
                        y_test,
                        predictions,
                        labels=np.arange(len(class_folders)),
                        average="macro",
                        zero_division=0,
                    )
                ),
            }
        )

    comparison = pd.DataFrame(comparison_rows).sort_values(
        ["cv_accuracy", "model"], ascending=[False, True], ignore_index=True
    )
    print("\nClassifier comparison (model selection uses CV accuracy):")
    print(comparison.to_string(index=False, float_format=lambda value: f"{value:.4f}"))

    best_name = str(comparison.iloc[0]["model"])
    best_search = searches[best_name]
    best_predictions = test_predictions[best_name]
    per_class, matrix = _per_class_report(
        y_test, best_predictions, class_folders, display_names
    )
    confusions = _top_confusions(matrix, class_folders, display_names)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(MODEL_COMPARISON_PATH, index=False)
    per_class.to_csv(PER_CLASS_METRICS_PATH, index=False)
    confusions.to_csv(TOP_CONFUSIONS_PATH, index=False)
    joblib.dump(best_search.best_estimator_, MODEL_PATH, compress=3)
    joblib.dump(label_encoder, LABEL_ENCODER_PATH, compress=3)

    print(
        f"\nSelected {best_name} using CV accuracy "
        f"({best_search.best_score_:.4f}); it was refit on all training rows."
    )
    print(f"Model: {MODEL_PATH}")
    print(f"Label encoder: {LABEL_ENCODER_PATH}")
    print(f"Comparison: {MODEL_COMPARISON_PATH}")
    print(f"Per-class metrics: {PER_CLASS_METRICS_PATH}")
    print(f"Top confusions: {TOP_CONFUSIONS_PATH}")
    print("\nTop confused player pairs:")
    if confusions.empty:
        print("No player pairs were confused on the test set.")
    else:
        print(confusions.to_string(index=False))


if __name__ == "__main__":
    train_and_evaluate()
