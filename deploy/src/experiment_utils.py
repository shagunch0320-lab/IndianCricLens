"""Shared data and model helpers for the project experiments."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import torch
import torch.nn.functional as functional
from facenet_pytorch import InceptionResnetV1
from PIL import Image, ImageOps, UnidentifiedImageError
from sklearn.calibration import CalibratedClassifierCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import SVC
from torchvision import transforms

from src.config import (
    BATCH_SIZE,
    DATA_DIR,
    DEVICE,
    EMBEDDING_NORMALIZATION_MEAN,
    EMBEDDING_NORMALIZATION_STD,
    EMBEDDING_METADATA_PATH,
    EMBEDDINGS_PATH,
    FACENET_PRETRAINED_WEIGHTS,
    FLIPPED_EMBEDDINGS_PATH,
    IMAGE_SIZE,
    MIN_TRAIN_FACES_AFTER_CLEANING,
    PROBABILITY_CALIBRATION_FOLDS,
    REFERENCE_EMBEDDINGS_PATH,
    SVC_CACHE_SIZE_MB,
    SPLIT_MANIFEST_PATH,
)

METADATA_FIELDS = ("image_path", "folder_name", "display_name", "split")


@dataclass
class FaceDataset:
    embeddings: np.ndarray
    labels: np.ndarray
    metadata: list[dict[str, str]]
    train_indices: np.ndarray
    test_indices: np.ndarray
    class_folders: list[str]
    display_names: dict[str, str]
    label_encoder: LabelEncoder


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Required file not found: {path}")
    with path.open(newline="", encoding="utf-8") as csv_file:
        reader = csv.DictReader(csv_file)
        if reader.fieldnames is None:
            raise ValueError(f"CSV has no header: {path}")
        return list(reader)


def load_dataset() -> FaceDataset:
    if not EMBEDDINGS_PATH.is_file():
        raise FileNotFoundError(
            f"FaceNet embeddings are missing: {EMBEDDINGS_PATH}. "
            "Run the embedding phase first."
        )
    metadata = read_csv_rows(EMBEDDING_METADATA_PATH)
    split_rows = read_csv_rows(SPLIT_MANIFEST_PATH)
    for path, rows in (
        (EMBEDDING_METADATA_PATH, metadata),
        (SPLIT_MANIFEST_PATH, split_rows),
    ):
        for line_number, row in enumerate(rows, start=2):
            if any(not row.get(field) for field in METADATA_FIELDS):
                raise ValueError(
                    f"{path} row {line_number} is missing required face metadata."
                )
    if len(metadata) != len(split_rows):
        raise ValueError(
            f"Embedding metadata has {len(metadata)} rows but the split manifest "
            f"has {len(split_rows)}."
        )
    for line_number, (metadata_row, split_row) in enumerate(
        zip(metadata, split_rows), start=2
    ):
        if any(metadata_row[field] != split_row[field] for field in METADATA_FIELDS):
            raise ValueError(
                f"Embedding metadata and split manifest differ at row {line_number}."
            )
        if metadata_row["split"] not in {"train", "test"}:
            raise ValueError(
                f"Unsupported split {metadata_row['split']!r} at row {line_number}."
            )

    embeddings = np.load(EMBEDDINGS_PATH, allow_pickle=False)
    if embeddings.ndim != 2 or embeddings.shape[0] != len(metadata):
        raise ValueError(
            f"Embedding shape {embeddings.shape} does not match {len(metadata)} metadata rows."
        )
    if not np.isfinite(embeddings).all():
        raise ValueError(f"Embedding array contains NaN or infinity: {EMBEDDINGS_PATH}")

    train_indices = np.asarray(
        [index for index, row in enumerate(metadata) if row["split"] == "train"],
        dtype=np.int64,
    )
    test_indices = np.asarray(
        [index for index, row in enumerate(metadata) if row["split"] == "test"],
        dtype=np.int64,
    )
    if not len(train_indices) or not len(test_indices):
        raise ValueError("Both train and test splits must have at least one row.")

    label_encoder = LabelEncoder()
    train_folders = np.asarray(
        [metadata[index]["folder_name"] for index in train_indices]
    )
    label_encoder.fit(train_folders)
    all_folders = np.asarray([row["folder_name"] for row in metadata])
    try:
        labels = label_encoder.transform(all_folders)
    except ValueError as error:
        raise ValueError("The test split contains a class absent from the train split.") from error

    display_names: dict[str, str] = {}
    for row in metadata:
        previous = display_names.setdefault(row["folder_name"], row["display_name"])
        if previous != row["display_name"]:
            raise ValueError(
                f"Class {row['folder_name']!r} has inconsistent display names."
            )

    return FaceDataset(
        embeddings=embeddings,
        labels=labels,
        metadata=metadata,
        train_indices=train_indices,
        test_indices=test_indices,
        class_folders=list(label_encoder.classes_),
        display_names=display_names,
        label_encoder=label_encoder,
    )


def load_flipped_embeddings(
    dataset: FaceDataset, path: Path = FLIPPED_EMBEDDINGS_PATH
) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(
            f"Flipped embeddings not found: {path}. Run `python -m src.improve` first."
        )
    flipped = np.load(path, allow_pickle=False)
    if flipped.shape != dataset.embeddings.shape:
        raise ValueError(
            f"Flipped embedding shape {flipped.shape} differs from original "
            f"shape {dataset.embeddings.shape}."
        )
    if not np.isfinite(flipped).all():
        raise ValueError(f"Flipped embeddings contain NaN or infinity: {path}")
    return flipped


def load_reference_embeddings(
    path: Path = REFERENCE_EMBEDDINGS_PATH,
) -> tuple[np.ndarray, np.ndarray]:
    if not path.is_file():
        raise FileNotFoundError(
            f"Final train reference embeddings are missing: {path}. "
            "Run `python -m src.package_deploy` to prepare them."
        )
    with np.load(path, allow_pickle=False) as archive:
        if not {"embeddings", "labels"}.issubset(archive.files):
            raise ValueError(
                f"Reference embedding archive must contain 'embeddings' and 'labels': {path}"
            )
        embeddings = archive["embeddings"]
        labels = archive["labels"]
    if embeddings.ndim != 2 or labels.ndim != 1 or len(labels) != len(embeddings):
        raise ValueError(f"Invalid reference embedding shapes in {path}.")
    if not len(embeddings) or not np.isfinite(embeddings).all():
        raise ValueError(f"Reference embeddings are empty or contain non-finite values: {path}")
    return embeddings, labels


def generate_flipped_embeddings(
    dataset: FaceDataset, path: Path = FLIPPED_EMBEDDINGS_PATH
) -> np.ndarray:
    if path.exists():
        return load_flipped_embeddings(dataset, path)

    image_paths: list[Path] = []
    data_root = DATA_DIR.resolve()
    for row_number, row in enumerate(dataset.metadata, start=2):
        image_path = (data_root / row["image_path"]).resolve()
        try:
            image_path.relative_to(data_root)
        except ValueError as error:
            raise ValueError(
                f"Processed image path escapes the data directory at row {row_number}."
            ) from error
        if not image_path.is_file():
            raise FileNotFoundError(
                f"Processed face is missing at metadata row {row_number}: {image_path}"
            )
        image_paths.append(image_path)

    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(
                EMBEDDING_NORMALIZATION_MEAN,
                EMBEDDING_NORMALIZATION_STD,
            ),
        ]
    )
    model = InceptionResnetV1(pretrained=FACENET_PRETRAINED_WEIGHTS).eval().to(DEVICE)
    features: list[np.ndarray] = []

    for start in range(0, len(image_paths), BATCH_SIZE):
        batch_paths = image_paths[start : start + BATCH_SIZE]
        tensors: list[torch.Tensor] = []
        for image_path in batch_paths:
            try:
                with Image.open(image_path) as image:
                    face = ImageOps.mirror(image.convert("RGB"))
            except (UnidentifiedImageError, OSError) as error:
                raise ValueError(
                    f"Could not read preprocessed face for flip augmentation: "
                    f"{image_path}: {error}"
                ) from error
            if face.size != (IMAGE_SIZE, IMAGE_SIZE):
                raise ValueError(
                    f"Preprocessed face {image_path} is {face.size}; expected "
                    f"{IMAGE_SIZE}x{IMAGE_SIZE}."
                )
            tensors.append(transform(face))
        batch = torch.stack(tensors).to(DEVICE)
        with torch.inference_mode():
            batch_embeddings = functional.normalize(model(batch), p=2, dim=1)
        features.append(batch_embeddings.cpu().numpy().astype(np.float32))
        print(f"Computed flipped embeddings for {min(start + len(batch_paths), len(image_paths))}"
              f"/{len(image_paths)} faces.")

    flipped_embeddings = np.concatenate(features, axis=0)
    if flipped_embeddings.shape != dataset.embeddings.shape:
        raise RuntimeError(
            f"Generated flipped embedding shape {flipped_embeddings.shape}; expected "
            f"{dataset.embeddings.shape}."
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, flipped_embeddings)
    print(f"Saved new flipped embeddings to {path}.")
    return flipped_embeddings


def normalize_rows(features: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(features, axis=1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError("Cannot normalize a zero-length face embedding.")
    return features / norms


def class_similarity_scores(
    queries: np.ndarray,
    predicted_labels: np.ndarray,
    reference_embeddings: np.ndarray,
    reference_labels: np.ndarray,
    method: str,
) -> np.ndarray:
    if queries.ndim != 2 or reference_embeddings.ndim != 2:
        raise ValueError("Query and reference embeddings must be two-dimensional.")
    if queries.shape[1] != reference_embeddings.shape[1]:
        raise ValueError("Query and reference embedding dimensions must match.")
    if len(predicted_labels) != len(queries):
        raise ValueError("One predicted class label is required per query.")
    if len(reference_labels) != len(reference_embeddings):
        raise ValueError("One class label is required per reference embedding.")
    if method not in {"nearest_training", "class_centroid"}:
        raise ValueError(f"Unsupported cosine-similarity method: {method!r}")

    normalized_queries = normalize_rows(queries)
    normalized_references = normalize_rows(reference_embeddings)
    scores = np.empty(len(queries), dtype=np.float64)
    for index, class_label in enumerate(predicted_labels):
        class_references = normalized_references[reference_labels == class_label]
        if not len(class_references):
            raise ValueError(
                f"No train reference embeddings for predicted class {class_label}."
            )
        if method == "nearest_training":
            scores[index] = np.max(class_references @ normalized_queries[index])
        else:
            centroid = class_references.mean(axis=0)
            centroid_norm = np.linalg.norm(centroid)
            if centroid_norm == 0:
                raise ValueError(
                    f"Class {class_label} has a zero-length embedding centroid."
                )
            scores[index] = float(
                normalized_queries[index] @ (centroid / centroid_norm)
            )
    return np.clip(scores, -1.0, 1.0)


def flip_test_features(
    features: np.ndarray, flipped_features: np.ndarray
) -> np.ndarray:
    if features.shape != flipped_features.shape:
        raise ValueError("Original and flipped embedding arrays must have matching shapes.")
    return normalize_rows((features + flipped_features) / 2.0)


def outlier_keep_mask(
    features: np.ndarray,
    labels: np.ndarray,
    similarity_threshold: float,
    min_faces: int = MIN_TRAIN_FACES_AFTER_CLEANING,
) -> np.ndarray:
    """Keep faces close to each class median, while preserving the per-class floor."""
    keep = np.ones(len(labels), dtype=bool)
    for class_label in np.unique(labels):
        class_indices = np.flatnonzero(labels == class_label)
        if len(class_indices) <= min_faces:
            continue
        class_features = features[class_indices]
        median_embedding = np.median(class_features, axis=0)
        median_norm = np.linalg.norm(median_embedding)
        similarities = (
            class_features @ (median_embedding / median_norm)
            if median_norm > 0
            else np.zeros(len(class_indices), dtype=np.float32)
        )
        class_keep = similarities >= similarity_threshold
        if class_keep.sum() < min_faces:
            best_indices = np.argsort(similarities)[-min_faces:]
            class_keep = np.zeros(len(class_indices), dtype=bool)
            class_keep[best_indices] = True
        keep[class_indices] = class_keep
    return keep


def prepare_training_rows(
    features: np.ndarray,
    labels: np.ndarray,
    flipped_features: np.ndarray | None,
    *,
    use_cleaning: bool,
    cleaning_threshold: float | None,
    use_flip_augmentation: bool,
) -> tuple[np.ndarray, np.ndarray]:
    keep = np.ones(len(labels), dtype=bool)
    if use_cleaning:
        if cleaning_threshold is None:
            raise ValueError("Outlier cleaning requires a selected cosine threshold.")
        keep = outlier_keep_mask(features, labels, cleaning_threshold)
    clean_features = features[keep]
    clean_labels = labels[keep]
    if use_flip_augmentation:
        if flipped_features is None:
            raise ValueError("Flip augmentation requested without flipped embeddings.")
        clean_flips = flipped_features[keep]
        clean_features = np.concatenate((clean_features, clean_flips), axis=0)
        clean_labels = np.concatenate((clean_labels, clean_labels), axis=0)
    return clean_features, clean_labels


def make_classifier(
    model_name: str,
    parameters: dict[str, Any],
    *,
    probability: bool = False,
) -> Any:
    if model_name == "RBF SVM":
        svm = SVC(
            C=float(parameters["C"]),
            gamma=parameters["gamma"],
            kernel="rbf",
            class_weight="balanced",
            decision_function_shape="ovr",
            cache_size=SVC_CACHE_SIZE_MB,
        )
        if probability:
            return CalibratedClassifierCV(
                estimator=svm,
                method="sigmoid",
                cv=PROBABILITY_CALIBRATION_FOLDS,
                ensemble=False,
            )
        return svm
    if model_name == "Cosine KNN":
        return KNeighborsClassifier(
            n_neighbors=int(parameters["n_neighbors"]),
            metric="cosine",
            weights="distance",
            n_jobs=1,
        )
    raise ValueError(f"Unsupported classifier name: {model_name!r}")


def class_score_matrix(estimator: Any, features: np.ndarray) -> np.ndarray:
    scoring_estimator = estimator
    if not hasattr(scoring_estimator, "decision_function"):
        calibrated = getattr(estimator, "calibrated_classifiers_", None)
        if calibrated:
            scoring_estimator = calibrated[0].estimator
    if hasattr(scoring_estimator, "decision_function"):
        scores = np.asarray(scoring_estimator.decision_function(features))
    elif hasattr(estimator, "predict_proba"):
        scores = np.asarray(estimator.predict_proba(features))
    else:
        raise TypeError(f"{type(estimator).__name__} does not provide class scores.")
    if scores.ndim != 2 or scores.shape[1] != len(estimator.classes_):
        raise ValueError(
            f"Unexpected score shape {scores.shape} from {type(estimator).__name__}."
        )
    return scores


def class_probability_matrix(estimator: Any, features: np.ndarray) -> np.ndarray:
    if hasattr(estimator, "predict_proba"):
        probabilities = np.asarray(estimator.predict_proba(features))
    else:
        probabilities = class_score_matrix(estimator, features)
    if probabilities.ndim != 2 or probabilities.shape[1] != len(estimator.classes_):
        raise ValueError(
            f"Unexpected probability shape {probabilities.shape} "
            f"from {type(estimator).__name__}."
        )
    return probabilities


def class_predictions(estimator: Any, features: np.ndarray) -> np.ndarray:
    scores = class_score_matrix(estimator, features)
    return np.asarray(estimator.classes_)[np.argmax(scores, axis=1)]


def top_k_accuracy(
    labels: np.ndarray, class_scores: np.ndarray, k: int = 5
) -> float:
    if len(labels) != class_scores.shape[0]:
        raise ValueError("Score rows and label count do not match.")
    top_k = min(k, class_scores.shape[1])
    candidates = np.argpartition(class_scores, -top_k, axis=1)[:, -top_k:]
    return float(np.mean(np.any(candidates == labels[:, np.newaxis], axis=1)))


def require_new_outputs(paths: list[Path]) -> None:
    existing = [str(path) for path in paths if path.exists()]
    if existing:
        raise FileExistsError(
            "Refusing to overwrite existing output file(s): " + ", ".join(existing)
        )


def load_joblib(path: Path, label: str) -> Any:
    if not path.is_file():
        raise FileNotFoundError(f"{label} is missing: {path}")
    return joblib.load(path)
