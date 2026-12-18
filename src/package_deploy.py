"""Prepare a minimal Streamlit deployment bundle from existing trained artifacts."""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np

from src.config import (
    CLASS_DISPLAY_NAMES_PATH,
    FINAL_LABEL_ENCODER_PATH,
    FINAL_MODEL_PATH,
    FINAL_SETTINGS_PATH,
    PROJECT_ROOT,
    REFERENCE_EMBEDDINGS_PATH,
)
from src.experiment_utils import (
    load_dataset,
    load_flipped_embeddings,
    load_joblib,
    prepare_training_rows,
)

DEPLOY_DIR = PROJECT_ROOT / "deploy"
MAX_GIT_BLOB_SIZE = 100 * 1024 * 1024
SOURCE_MODULES = (
    "__init__.py",
    "config.py",
    "experiment_utils.py",
    "predict.py",
)
MODEL_ARTIFACTS = (
    FINAL_MODEL_PATH,
    FINAL_LABEL_ENCODER_PATH,
    CLASS_DISPLAY_NAMES_PATH,
    FINAL_SETTINGS_PATH,
    REFERENCE_EMBEDDINGS_PATH,
)


def create_reference_artifact() -> None:
    dataset = load_dataset()
    settings = load_joblib(FINAL_SETTINGS_PATH, "Final model settings")
    flipped = (
        load_flipped_embeddings(dataset)
        if settings["use_flip_augmentation"]
        else None
    )
    train_indices = dataset.train_indices
    features, labels = prepare_training_rows(
        dataset.embeddings[train_indices],
        dataset.labels[train_indices],
        flipped[train_indices] if flipped is not None else None,
        use_cleaning=bool(settings["use_cleaning"]),
        cleaning_threshold=settings["cleaning_threshold"],
        use_flip_augmentation=bool(settings["use_flip_augmentation"]),
    )
    classifier = load_joblib(FINAL_MODEL_PATH, "Final classifier")
    if not np.array_equal(np.unique(labels), np.asarray(classifier.classes_)):
        raise ValueError(
            "Generated train references do not match the deployed classifier classes."
        )
    REFERENCE_EMBEDDINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with REFERENCE_EMBEDDINGS_PATH.open("wb") as archive_file:
        np.savez_compressed(
            archive_file,
            embeddings=features.astype(np.float32, copy=False),
            labels=labels,
        )
    print(
        f"Created {len(features)} train-only references at "
        f"{REFERENCE_EMBEDDINGS_PATH}."
    )


def _copy_file(source: Path, destination: Path) -> None:
    if not source.is_file():
        raise FileNotFoundError(f"Deployment input file is missing: {source}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)


def package_deployment() -> None:
    create_reference_artifact()
    for pycache_directory in (
        DEPLOY_DIR / "__pycache__",
        DEPLOY_DIR / "src" / "__pycache__",
    ):
        if pycache_directory.is_dir():
            shutil.rmtree(pycache_directory)

    app_path = PROJECT_ROOT / "app.py"
    deploy_source = DEPLOY_DIR / "src"
    deploy_models = DEPLOY_DIR / "models"
    _copy_file(app_path, DEPLOY_DIR / "app.py")

    for module_name in SOURCE_MODULES:
        _copy_file(PROJECT_ROOT / "src" / module_name, deploy_source / module_name)
    for artifact in MODEL_ARTIFACTS:
        if artifact.stat().st_size >= MAX_GIT_BLOB_SIZE:
            raise ValueError(
                f"Deployment artifact exceeds 100 MiB and needs Git LFS: {artifact}"
            )
        _copy_file(artifact, deploy_models / artifact.name)
    _copy_file(
        PROJECT_ROOT / "requirements-deploy.txt",
        DEPLOY_DIR / "requirements.txt",
    )

    print(f"Deployment bundle created at {DEPLOY_DIR}.")
    for artifact in MODEL_ARTIFACTS:
        deployed_artifact = deploy_models / artifact.name
        print(f"{deployed_artifact.stat().st_size} bytes: {deployed_artifact}")


if __name__ == "__main__":
    package_deployment()
