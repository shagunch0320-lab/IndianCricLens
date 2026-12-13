"""Compare train-only outlier cleaning and flip augmentation variants."""

from __future__ import annotations

import itertools
import json
import time
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold

from src.config import (
    CV_FOLDS,
    IMPROVEMENT_KNN_NEIGHBOR_COUNTS,
    IMPROVEMENT_RESULTS_PATH,
    IMPROVEMENT_RBF_GAMMA_VALUES,
    IMPROVEMENT_SELECTION_PATH,
    IMPROVEMENT_SVM_C_VALUES,
    MIN_TRAIN_FACES_AFTER_CLEANING,
    OUTLIER_SIMILARITY_THRESHOLDS,
    RANDOM_SEED,
    REPORTS_DIR,
)
from src.experiment_utils import (
    FaceDataset,
    class_score_matrix,
    flip_test_features,
    generate_flipped_embeddings,
    load_dataset,
    make_classifier,
    prepare_training_rows,
    require_new_outputs,
    top_k_accuracy,
)

SETTINGS = (
    ("baseline", False, False),
    ("cleaning_only", True, False),
    ("flip_only", False, True),
    ("cleaning_and_flip", True, True),
)
MODEL_NAMES = ("RBF SVM", "Cosine KNN")
SETTING_COMPLEXITY = {name: index for index, (name, _, _) in enumerate(SETTINGS)}


def _parameter_grid(model_name: str) -> list[dict[str, Any]]:
    if model_name == "RBF SVM":
        return [
            {"C": c_value, "gamma": gamma}
            for c_value, gamma in itertools.product(
                IMPROVEMENT_SVM_C_VALUES, IMPROVEMENT_RBF_GAMMA_VALUES
            )
        ]
    return [
        {"n_neighbors": neighbors}
        for neighbors in IMPROVEMENT_KNN_NEIGHBOR_COUNTS
    ]


def _cv_accuracy(
    model_name: str,
    parameters: dict[str, Any],
    train_features: np.ndarray,
    train_labels: np.ndarray,
    flipped_train_features: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]],
    *,
    use_cleaning: bool,
    cleaning_threshold: float | None,
    use_flip: bool,
) -> tuple[float, float]:
    scores: list[float] = []
    for fold_number, (fit_indices, validation_indices) in enumerate(folds, start=1):
        x_fit, y_fit = prepare_training_rows(
            train_features[fit_indices],
            train_labels[fit_indices],
            flipped_train_features[fit_indices],
            use_cleaning=use_cleaning,
            cleaning_threshold=cleaning_threshold,
            use_flip_augmentation=use_flip,
        )
        x_validation = train_features[validation_indices]
        if use_flip:
            x_validation = flip_test_features(
                x_validation, flipped_train_features[validation_indices]
            )
        estimator = make_classifier(model_name, parameters)
        estimator.fit(x_fit, y_fit)
        score = float(accuracy_score(train_labels[validation_indices], estimator.predict(x_validation)))
        scores.append(score)
        print(
            f"  {model_name}, fold {fold_number}/{len(folds)}, "
            f"params={parameters}, cleaning={cleaning_threshold}: accuracy={score:.4f}"
        )
    return float(np.mean(scores)), float(np.std(scores))


def _select_setting(
    dataset: FaceDataset,
    flipped_embeddings: np.ndarray,
) -> tuple[list[dict[str, object]], dict[str, object]]:
    train_indices = dataset.train_indices
    train_features = dataset.embeddings[train_indices]
    train_labels = dataset.labels[train_indices]
    flipped_train = flipped_embeddings[train_indices]
    folds = list(
        StratifiedKFold(
            n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_SEED
        ).split(train_features, train_labels)
    )
    records: list[dict[str, object]] = []
    cleaning_thresholds: dict[str, float] = {}
    best_cleaning_scores: dict[
        str, tuple[float, float, dict[str, Any], float]
    ] = {}

    for model_name in MODEL_NAMES:
        candidates: list[tuple[float, float, dict[str, Any], float]] = []
        for threshold in OUTLIER_SIMILARITY_THRESHOLDS:
            for parameters in _parameter_grid(model_name):
                accuracy, deviation = _cv_accuracy(
                    model_name,
                    parameters,
                    train_features,
                    train_labels,
                    flipped_train,
                    folds,
                    use_cleaning=True,
                    cleaning_threshold=threshold,
                    use_flip=False,
                )
                candidates.append((accuracy, deviation, parameters, threshold))
        best = max(candidates, key=lambda row: (row[0], -row[3]))
        best_cleaning_scores[model_name] = best
        cleaning_thresholds[model_name] = best[3]
        print(
            f"Selected {model_name} cleaning threshold {best[3]:.2f} "
            f"from train-only CV (accuracy={best[0]:.4f})."
        )

    for setting_name, use_cleaning, use_flip in SETTINGS:
        for model_name in MODEL_NAMES:
            if setting_name == "cleaning_only":
                accuracy, deviation, parameters, threshold = best_cleaning_scores[
                    model_name
                ]
            else:
                threshold = cleaning_thresholds.get(model_name) if use_cleaning else None
                candidates = [
                    (
                        *_cv_accuracy(
                            model_name,
                            parameters,
                            train_features,
                            train_labels,
                            flipped_train,
                            folds,
                            use_cleaning=use_cleaning,
                            cleaning_threshold=threshold,
                            use_flip=use_flip,
                        ),
                        parameters,
                    )
                    for parameters in _parameter_grid(model_name)
                ]
                accuracy, deviation, parameters = max(
                    candidates, key=lambda row: row[0]
                )

            records.append(
                {
                    "setting": setting_name,
                    "model": model_name,
                    "cleaning_threshold": threshold,
                    "flip_augmentation": use_flip,
                    "best_parameters": json.dumps(parameters, sort_keys=True),
                    "cv_accuracy": accuracy,
                    "cv_accuracy_std": deviation,
                }
            )

    selected_record = max(
        records,
        key=lambda row: (
            float(row["cv_accuracy"]),
            -SETTING_COMPLEXITY[str(row["setting"])],
            1 if row["model"] == "RBF SVM" else 0,
        ),
    )
    selection = {
        "setting": selected_record["setting"],
        "model": selected_record["model"],
        "use_cleaning": selected_record["setting"]
        in {"cleaning_only", "cleaning_and_flip"},
        "cleaning_threshold": selected_record["cleaning_threshold"],
        "use_flip_augmentation": selected_record["flip_augmentation"],
        "best_parameters": json.loads(str(selected_record["best_parameters"])),
        "cv_accuracy": selected_record["cv_accuracy"],
        "selection_basis": "highest stratified CV accuracy on training rows",
        "hyperparameter_search": (
            "The Phase 4 CV-selected C=10 was fixed; gamma, KNN k, and cleaning "
            "thresholds were selected by stratified train-only CV."
        ),
        "min_train_faces_after_cleaning": MIN_TRAIN_FACES_AFTER_CLEANING,
    }
    return records, selection


def _evaluate_test_settings(
    dataset: FaceDataset,
    flipped_embeddings: np.ndarray,
    records: list[dict[str, object]],
) -> None:
    train_indices = dataset.train_indices
    test_indices = dataset.test_indices
    x_train = dataset.embeddings[train_indices]
    y_train = dataset.labels[train_indices]
    flip_train = flipped_embeddings[train_indices]
    x_test = dataset.embeddings[test_indices]
    y_test = dataset.labels[test_indices]
    flip_test = flipped_embeddings[test_indices]

    for row in records:
        model_name = str(row["model"])
        setting = str(row["setting"])
        threshold = (
            float(row["cleaning_threshold"])
            if row["cleaning_threshold"] is not None
            else None
        )
        use_cleaning = setting in {"cleaning_only", "cleaning_and_flip"}
        use_flip = bool(row["flip_augmentation"])
        parameters = json.loads(str(row["best_parameters"]))
        fit_features, fit_labels = prepare_training_rows(
            x_train,
            y_train,
            flip_train,
            use_cleaning=use_cleaning,
            cleaning_threshold=threshold,
            use_flip_augmentation=use_flip,
        )
        estimator = make_classifier(model_name, parameters)
        estimator.fit(fit_features, fit_labels)
        evaluation_features = (
            flip_test_features(x_test, flip_test) if use_flip else x_test
        )
        predictions = estimator.predict(evaluation_features)
        scores = class_score_matrix(estimator, evaluation_features)
        row["test_top1_accuracy"] = float(accuracy_score(y_test, predictions))
        row["test_top5_accuracy"] = top_k_accuracy(y_test, scores)
        row["test_macro_f1"] = float(
            f1_score(
                y_test,
                predictions,
                labels=np.arange(len(dataset.class_folders)),
                average="macro",
                zero_division=0,
            )
        )


def run_improvement_experiment() -> None:
    require_new_outputs([IMPROVEMENT_RESULTS_PATH, IMPROVEMENT_SELECTION_PATH])
    dataset = load_dataset()
    flipped_embeddings = generate_flipped_embeddings(dataset)
    started_at = time.perf_counter()
    print(
        f"Loaded {len(dataset.train_indices)} train rows and "
        f"{len(dataset.test_indices)} held-out test rows. "
        f"Computing CV with {CV_FOLDS} stratified folds."
    )
    records, selection = _select_setting(dataset, flipped_embeddings)
    _evaluate_test_settings(dataset, flipped_embeddings, records)

    results = pd.DataFrame(records).sort_values(
        ["cv_accuracy", "setting", "model"],
        ascending=[False, True, True],
        ignore_index=True,
    )
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    results.to_csv(IMPROVEMENT_RESULTS_PATH, index=False)
    with IMPROVEMENT_SELECTION_PATH.open("w", encoding="utf-8") as selection_file:
        json.dump(selection, selection_file, indent=2)
        selection_file.write("\n")

    print("\nImprovement comparison:")
    print(
        results.to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        )
    )
    print(
        f"\nAdopted by train-only CV: {selection['setting']} with "
        f"{selection['model']} (CV accuracy={selection['cv_accuracy']:.4f})."
    )
    print(
        f"Improvement results saved to {IMPROVEMENT_RESULTS_PATH}; "
        f"selection saved to {IMPROVEMENT_SELECTION_PATH}."
    )
    print(f"Experiment runtime: {time.perf_counter() - started_at:.1f}s.")


if __name__ == "__main__":
    run_improvement_experiment()
