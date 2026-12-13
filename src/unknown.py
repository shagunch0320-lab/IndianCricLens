"""Calibrate Unknown rejection using train-only leave-players-out validation."""

from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from src.config import (
    CV_FOLDS,
    FINAL_SETTINGS_PATH,
    RANDOM_SEED,
    REPORTS_DIR,
    UNKNOWN_CURVE_POINTS,
    UNKNOWN_CALIBRATION_PATH,
    UNKNOWN_HOLDOUT_PLAYERS,
    UNKNOWN_PLOT_PATH,
    UNKNOWN_THRESHOLD_CANDIDATES,
    UNKNOWN_TRADEOFF_PATH,
)
from src.experiment_utils import (
    class_score_matrix,
    class_probability_matrix,
    flip_test_features,
    load_dataset,
    load_flipped_embeddings,
    load_joblib,
    make_classifier,
    prepare_training_rows,
    require_new_outputs,
)


def _known_oof_scores(
    features: np.ndarray,
    labels: np.ndarray,
    flipped: np.ndarray | None,
    settings: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    splits = StratifiedKFold(
        n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_SEED
    )
    max_probabilities = np.empty(len(labels), dtype=np.float64)
    predictions = np.empty(len(labels), dtype=np.int64)

    for fold_number, (fit_indices, validation_indices) in enumerate(
        splits.split(features, labels), start=1
    ):
        fit_flipped = flipped[fit_indices] if flipped is not None else None
        x_fit, y_fit = prepare_training_rows(
            features[fit_indices],
            labels[fit_indices],
            fit_flipped,
            use_cleaning=bool(settings["use_cleaning"]),
            cleaning_threshold=settings["cleaning_threshold"],
            use_flip_augmentation=bool(settings["use_flip_augmentation"]),
        )
        estimator = make_classifier(
            str(settings["model_name"]),
            settings["parameters"],
            probability=str(settings["model_name"]) == "RBF SVM",
        )
        estimator.fit(x_fit, y_fit)
        x_validation = features[validation_indices]
        if settings["use_flip_augmentation"]:
            if flipped is None:
                raise RuntimeError("Final settings require flip embeddings, but none were loaded.")
            x_validation = flip_test_features(
                x_validation, flipped[validation_indices]
            )
        decision_scores = class_score_matrix(estimator, x_validation)
        probabilities = class_probability_matrix(estimator, x_validation)
        best_columns = np.argmax(decision_scores, axis=1)
        predictions[validation_indices] = estimator.classes_[best_columns]
        max_probabilities[validation_indices] = np.max(probabilities, axis=1)
        print(
            f"Known-face CV fold {fold_number}/{CV_FOLDS}: "
            f"{len(validation_indices)} validation rows."
        )
    return max_probabilities, predictions


def _threshold_table(
    known_scores: np.ndarray,
    known_labels: np.ndarray,
    known_predictions: np.ndarray,
    unknown_scores: np.ndarray,
) -> pd.DataFrame:
    observed_scores = np.concatenate((known_scores, unknown_scores))
    quantile_thresholds = np.quantile(
        observed_scores, np.linspace(0.0, 1.0, UNKNOWN_CURVE_POINTS)
    )
    thresholds = sorted(
        set(float(value) for value in quantile_thresholds)
        | set(float(value) for value in UNKNOWN_THRESHOLD_CANDIDATES)
    )
    rows: list[dict[str, float]] = []
    correct = known_predictions == known_labels
    for threshold in thresholds:
        accepted_known = known_scores >= threshold
        rejected_unknown = unknown_scores < threshold
        correct_accepted = accepted_known & correct
        accepted_count = int(accepted_known.sum())
        correct_count = int(correct_accepted.sum())
        known_correct_accept_rate = float(correct_count / len(known_scores))
        unknown_rejection_rate = float(rejected_unknown.mean())
        harmonic_tradeoff_score = (
            2.0
            * known_correct_accept_rate
            * unknown_rejection_rate
            / (known_correct_accept_rate + unknown_rejection_rate)
            if known_correct_accept_rate + unknown_rejection_rate
            else 0.0
        )
        rows.append(
            {
                "threshold": threshold,
                "known_acceptance_rate": float(accepted_known.mean()),
                "known_accuracy_when_accepted": (
                    float(correct_count / accepted_count) if accepted_count else 0.0
                ),
                "known_correct_accept_rate": known_correct_accept_rate,
                "unknown_rejection_rate": unknown_rejection_rate,
                "harmonic_tradeoff_score": harmonic_tradeoff_score,
            }
        )
    return pd.DataFrame(rows).sort_values("threshold", ignore_index=True)


def _plot_tradeoff(
    table: pd.DataFrame, selected_threshold: float, output_path: Path
) -> None:
    figure, axis = plt.subplots(figsize=(8, 6))
    axis.plot(
        table["known_correct_accept_rate"],
        table["unknown_rejection_rate"],
        marker="o",
        markersize=3,
        label="Train/CV thresholds",
    )
    selected_row = table.iloc[
        (table["threshold"] - selected_threshold).abs().argmin()
    ]
    axis.scatter(
        [selected_row["known_correct_accept_rate"]],
        [selected_row["unknown_rejection_rate"]],
        color="#c44e52",
        s=70,
        label=f"Selected threshold = {selected_threshold:.4f}",
        zorder=3,
    )
    axis.set(
        xlabel="Known faces correctly accepted (fraction of all known faces)",
        ylabel="Unknown faces rejected (fraction of held-out unknown faces)",
        title="Unknown rejection trade-off (train-only calibration)",
        xlim=(0, 1),
        ylim=(0, 1),
    )
    axis.grid(alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(figure)


def calibrate_unknown_threshold() -> None:
    outputs = [UNKNOWN_TRADEOFF_PATH, UNKNOWN_PLOT_PATH, UNKNOWN_CALIBRATION_PATH]
    require_new_outputs(outputs)
    started_at = time.perf_counter()
    dataset = load_dataset()
    settings = load_joblib(FINAL_SETTINGS_PATH, "Final model settings")
    flipped_all = (
        load_flipped_embeddings(dataset)
        if settings["use_flip_augmentation"]
        else None
    )

    train_indices = dataset.train_indices
    train_labels = dataset.labels[train_indices]
    train_features = dataset.embeddings[train_indices]
    train_flipped = flipped_all[train_indices] if flipped_all is not None else None
    classes = sorted(int(value) for value in np.unique(train_labels))
    holdout_count = min(UNKNOWN_HOLDOUT_PLAYERS, len(classes) - 1)
    if holdout_count < 1:
        raise ValueError("At least two training classes are required for Unknown calibration.")
    unknown_classes = set(random.Random(RANDOM_SEED).sample(classes, holdout_count))
    unknown_mask = np.isin(train_labels, list(unknown_classes))
    known_mask = ~unknown_mask
    known_features = train_features[known_mask]
    known_labels = train_labels[known_mask]
    known_flipped = train_flipped[known_mask] if train_flipped is not None else None
    unknown_features = train_features[unknown_mask]
    unknown_flipped = train_flipped[unknown_mask] if train_flipped is not None else None

    print(
        f"Leave-players-out calibration: {len(unknown_classes)} unknown players "
        f"({len(unknown_features)} train faces); "
        f"{len(np.unique(known_labels))} known players."
    )
    known_scores, known_predictions = _known_oof_scores(
        known_features, known_labels, known_flipped, settings
    )

    known_training_features, known_training_labels = prepare_training_rows(
        known_features,
        known_labels,
        known_flipped,
        use_cleaning=bool(settings["use_cleaning"]),
        cleaning_threshold=settings["cleaning_threshold"],
        use_flip_augmentation=bool(settings["use_flip_augmentation"]),
    )
    unknown_model = make_classifier(
        str(settings["model_name"]),
        settings["parameters"],
        probability=str(settings["model_name"]) == "RBF SVM",
    )
    unknown_model.fit(known_training_features, known_training_labels)
    if settings["use_flip_augmentation"]:
        if unknown_flipped is None:
            raise RuntimeError("Final settings require flip embeddings, but none were loaded.")
        unknown_features = flip_test_features(unknown_features, unknown_flipped)
    unknown_score_matrix = class_probability_matrix(
        unknown_model, unknown_features
    )
    unknown_scores = np.max(unknown_score_matrix, axis=1)

    table = _threshold_table(
        known_scores, known_labels, known_predictions, unknown_scores
    )
    selected_row = table.sort_values(
        ["harmonic_tradeoff_score", "threshold"],
        ascending=[False, False],
        kind="stable",
    ).iloc[0]
    selected_threshold = float(selected_row["threshold"])
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(UNKNOWN_TRADEOFF_PATH, index=False)
    _plot_tradeoff(table, selected_threshold, UNKNOWN_PLOT_PATH)
    summary = {
        "threshold": selected_threshold,
        "confidence_type": "maximum calibrated class probability",
        "selection_rule": (
            "Maximize the harmonic mean of known-correct-accept rate and unknown "
            "rejection rate on train-only out-of-fold known samples and "
            "leave-players-out train samples; ties prefer the higher threshold."
        ),
        "known_players": int(len(np.unique(known_labels))),
        "unknown_players": [
            dataset.display_names[dataset.class_folders[class_index]]
            for class_index in sorted(unknown_classes)
        ],
        "known_oof_faces": int(len(known_labels)),
        "unknown_train_faces": int(len(unknown_features)),
        "known_oof_accuracy_before_rejection": float(
            np.mean(known_predictions == known_labels)
        ),
        "selected_tradeoff": {
            key: float(selected_row[key])
            for key in (
                "known_acceptance_rate",
                "known_accuracy_when_accepted",
                "known_correct_accept_rate",
                "unknown_rejection_rate",
                "harmonic_tradeoff_score",
            )
        },
        "folds": int(CV_FOLDS),
        "random_seed": int(RANDOM_SEED),
        "runtime_seconds": time.perf_counter() - started_at,
    }
    with UNKNOWN_CALIBRATION_PATH.open("w", encoding="utf-8") as summary_file:
        json.dump(summary, summary_file, indent=2)
        summary_file.write("\n")

    print("\nUnknown threshold trade-off:")
    print(table.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(
        f"\nSelected threshold={selected_threshold:.4f}; known correct-accept="
        f"{selected_row['known_correct_accept_rate']:.4f}, unknown rejection="
        f"{selected_row['unknown_rejection_rate']:.4f}."
    )
    print(f"Trade-off CSV: {UNKNOWN_TRADEOFF_PATH}")
    print(f"Trade-off chart: {UNKNOWN_PLOT_PATH}")
    print(f"Calibration summary: {UNKNOWN_CALIBRATION_PATH}")
    print(f"Calibration runtime: {summary['runtime_seconds']:.1f}s.")


if __name__ == "__main__":
    calibrate_unknown_threshold()
