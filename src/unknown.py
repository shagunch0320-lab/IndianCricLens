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
    MIN_KNOWN_FACE_ACCEPTANCE,
    RANDOM_SEED,
    REPORTS_DIR,
    UNKNOWN_CURVE_POINTS,
    UNKNOWN_CALIBRATION_PATH,
    UNKNOWN_HOLDOUT_PLAYERS,
    UNKNOWN_PLOT_PATH,
    UNKNOWN_SIMILARITY_THRESHOLD_CANDIDATES,
    UNKNOWN_TRADEOFF_PATH,
)
from src.experiment_utils import (
    class_predictions,
    class_similarity_scores,
    flip_test_features,
    load_dataset,
    load_flipped_embeddings,
    load_joblib,
    make_classifier,
    prepare_training_rows,
)


def _known_oof_scores(
    features: np.ndarray,
    labels: np.ndarray,
    flipped: np.ndarray | None,
    settings: dict[str, Any],
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    splits = StratifiedKFold(
        n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_SEED
    )
    methods = ("nearest_training", "class_centroid")
    scores = {
        method: np.empty(len(labels), dtype=np.float64) for method in methods
    }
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
            probability=False,
        )
        estimator.fit(x_fit, y_fit)
        x_validation = features[validation_indices]
        if settings["use_flip_augmentation"]:
            if flipped is None:
                raise RuntimeError("Final settings require flip embeddings, but none were loaded.")
            x_validation = flip_test_features(
                x_validation, flipped[validation_indices]
            )
        fold_predictions = class_predictions(estimator, x_validation)
        predictions[validation_indices] = fold_predictions
        for method in methods:
            scores[method][validation_indices] = class_similarity_scores(
                x_validation,
                fold_predictions,
                x_fit,
                y_fit,
                method,
            )
        print(
            f"Known-face CV fold {fold_number}/{CV_FOLDS}: "
            f"{len(validation_indices)} validation rows."
        )
    return scores, predictions


def _threshold_table(
    known_scores: dict[str, np.ndarray],
    known_labels: np.ndarray,
    known_predictions: np.ndarray,
    unknown_scores: dict[str, np.ndarray],
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    correct = known_predictions == known_labels
    max_known_rejections = int(
        np.floor((1.0 - MIN_KNOWN_FACE_ACCEPTANCE) * len(known_predictions))
    )
    for method in known_scores:
        method_known_scores = known_scores[method]
        method_unknown_scores = unknown_scores[method]
        observed_scores = np.concatenate(
            (method_known_scores, method_unknown_scores)
        )
        quantile_thresholds = np.quantile(
            observed_scores, np.linspace(0.0, 1.0, UNKNOWN_CURVE_POINTS)
        )
        coverage_threshold = np.sort(method_known_scores)[max_known_rejections]
        thresholds = sorted(
            set(float(value) for value in quantile_thresholds)
            | set(float(value) for value in UNKNOWN_SIMILARITY_THRESHOLD_CANDIDATES)
            | {float(coverage_threshold)}
        )
        for threshold in thresholds:
            accepted_known = method_known_scores >= threshold
            rejected_unknown = method_unknown_scores < threshold
            correct_accepted = accepted_known & correct
            accepted_count = int(accepted_known.sum())
            correct_count = int(correct_accepted.sum())
            rows.append(
                {
                    "similarity_method": method,
                    "threshold": threshold,
                    "known_acceptance_rate": float(accepted_known.mean()),
                    "known_accuracy_when_accepted": (
                        float(correct_count / accepted_count)
                        if accepted_count
                        else 0.0
                    ),
                    "known_correct_accept_rate": float(
                        correct_count / len(method_known_scores)
                    ),
                    "unknown_rejection_rate": float(rejected_unknown.mean()),
                }
            )
    return pd.DataFrame(rows).sort_values("threshold", ignore_index=True)


def _plot_tradeoff(
    table: pd.DataFrame,
    selected_method: str,
    selected_threshold: float,
    output_path: Path,
) -> None:
    figure, axis = plt.subplots(figsize=(8, 6))
    for method, method_table in table.groupby("similarity_method", sort=True):
        curve = method_table.sort_values("known_acceptance_rate")
        axis.plot(
            curve["known_acceptance_rate"],
            curve["unknown_rejection_rate"],
            marker="o",
            markersize=3,
            label=method.replace("_", " "),
        )
    selected_row = table[
        (table["similarity_method"] == selected_method)
        & np.isclose(table["threshold"], selected_threshold)
    ].iloc[0]
    axis.scatter(
        [selected_row["known_acceptance_rate"]],
        [selected_row["unknown_rejection_rate"]],
        color="#c44e52",
        s=70,
        label=f"Selected: {selected_method}, {selected_threshold:.4f}",
        zorder=3,
    )
    axis.set(
        xlabel="Known-face acceptance rate",
        ylabel="Unknown faces rejected (fraction of held-out unknown faces)",
        title="Cosine-similarity rejection trade-off (train-only calibration)",
        xlim=(0, 1),
        ylim=(0, 1),
    )
    axis.grid(alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(figure)


def calibrate_unknown_threshold() -> None:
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
        probability=False,
    )
    unknown_model.fit(known_training_features, known_training_labels)
    if settings["use_flip_augmentation"]:
        if unknown_flipped is None:
            raise RuntimeError("Final settings require flip embeddings, but none were loaded.")
        unknown_features = flip_test_features(unknown_features, unknown_flipped)
    unknown_predictions = class_predictions(unknown_model, unknown_features)
    unknown_scores = {
        method: class_similarity_scores(
            unknown_features,
            unknown_predictions,
            known_training_features,
            known_training_labels,
            method,
        )
        for method in known_scores
    }

    table = _threshold_table(
        known_scores, known_labels, known_predictions, unknown_scores
    )
    method_selections: dict[str, dict[str, float]] = {}
    for method, method_table in table.groupby("similarity_method", sort=True):
        eligible = method_table[
            method_table["known_acceptance_rate"] >= MIN_KNOWN_FACE_ACCEPTANCE
        ]
        if eligible.empty:
            raise RuntimeError(
                f"No {method} threshold meets the "
                f"{MIN_KNOWN_FACE_ACCEPTANCE:.0%} known-acceptance requirement."
            )
        selected = eligible.sort_values(
            [
                "unknown_rejection_rate",
                "known_accuracy_when_accepted",
                "threshold",
            ],
            ascending=[False, False, False],
            kind="stable",
        ).iloc[0]
        method_selections[method] = {
            "threshold": float(selected["threshold"]),
            "known_acceptance_rate": float(selected["known_acceptance_rate"]),
            "known_accuracy_when_accepted": float(
                selected["known_accuracy_when_accepted"]
            ),
            "known_correct_accept_rate": float(
                selected["known_correct_accept_rate"]
            ),
            "unknown_rejection_rate": float(selected["unknown_rejection_rate"]),
        }

    selected_method = max(
        method_selections,
        key=lambda method: (
            method_selections[method]["unknown_rejection_rate"],
            method_selections[method]["known_accuracy_when_accepted"],
            method_selections[method]["known_acceptance_rate"],
            method == "nearest_training",
        ),
    )
    selected_threshold = method_selections[selected_method]["threshold"]
    selected_row = table[
        (table["similarity_method"] == selected_method)
        & np.isclose(table["threshold"], selected_threshold)
    ].iloc[0]
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(UNKNOWN_TRADEOFF_PATH, index=False)
    _plot_tradeoff(table, selected_method, selected_threshold, UNKNOWN_PLOT_PATH)
    summary = {
        "similarity_method": selected_method,
        "threshold": selected_threshold,
        "similarity_definition": (
            "Cosine similarity from the flip-averaged query embedding to the "
            "nearest augmented train embedding or the normalized class centroid "
            "of the SVM-predicted class."
        ),
        "selection_rule": (
            f"Require at least {MIN_KNOWN_FACE_ACCEPTANCE:.0%} known-face acceptance; "
            "select the method/threshold with the greatest unknown rejection rate, "
            "then prefer higher accepted-known accuracy and coverage."
        ),
        "minimum_known_face_acceptance": MIN_KNOWN_FACE_ACCEPTANCE,
        "method_results": method_selections,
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
                "threshold",
                "known_acceptance_rate",
                "known_accuracy_when_accepted",
                "known_correct_accept_rate",
                "unknown_rejection_rate",
            )
        },
        "folds": int(CV_FOLDS),
        "random_seed": int(RANDOM_SEED),
        "runtime_seconds": time.perf_counter() - started_at,
    }
    with UNKNOWN_CALIBRATION_PATH.open("w", encoding="utf-8") as summary_file:
        json.dump(summary, summary_file, indent=2)
        summary_file.write("\n")

    print("\nSelected operating points:")
    print(
        pd.DataFrame.from_dict(method_selections, orient="index").to_string(
            float_format=lambda value: f"{value:.4f}"
        )
    )
    print(
        f"\nSelected {selected_method} threshold={selected_threshold:.4f}; "
        f"known acceptance={selected_row['known_acceptance_rate']:.4f}, "
        f"unknown rejection={selected_row['unknown_rejection_rate']:.4f}."
    )
    print(f"Trade-off CSV: {UNKNOWN_TRADEOFF_PATH}")
    print(f"Trade-off chart: {UNKNOWN_PLOT_PATH}")
    print(f"Calibration summary: {UNKNOWN_CALIBRATION_PATH}")
    print(f"Calibration runtime: {summary['runtime_seconds']:.1f}s.")


if __name__ == "__main__":
    calibrate_unknown_threshold()
