"""Fit the CV-selected final configuration on train rows and report test metrics."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from src.config import (
    CLASS_DISPLAY_NAMES_PATH,
    CONFUSION_MATRIX_PLOT_PATH,
    CONFUSION_MATRIX_PLAYERS,
    FINAL_LABEL_ENCODER_PATH,
    FINAL_METRICS_PATH,
    FINAL_MODEL_PATH,
    FINAL_PER_CLASS_METRICS_PATH,
    FINAL_TOP_CONFUSIONS_PATH,
    FINAL_SETTINGS_PATH,
    F1_BEST_WORST_PLOT_PATH,
    IMPROVEMENT_RESULTS_PATH,
    IMPROVEMENT_SELECTION_PATH,
    KNN_CLEAR_CV_MARGIN,
    REPORTS_DIR,
    TOP_CONFUSED_PAIRS,
)
from src.experiment_utils import (
    class_score_matrix,
    flip_test_features,
    load_dataset,
    load_flipped_embeddings,
    make_classifier,
    class_predictions,
    prepare_training_rows,
    read_csv_rows,
    require_new_outputs,
    top_k_accuracy,
)


def _choose_final_configuration() -> dict[str, Any]:
    if not IMPROVEMENT_SELECTION_PATH.is_file():
        raise FileNotFoundError(
            f"Improvement selection is missing: {IMPROVEMENT_SELECTION_PATH}. "
            "Run `python -m src.improve` first."
        )
    if not IMPROVEMENT_RESULTS_PATH.is_file():
        raise FileNotFoundError(
            f"Improvement CV results are missing: {IMPROVEMENT_RESULTS_PATH}."
        )
    selection = json.loads(IMPROVEMENT_SELECTION_PATH.read_text(encoding="utf-8"))
    results = read_csv_rows(IMPROVEMENT_RESULTS_PATH)
    setting = selection["setting"]
    setting_rows = [row for row in results if row["setting"] == setting]
    rbf_rows = [row for row in setting_rows if row["model"] == "RBF SVM"]
    knn_rows = [row for row in setting_rows if row["model"] == "Cosine KNN"]
    if not rbf_rows or not knn_rows:
        raise ValueError(f"Improvement results are incomplete for setting {setting!r}.")
    rbf_row = rbf_rows[0]
    knn_row = knn_rows[0]
    rbf_accuracy = float(rbf_row["cv_accuracy"])
    knn_accuracy = float(knn_row["cv_accuracy"])

    if knn_accuracy >= rbf_accuracy + KNN_CLEAR_CV_MARGIN:
        chosen = knn_row
        reason = (
            f"Cosine KNN exceeded RBF SVM CV accuracy by at least "
            f"{KNN_CLEAR_CV_MARGIN:.3f}."
        )
    else:
        chosen = rbf_row
        reason = (
            "RBF SVM selected because Cosine KNN was not clearly better "
            f"(CV margin={knn_accuracy - rbf_accuracy:.4f})."
        )
    threshold = (
        float(chosen["cleaning_threshold"])
        if chosen["cleaning_threshold"] not in {"", "None", "nan"}
        else None
    )
    return {
        "setting": setting,
        "model_name": chosen["model"],
        "parameters": json.loads(chosen["best_parameters"]),
        "use_cleaning": setting in {"cleaning_only", "cleaning_and_flip"},
        "cleaning_threshold": threshold,
        "use_flip_augmentation": chosen["flip_augmentation"].lower() == "true",
        "cv_accuracy": float(chosen["cv_accuracy"]),
        "cv_accuracy_std": float(chosen["cv_accuracy_std"]),
        "rbf_cv_accuracy": rbf_accuracy,
        "knn_cv_accuracy": knn_accuracy,
        "selection_reason": reason,
        "training_scope": "train split only; test split excluded from fitting",
    }


def _per_class_metrics(
    labels: np.ndarray,
    predictions: np.ndarray,
    class_folders: list[str],
    display_names: dict[str, str],
) -> tuple[pd.DataFrame, np.ndarray]:
    matrix = confusion_matrix(labels, predictions, labels=np.arange(len(class_folders)))
    rows: list[dict[str, Any]] = []
    for index, folder_name in enumerate(class_folders):
        true_positive = int(matrix[index, index])
        support = int(matrix[index].sum())
        predicted_count = int(matrix[:, index].sum())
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


def _plot_f1_best_worst(metrics: pd.DataFrame, path: Path) -> None:
    ordered = metrics.sort_values(["f1", "display_name"], kind="stable")
    worst = ordered.head(20).sort_values("f1")
    best = ordered.tail(20).sort_values("f1")
    figure, axes = plt.subplots(1, 2, figsize=(14, 9), sharex=True)
    axes[0].barh(worst["display_name"], worst["f1"], color="#c44e52")
    axes[0].set_title("20 lowest-F1 players")
    axes[1].barh(best["display_name"], best["f1"], color="#4c9f70")
    axes[1].set_title("20 highest-F1 players")
    for axis in axes:
        axis.set_xlim(0, 1)
        axis.set_xlabel("F1 score")
        axis.grid(axis="x", alpha=0.25)
    figure.tight_layout()
    figure.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(figure)


def _plot_selected_confusion_matrix(
    labels: np.ndarray,
    predictions: np.ndarray,
    dataset: Any,
    path: Path,
) -> None:
    missing_players = [
        folder for folder in CONFUSION_MATRIX_PLAYERS
        if folder not in dataset.class_folders
    ]
    if missing_players:
        raise ValueError(
            "Configured confusion-matrix players are absent from the dataset: "
            + ", ".join(missing_players)
        )
    selected_labels = np.asarray(
        [dataset.class_folders.index(folder) for folder in CONFUSION_MATRIX_PLAYERS],
        dtype=np.int64,
    )
    matrix = confusion_matrix(labels, predictions, labels=selected_labels)
    display_names = [
        dataset.display_names[folder] for folder in CONFUSION_MATRIX_PLAYERS
    ]
    figure, axis = plt.subplots(figsize=(12, 10))
    image = axis.imshow(matrix, interpolation="nearest", cmap="Blues")
    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    positions = np.arange(len(display_names))
    axis.set_xticks(positions)
    axis.set_xticklabels(display_names, rotation=90, fontsize=8)
    axis.set_yticks(positions)
    axis.set_yticklabels(display_names, fontsize=8)
    axis.set(
        xlabel="Predicted player",
        ylabel="True player",
        title="Confusion matrix for 15 selected players",
    )
    figure.tight_layout()
    figure.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(figure)


def _top_confused_pairs(
    labels: np.ndarray,
    predictions: np.ndarray,
    class_folders: list[str],
    display_names: dict[str, str],
) -> pd.DataFrame:
    matrix = confusion_matrix(
        labels, predictions, labels=np.arange(len(class_folders))
    )
    pairs: list[dict[str, Any]] = []
    for first in range(len(class_folders)):
        for second in range(first + 1, len(class_folders)):
            first_to_second = int(matrix[first, second])
            second_to_first = int(matrix[second, first])
            total = first_to_second + second_to_first
            if total:
                pairs.append(
                    {
                        "player_1": display_names[class_folders[first]],
                        "player_2": display_names[class_folders[second]],
                        "player_1_misclassified_as_player_2": first_to_second,
                        "player_2_misclassified_as_player_1": second_to_first,
                        "total_confusions": total,
                    }
                )
    pairs.sort(
        key=lambda pair: (
            -int(pair["total_confusions"]),
            str(pair["player_1"]),
            str(pair["player_2"]),
        )
    )
    return pd.DataFrame(pairs[:TOP_CONFUSED_PAIRS])


def train_final_model() -> None:
    outputs = [
        FINAL_MODEL_PATH,
        FINAL_LABEL_ENCODER_PATH,
        CLASS_DISPLAY_NAMES_PATH,
        FINAL_SETTINGS_PATH,
        FINAL_METRICS_PATH,
        FINAL_PER_CLASS_METRICS_PATH,
        FINAL_TOP_CONFUSIONS_PATH,
        F1_BEST_WORST_PLOT_PATH,
        CONFUSION_MATRIX_PLOT_PATH,
    ]
    require_new_outputs(outputs)
    started_at = time.perf_counter()
    dataset = load_dataset()
    settings = _choose_final_configuration()
    flipped = (
        load_flipped_embeddings(dataset)
        if settings["use_flip_augmentation"]
        else None
    )
    train_indices = dataset.train_indices
    test_indices = dataset.test_indices
    x_train = dataset.embeddings[train_indices]
    y_train = dataset.labels[train_indices]
    flip_train = flipped[train_indices] if flipped is not None else None
    fit_features, fit_labels = prepare_training_rows(
        x_train,
        y_train,
        flip_train,
        use_cleaning=settings["use_cleaning"],
        cleaning_threshold=settings["cleaning_threshold"],
        use_flip_augmentation=settings["use_flip_augmentation"],
    )

    estimator = make_classifier(
        settings["model_name"],
        settings["parameters"],
        probability=settings["model_name"] == "RBF SVM",
    )
    print(
        f"Fitting {settings['model_name']} for {settings['setting']} on "
        f"{len(fit_labels)} train-only rows (CV accuracy={settings['cv_accuracy']:.4f})."
    )
    estimator.fit(fit_features, fit_labels)

    x_test = dataset.embeddings[test_indices]
    y_test = dataset.labels[test_indices]
    if settings["use_flip_augmentation"]:
        if flipped is None:
            raise RuntimeError("Flip augmentation selected without loaded flip embeddings.")
        x_test = flip_test_features(x_test, flipped[test_indices])
    scores = class_score_matrix(estimator, x_test)
    predictions = class_predictions(estimator, x_test)
    top1 = float(accuracy_score(y_test, predictions))
    top5 = top_k_accuracy(y_test, scores)
    macro_f1 = float(
        f1_score(
            y_test,
            predictions,
            labels=np.arange(len(dataset.class_folders)),
            average="macro",
            zero_division=0,
        )
    )
    per_class, _ = _per_class_metrics(
        y_test,
        predictions,
        dataset.class_folders,
        dataset.display_names,
    )
    top_confusions = _top_confused_pairs(
        y_test,
        predictions,
        dataset.class_folders,
        dataset.display_names,
    )
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    _plot_f1_best_worst(per_class, F1_BEST_WORST_PLOT_PATH)
    _plot_selected_confusion_matrix(
        y_test,
        predictions,
        dataset,
        CONFUSION_MATRIX_PLOT_PATH,
    )

    runtime_seconds = time.perf_counter() - started_at
    metrics = {
        "model": settings["model_name"],
        "setting": settings["setting"],
        "hyperparameters": settings["parameters"],
        "cv_accuracy": settings["cv_accuracy"],
        "cv_accuracy_std": settings["cv_accuracy_std"],
        "test_top1_accuracy": top1,
        "test_top5_accuracy": top5,
        "test_macro_f1": macro_f1,
        "test_prediction_basis": (
            "RBF SVM decision-function ranking; calibrated probabilities are used "
            "for confidence and Unknown rejection."
        ),
        "train_rows_before_cleaning": int(len(train_indices)),
        "train_rows_used": int(len(fit_labels)),
        "test_rows": int(len(test_indices)),
        "players": int(len(dataset.class_folders)),
        "test_rows_used_for_fitting": False,
        "runtime_seconds": runtime_seconds,
    }

    for path in outputs:
        path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(estimator, FINAL_MODEL_PATH, compress=3)
    joblib.dump(dataset.label_encoder, FINAL_LABEL_ENCODER_PATH, compress=3)
    joblib.dump(dataset.display_names, CLASS_DISPLAY_NAMES_PATH, compress=3)
    joblib.dump(settings, FINAL_SETTINGS_PATH, compress=3)
    per_class.to_csv(FINAL_PER_CLASS_METRICS_PATH, index=False)
    top_confusions.to_csv(FINAL_TOP_CONFUSIONS_PATH, index=False)
    with FINAL_METRICS_PATH.open("w", encoding="utf-8") as metrics_file:
        json.dump(metrics, metrics_file, indent=2)
        metrics_file.write("\n")

    print(
        f"Final test metrics: top-1={top1:.4f}, top-5={top5:.4f}, "
        f"macro F1={macro_f1:.4f}."
    )
    print(f"Final model saved to {FINAL_MODEL_PATH}")
    print(f"Final metrics saved to {FINAL_METRICS_PATH}")
    print(f"Per-class metrics saved to {FINAL_PER_CLASS_METRICS_PATH}")
    print(f"Most-confused pairs saved to {FINAL_TOP_CONFUSIONS_PATH}")
    print(f"F1 chart saved to {F1_BEST_WORST_PLOT_PATH}")
    print(f"Selected-player confusion matrix saved to {CONFUSION_MATRIX_PLOT_PATH}")
    print(f"Training and evaluation runtime: {runtime_seconds:.1f}s.")


if __name__ == "__main__":
    train_final_model()
