"""Measure model accuracy as the number of represented players increases."""

from __future__ import annotations

import random
import time
from collections import defaultdict
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import (
    FINAL_SETTINGS_PATH,
    REPORTS_DIR,
    SCALING_PLAYER_COUNTS,
    SCALING_PLOT_PATH,
    SCALING_RESULTS_PATH,
    SCALING_SEEDS,
)
from src.experiment_utils import (
    class_score_matrix,
    flip_test_features,
    load_dataset,
    load_flipped_embeddings,
    load_joblib,
    make_classifier,
    prepare_training_rows,
    require_new_outputs,
    top_k_accuracy,
)


def _selected_subsets(
    class_folders: list[str], player_count: int | None, seed: int
) -> list[str]:
    if player_count is None or player_count >= len(class_folders):
        return class_folders
    return sorted(random.Random(seed).sample(class_folders, player_count))


def _run_one(
    dataset: Any,
    settings: dict[str, Any],
    flipped: np.ndarray | None,
    selected_folders: list[str],
) -> tuple[float, float]:
    folder_to_label = {
        folder_name: index
        for index, folder_name in enumerate(dataset.class_folders)
    }
    selected_labels = np.asarray(
        sorted(folder_to_label[folder] for folder in selected_folders),
        dtype=np.int64,
    )
    train_mask = np.isin(dataset.labels[dataset.train_indices], selected_labels)
    test_mask = np.isin(dataset.labels[dataset.test_indices], selected_labels)
    train_indices = dataset.train_indices[train_mask]
    test_indices = dataset.test_indices[test_mask]

    label_mapping = {old_label: new_label for new_label, old_label in enumerate(selected_labels)}
    y_train = np.asarray(
        [label_mapping[int(label)] for label in dataset.labels[train_indices]],
        dtype=np.int64,
    )
    y_test = np.asarray(
        [label_mapping[int(label)] for label in dataset.labels[test_indices]],
        dtype=np.int64,
    )
    x_train = dataset.embeddings[train_indices]
    x_test = dataset.embeddings[test_indices]
    flipped_train = flipped[train_indices] if flipped is not None else None
    fit_features, fit_labels = prepare_training_rows(
        x_train,
        y_train,
        flipped_train,
        use_cleaning=bool(settings["use_cleaning"]),
        cleaning_threshold=settings["cleaning_threshold"],
        use_flip_augmentation=bool(settings["use_flip_augmentation"]),
    )
    estimator = make_classifier(
        str(settings["model_name"]), settings["parameters"], probability=False
    )
    estimator.fit(fit_features, fit_labels)

    if settings["use_flip_augmentation"]:
        if flipped is None:
            raise RuntimeError("Final settings require flip embeddings, but none were loaded.")
        x_test = flip_test_features(x_test, flipped[test_indices])
    predictions = estimator.predict(x_test)
    scores = class_score_matrix(estimator, x_test)
    return (
        float(np.mean(predictions == y_test)),
        top_k_accuracy(y_test, scores),
    )


def _plot_results(results: pd.DataFrame) -> None:
    figure, axis = plt.subplots(figsize=(8, 6))
    for metric, standard_deviation, label, color in (
        ("top1_mean", "top1_std", "Top-1 accuracy", "#4c72b0"),
        ("top5_mean", "top5_std", "Top-5 accuracy", "#dd8452"),
    ):
        axis.errorbar(
            results["players"],
            results[metric],
            yerr=results[standard_deviation],
            marker="o",
            capsize=4,
            label=label,
            color=color,
        )
    axis.set(
        xlabel="Number of represented players",
        ylabel="Accuracy",
        title="Face identification accuracy vs. class count",
        ylim=(0, 1),
    )
    axis.set_xticks(results["players"], results["subset"])
    axis.grid(alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(SCALING_PLOT_PATH, dpi=160, bbox_inches="tight")
    plt.close(figure)


def run_scaling_experiment() -> None:
    require_new_outputs([SCALING_RESULTS_PATH, SCALING_PLOT_PATH])
    started_at = time.perf_counter()
    dataset = load_dataset()
    settings = load_joblib(FINAL_SETTINGS_PATH, "Final model settings")
    flipped = (
        load_flipped_embeddings(dataset)
        if settings["use_flip_augmentation"]
        else None
    )
    run_results: dict[str, list[tuple[float, float]]] = defaultdict(list)

    for player_count in SCALING_PLAYER_COUNTS:
        subset_label = "all" if player_count is None else str(player_count)
        requested_count = (
            len(dataset.class_folders)
            if player_count is None
            else min(player_count, len(dataset.class_folders))
        )
        for seed in SCALING_SEEDS:
            selected = _selected_subsets(dataset.class_folders, player_count, seed)
            top1, top5 = _run_one(dataset, settings, flipped, selected)
            run_results[subset_label].append((top1, top5))
            print(
                f"Players={subset_label:>3}, seed={seed}: "
                f"top-1={top1:.4f}, top-5={top5:.4f}"
            )
        if len(selected) != requested_count:
            raise RuntimeError(
                f"Requested {requested_count} players but selected {len(selected)}."
            )

    summary_rows: list[dict[str, Any]] = []
    for player_count in SCALING_PLAYER_COUNTS:
        subset_label = "all" if player_count is None else str(player_count)
        values = np.asarray(run_results[subset_label], dtype=np.float64)
        actual_count = (
            len(dataset.class_folders)
            if player_count is None
            else min(player_count, len(dataset.class_folders))
        )
        summary_rows.append(
            {
                "subset": subset_label,
                "players": actual_count,
                "runs": len(values),
                "top1_mean": float(values[:, 0].mean()),
                "top1_std": float(values[:, 0].std(ddof=1)),
                "top5_mean": float(values[:, 1].mean()),
                "top5_std": float(values[:, 1].std(ddof=1)),
            }
        )
    results = pd.DataFrame(summary_rows)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    results.to_csv(SCALING_RESULTS_PATH, index=False)
    _plot_results(results)
    print("\nScaling experiment summary:")
    print(results.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"Results CSV: {SCALING_RESULTS_PATH}")
    print(f"Line chart: {SCALING_PLOT_PATH}")
    print(f"Scaling runtime: {time.perf_counter() - started_at:.1f}s.")


if __name__ == "__main__":
    run_scaling_experiment()
