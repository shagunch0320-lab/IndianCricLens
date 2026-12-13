"""Evaluate the deployed classifier and Unknown rejection on held-out test rows."""

from __future__ import annotations

import json

from src.config import (
    FINAL_MODEL_PATH,
    FINAL_PIPELINE_TEST_PATH,
    FINAL_SETTINGS_PATH,
    UNKNOWN_SIMILARITY_METHOD,
    UNKNOWN_SIMILARITY_THRESHOLD,
)
from src.experiment_utils import (
    class_predictions,
    class_similarity_scores,
    flip_test_features,
    load_dataset,
    load_flipped_embeddings,
    load_joblib,
    prepare_training_rows,
)


def evaluate_final_pipeline() -> None:
    if UNKNOWN_SIMILARITY_THRESHOLD is None:
        raise RuntimeError("The configured Unknown similarity threshold is missing.")

    dataset = load_dataset()
    classifier = load_joblib(FINAL_MODEL_PATH, "Final classifier")
    settings = load_joblib(FINAL_SETTINGS_PATH, "Final model settings")
    flipped = (
        load_flipped_embeddings(dataset)
        if settings["use_flip_augmentation"]
        else None
    )

    train_indices = dataset.train_indices
    train_features, train_labels = prepare_training_rows(
        dataset.embeddings[train_indices],
        dataset.labels[train_indices],
        flipped[train_indices] if flipped is not None else None,
        use_cleaning=bool(settings["use_cleaning"]),
        cleaning_threshold=settings["cleaning_threshold"],
        use_flip_augmentation=bool(settings["use_flip_augmentation"]),
    )

    test_indices = dataset.test_indices
    test_features = dataset.embeddings[test_indices]
    test_labels = dataset.labels[test_indices]
    if settings["use_flip_augmentation"]:
        if flipped is None:
            raise RuntimeError("Flip augmentation is enabled but flipped embeddings are missing.")
        test_features = flip_test_features(test_features, flipped[test_indices])

    predictions = class_predictions(classifier, test_features)
    similarities = class_similarity_scores(
        test_features,
        predictions,
        train_features,
        train_labels,
        UNKNOWN_SIMILARITY_METHOD,
    )
    accepted = similarities >= UNKNOWN_SIMILARITY_THRESHOLD
    correct = predictions == test_labels
    accepted_count = int(accepted.sum())
    correct_count = int(correct.sum())
    accepted_correct_count = int((accepted & correct).sum())
    if accepted_count == 0:
        raise RuntimeError("No test faces were accepted; accepted-only accuracy is undefined.")
    if correct_count == 0:
        raise RuntimeError(
            "The classifier correctly predicted no test faces; correct-face rejection "
            "rate is undefined."
        )

    metrics = {
        "model": settings["model_name"],
        "setting": settings["setting"],
        "similarity_method": UNKNOWN_SIMILARITY_METHOD,
        "similarity_threshold": UNKNOWN_SIMILARITY_THRESHOLD,
        "test_rows": int(len(test_indices)),
        "test_rows_used_for_fitting": False,
        "train_reference_rows": int(len(train_features)),
        "accepted_test_faces": accepted_count,
        "classifier_correct_test_faces_before_rejection": correct_count,
        "correct_test_faces_rejected_as_unknown": int(
            (correct & ~accepted).sum()
        ),
        "test_face_acceptance_rate": float(accepted.mean()),
        "top1_accuracy_among_accepted_faces": float(
            accepted_correct_count / accepted_count
        ),
        "overall_top1_accuracy_unknown_counts_as_wrong": float(
            accepted_correct_count / len(test_indices)
        ),
        "correctly_classified_test_face_rejection_rate": float(
            (correct & ~accepted).sum() / correct_count
        ),
    }

    FINAL_PIPELINE_TEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    with FINAL_PIPELINE_TEST_PATH.open("w", encoding="utf-8") as report_file:
        json.dump(metrics, report_file, indent=2)
        report_file.write("\n")

    print("Final pipeline test results:")
    print(f"Test rows: {metrics['test_rows']}")
    print(f"Accepted: {accepted_count}/{len(test_indices)} "
          f"({metrics['test_face_acceptance_rate']:.2%})")
    print(
        "Top-1 among accepted: "
        f"{metrics['top1_accuracy_among_accepted_faces']:.2%}"
    )
    print(
        "Overall top-1 (Unknown counts as wrong): "
        f"{metrics['overall_top1_accuracy_unknown_counts_as_wrong']:.2%}"
    )
    print(
        "Correct classifier predictions rejected: "
        f"{metrics['correctly_classified_test_face_rejection_rate']:.2%}"
    )
    print(f"Saved report to {FINAL_PIPELINE_TEST_PATH}")


if __name__ == "__main__":
    evaluate_final_pipeline()
