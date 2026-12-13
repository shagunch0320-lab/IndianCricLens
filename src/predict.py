"""Predict player identities for all faces in a single image."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as functional
from facenet_pytorch import InceptionResnetV1, MTCNN
from PIL import Image, ImageDraw, ImageOps, UnidentifiedImageError
from torchvision import transforms

from src.config import (
    CLASS_DISPLAY_NAMES_PATH,
    DEFAULT_TOP_K,
    DETECTOR_DEVICE,
    DEVICE,
    EMBEDDING_NORMALIZATION_MEAN,
    EMBEDDING_NORMALIZATION_STD,
    FACENET_PRETRAINED_WEIGHTS,
    FACE_DETECTION_CONFIDENCE,
    FINAL_LABEL_ENCODER_PATH,
    FINAL_MODEL_PATH,
    FINAL_SETTINGS_PATH,
    IMAGE_SIZE,
    MAX_PREDICT_IMAGE_SIDE,
    UNKNOWN_SIMILARITY_METHOD,
    UNKNOWN_SIMILARITY_THRESHOLD,
    UNKNOWN_SIMILARITY_THRESHOLD_MAX,
    UNKNOWN_SIMILARITY_THRESHOLD_MIN,
)
from src.experiment_utils import (
    class_probability_matrix,
    class_similarity_scores,
    class_score_matrix,
    load_joblib,
    load_dataset,
    load_flipped_embeddings,
    prepare_training_rows,
)


@dataclass
class PredictionRuntime:
    detector: MTCNN
    embedding_model: InceptionResnetV1
    classifier: Any
    label_encoder: Any
    display_names: dict[str, str]
    settings: dict[str, Any]
    transform: Any
    reference_embeddings: np.ndarray
    reference_labels: np.ndarray


def load_runtime() -> PredictionRuntime:
    classifier = load_joblib(FINAL_MODEL_PATH, "Final classifier")
    label_encoder = load_joblib(FINAL_LABEL_ENCODER_PATH, "Final label encoder")
    display_names = load_joblib(CLASS_DISPLAY_NAMES_PATH, "Class display-name mapping")
    settings = load_joblib(FINAL_SETTINGS_PATH, "Final model settings")
    if not hasattr(classifier, "predict_proba"):
        raise ValueError(
            "The deployed classifier does not provide probabilities. "
            "Retrain the final model with calibrated confidence scores."
        )
    dataset = load_dataset()
    flipped_all = (
        load_flipped_embeddings(dataset)
        if settings["use_flip_augmentation"]
        else None
    )
    train_indices = dataset.train_indices
    reference_embeddings, reference_labels = prepare_training_rows(
        dataset.embeddings[train_indices],
        dataset.labels[train_indices],
        flipped_all[train_indices] if flipped_all is not None else None,
        use_cleaning=bool(settings["use_cleaning"]),
        cleaning_threshold=settings["cleaning_threshold"],
        use_flip_augmentation=bool(settings["use_flip_augmentation"]),
    )
    detector = MTCNN(keep_all=True, device=DETECTOR_DEVICE)
    embedding_model = InceptionResnetV1(
        pretrained=FACENET_PRETRAINED_WEIGHTS
    ).eval().to(torch.device(DEVICE))
    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(
                EMBEDDING_NORMALIZATION_MEAN,
                EMBEDDING_NORMALIZATION_STD,
            ),
        ]
    )
    return PredictionRuntime(
        detector=detector,
        embedding_model=embedding_model,
        classifier=classifier,
        label_encoder=label_encoder,
        display_names=display_names,
        settings=settings,
        transform=transform,
        reference_embeddings=reference_embeddings,
        reference_labels=reference_labels,
    )


def load_image(image_path: Path) -> Image.Image:
    if not image_path.is_file():
        raise FileNotFoundError(f"Image file does not exist: {image_path}")
    try:
        with Image.open(image_path) as image:
            image.verify()
        with Image.open(image_path) as image:
            return ImageOps.exif_transpose(image).convert("RGB")
    except (UnidentifiedImageError, OSError) as error:
        raise ValueError(f"Could not read image {image_path}: {error}") from error


def _embed_face(face: Image.Image, runtime: PredictionRuntime) -> np.ndarray:
    if face.size != (IMAGE_SIZE, IMAGE_SIZE):
        face = face.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.LANCZOS)
    if runtime.settings["use_flip_augmentation"]:
        inference_faces = [face, ImageOps.mirror(face)]
    else:
        inference_faces = [face]
    batch = torch.stack([runtime.transform(image) for image in inference_faces]).to(
        torch.device(DEVICE)
    )
    with torch.inference_mode():
        embeddings = functional.normalize(runtime.embedding_model(batch), p=2, dim=1)
        if len(inference_faces) == 2:
            averaged = embeddings.mean(dim=0, keepdim=True)
            embeddings = functional.normalize(averaged, p=2, dim=1)
    return embeddings[0].cpu().numpy().astype(np.float32)


def identify_faces(
    image: Image.Image,
    runtime: PredictionRuntime,
    *,
    threshold: float | None = None,
    top_k: int = DEFAULT_TOP_K,
) -> tuple[Image.Image, list[dict[str, Any]]]:
    if top_k < 1:
        raise ValueError("top_k must be at least 1.")
    if threshold is None:
        threshold = UNKNOWN_SIMILARITY_THRESHOLD
    if threshold is None:
        raise RuntimeError(
            "Unknown similarity threshold is not configured. "
            "Run `python -m src.unknown` first."
        )
    if not UNKNOWN_SIMILARITY_THRESHOLD_MIN <= threshold <= UNKNOWN_SIMILARITY_THRESHOLD_MAX:
        raise ValueError(
            "The cosine-similarity threshold must be between "
            f"{UNKNOWN_SIMILARITY_THRESHOLD_MIN} and "
            f"{UNKNOWN_SIMILARITY_THRESHOLD_MAX}."
        )

    original = ImageOps.exif_transpose(image).convert("RGB")
    working = original.copy()
    longest_side = max(working.size)
    scale = min(1.0, MAX_PREDICT_IMAGE_SIDE / longest_side)
    if scale < 1.0:
        working = working.resize(
            (
                max(1, round(working.width * scale)),
                max(1, round(working.height * scale)),
            ),
            Image.Resampling.LANCZOS,
        )
    scale_x = original.width / working.width
    scale_y = original.height / working.height

    boxes, probabilities = runtime.detector.detect(working)
    results: list[dict[str, Any]] = []
    if boxes is None or probabilities is None:
        return original, results

    for box, detection_probability in zip(boxes, probabilities):
        if (
            detection_probability is None
            or float(detection_probability) < FACE_DETECTION_CONFIDENCE
        ):
            continue
        left, top, right, bottom = (float(value) for value in box)
        x1 = max(0, min(working.width, int(round(left))))
        y1 = max(0, min(working.height, int(round(top))))
        x2 = max(0, min(working.width, int(round(right))))
        y2 = max(0, min(working.height, int(round(bottom))))
        if x2 <= x1 or y2 <= y1:
            continue
        face = working.crop((x1, y1, x2, y2)).resize(
            (IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.LANCZOS
        )
        face_embedding = _embed_face(face, runtime)
        score_matrix = class_score_matrix(
            runtime.classifier, face_embedding[np.newaxis, :]
        )
        probability_matrix = class_probability_matrix(
            runtime.classifier, face_embedding[np.newaxis, :]
        )
        class_ids = np.asarray(runtime.classifier.classes_)
        score_vector = score_matrix[0]
        best_index = int(np.argmax(score_vector))
        predicted_class = int(class_ids[best_index])
        predicted_index = int(np.flatnonzero(class_ids == predicted_class)[0])
        confidence = float(probability_matrix[0, predicted_index])
        similarity_score = float(
            class_similarity_scores(
                face_embedding[np.newaxis, :],
                np.asarray([predicted_class]),
                runtime.reference_embeddings,
                runtime.reference_labels,
                UNKNOWN_SIMILARITY_METHOD,
            )[0]
        )
        candidate_indices = np.argsort(score_vector)[::-1][: min(top_k, len(class_ids))]

        candidates: list[dict[str, Any]] = []
        for candidate_index in candidate_indices:
            class_id = int(class_ids[candidate_index])
            folder_name = str(runtime.label_encoder.inverse_transform([class_id])[0])
            candidates.append(
                {
                    "display_name": runtime.display_names[folder_name],
                    "confidence": float(probability_matrix[0, candidate_index]),
                }
            )
        predicted_folder = str(runtime.label_encoder.inverse_transform([predicted_class])[0])
        predicted_name = (
            runtime.display_names[predicted_folder]
            if similarity_score >= threshold
            else "Unknown"
        )
        bbox = (
            int(round(x1 * scale_x)),
            int(round(y1 * scale_y)),
            int(round(x2 * scale_x)),
            int(round(y2 * scale_y)),
        )
        results.append(
            {
                "face_index": len(results) + 1,
                "predicted_name": predicted_name,
                "confidence": confidence,
                "cosine_similarity": similarity_score,
                "similarity_method": UNKNOWN_SIMILARITY_METHOD,
                "bbox": bbox,
                "candidates": candidates,
                "detection_confidence": float(detection_probability),
            }
        )
    return original, results


def annotate_image(
    image: Image.Image, predictions: list[dict[str, Any]]
) -> Image.Image:
    annotated = image.copy()
    draw = ImageDraw.Draw(annotated)
    line_width = max(2, round(max(annotated.size) / 400))
    for prediction in predictions:
        bbox = prediction["bbox"]
        draw.rectangle(bbox, outline="lime", width=line_width)
        label = (
            f"{prediction['predicted_name']} "
            f"({prediction['confidence']:.2f})"
        )
        measured = draw.textbbox((bbox[0], 0), label)
        text_height = measured[3] - measured[1]
        label_top = max(0, bbox[1] - text_height - 4)
        text_bounds = draw.textbbox((bbox[0], label_top), label)
        draw.rectangle(
            (bbox[0], label_top, text_bounds[2] + 4, text_bounds[3] + 2),
            fill="black",
        )
        draw.text((bbox[0] + 2, label_top + 1), label, fill="white")
    return annotated


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Detect and identify Indian cricket players in an image."
    )
    parser.add_argument("--image", required=True, type=Path, help="Input image path.")
    parser.add_argument(
        "--topk", default=DEFAULT_TOP_K, type=int, help="Number of candidates to show."
    )
    parser.add_argument(
        "--out", type=Path, help="Optional path for the annotated output image."
    )
    return parser.parse_args()


def main() -> None:
    arguments = _parse_args()
    if arguments.topk < 1:
        raise ValueError("--topk must be at least 1.")
    if arguments.out is not None and arguments.out.exists():
        raise FileExistsError(
            f"Refusing to overwrite annotated image: {arguments.out}"
        )
    runtime = load_runtime()
    image = load_image(arguments.image)
    original, predictions = identify_faces(image, runtime, top_k=arguments.topk)
    if not predictions:
        print(f"No face found in image: {arguments.image}")
    else:
        for result in predictions:
            print(json.dumps(result, ensure_ascii=False))
    if arguments.out is not None:
        annotated = annotate_image(original, predictions)
        arguments.out.parent.mkdir(parents=True, exist_ok=True)
        annotated.save(arguments.out)
        print(f"Annotated image saved to {arguments.out}")


if __name__ == "__main__":
    main()
