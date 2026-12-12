"""Generate L2-normalized FaceNet embeddings for preprocessed face images."""

from __future__ import annotations

import csv
import time
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.nn.functional as functional
from facenet_pytorch import InceptionResnetV1
from PIL import Image, UnidentifiedImageError
from torchvision import transforms

from src.config import (
    BATCH_SIZE,
    DATA_DIR,
    DEVICE,
    EMBEDDING_METADATA_PATH,
    EMBEDDINGS_PATH,
    FACENET_PRETRAINED_WEIGHTS,
    IMAGE_SIZE,
    SPLIT_MANIFEST_PATH,
)

MANIFEST_FIELDS = ("image_path", "folder_name", "display_name", "split")


def _read_manifest() -> tuple[list[dict[str, str]], list[Path]]:
    if not SPLIT_MANIFEST_PATH.is_file():
        raise FileNotFoundError(
            f"Split manifest not found: {SPLIT_MANIFEST_PATH}. "
            "Run the preprocessing phase before generating embeddings."
        )

    with SPLIT_MANIFEST_PATH.open(newline="", encoding="utf-8") as manifest_file:
        reader = csv.DictReader(manifest_file)
        if reader.fieldnames is None:
            raise ValueError(f"Split manifest is empty: {SPLIT_MANIFEST_PATH}")
        missing_fields = set(MANIFEST_FIELDS) - set(reader.fieldnames)
        if missing_fields:
            raise ValueError(
                f"Split manifest is missing required columns: {sorted(missing_fields)}"
            )
        rows = list(reader)

    if not rows:
        raise ValueError(f"Split manifest contains no images: {SPLIT_MANIFEST_PATH}")

    data_root = DATA_DIR.resolve()
    image_paths: list[Path] = []
    for row_number, row in enumerate(rows, start=2):
        for field in MANIFEST_FIELDS:
            if not row[field]:
                raise ValueError(
                    f"Split manifest row {row_number} has an empty {field!r} value."
                )
        if row["split"] not in {"train", "test"}:
            raise ValueError(
                f"Split manifest row {row_number} has unknown split {row['split']!r}."
            )

        image_path = (data_root / row["image_path"]).resolve()
        try:
            image_path.relative_to(data_root)
        except ValueError as error:
            raise ValueError(
                f"Image path in split manifest escapes the data directory: "
                f"{row['image_path']!r}"
            ) from error
        if not image_path.is_file():
            raise FileNotFoundError(
                f"Processed face from split manifest row {row_number} is missing: "
                f"{image_path}"
            )
        image_paths.append(image_path)

    return rows, image_paths


def _face_transform() -> Callable[[Image.Image], torch.Tensor]:
    return transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
        ]
    )


def _load_face_batch(
    image_paths: list[Path],
    transform: Callable[[Image.Image], torch.Tensor],
) -> torch.Tensor:
    face_tensors: list[torch.Tensor] = []
    for image_path in image_paths:
        try:
            with Image.open(image_path) as image:
                face = image.convert("RGB")
        except (UnidentifiedImageError, OSError) as error:
            raise ValueError(f"Could not read processed face image {image_path}: {error}") from error
        if face.size != (IMAGE_SIZE, IMAGE_SIZE):
            raise ValueError(
                f"Processed face {image_path} is {face.size}, expected "
                f"{IMAGE_SIZE}x{IMAGE_SIZE} pixels."
            )
        face_tensors.append(transform(face))
    return torch.stack(face_tensors)


def generate_embeddings() -> None:
    rows, image_paths = _read_manifest()
    model = InceptionResnetV1(pretrained=FACENET_PRETRAINED_WEIGHTS).eval()
    device = torch.device(DEVICE)
    model = model.to(device)
    transform = _face_transform()

    feature_batches: list[np.ndarray] = []
    started_at = time.perf_counter()
    for start in range(0, len(rows), BATCH_SIZE):
        end = min(start + BATCH_SIZE, len(rows))
        batch = _load_face_batch(image_paths[start:end], transform).to(device)
        with torch.inference_mode():
            features = model(batch)
            normalized_features = functional.normalize(features, p=2, dim=1)
        feature_batches.append(normalized_features.cpu().numpy().astype(np.float32))
        if end == len(rows) or end % 500 < BATCH_SIZE:
            print(f"Embedded {end}/{len(rows)} faces.")

    embeddings = np.concatenate(feature_batches, axis=0)
    if embeddings.ndim != 2 or embeddings.shape[0] != len(rows):
        raise RuntimeError(
            f"Unexpected embedding array shape {embeddings.shape}; expected "
            f"{len(rows)} rows of feature vectors."
        )

    EMBEDDINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
    EMBEDDING_METADATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.save(EMBEDDINGS_PATH, embeddings)
    with EMBEDDING_METADATA_PATH.open("w", newline="", encoding="utf-8") as metadata_file:
        writer = csv.DictWriter(metadata_file, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    norms = np.linalg.norm(embeddings, axis=1)
    print(
        f"Saved {embeddings.shape[0]} L2-normalized embeddings "
        f"({embeddings.shape[1]} dimensions) using {device} in "
        f"{time.perf_counter() - started_at:.1f}s."
    )
    print(f"Embedding array: {EMBEDDINGS_PATH}")
    print(f"Aligned metadata: {EMBEDDING_METADATA_PATH}")
    print(f"Embedding norm range: {norms.min():.6f}–{norms.max():.6f}")


if __name__ == "__main__":
    generate_embeddings()
