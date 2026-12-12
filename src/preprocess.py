"""Validate the raw dataset, crop single faces, and create dataset reports."""

from __future__ import annotations

import csv
import json
import random
import shutil
from pathlib import Path

import cv2
import numpy as np
from facenet_pytorch import MTCNN
from PIL import Image, ImageOps, UnidentifiedImageError

from src.config import (
    CLASS_NAMES_PATH,
    DATASET_REPORT_PATH,
    DETECTOR_DEVICE,
    FACE_DETECTION_CONFIDENCE,
    IMAGE_SIZE,
    MIN_FACES_PER_PLAYER,
    NEAR_DUPLICATE_HAMMING_DISTANCE,
    PROCESSED_DIR,
    RANDOM_SEED,
    RAW_DIR,
    REPORTS_DIR,
    SPLIT_MANIFEST_PATH,
    TEST_IMAGES_PER_PLAYER,
    display_name_for_folder,
)

SUPPORTED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def perceptual_hash(image: Image.Image) -> int:
    """Return a compact DCT perceptual hash for a cropped face."""
    grayscale = image.convert("L").resize((32, 32), Image.Resampling.LANCZOS)
    pixels = np.asarray(grayscale, dtype=np.float32)
    low_frequency = cv2.dct(pixels)[:8, :8].flatten()
    median = float(np.median(low_frequency[1:]))
    result = 0
    for coefficient in low_frequency[1:]:
        result = (result << 1) | int(coefficient > median)
    return result


def is_near_duplicate(candidate_hash: int, previous_hashes: list[int]) -> bool:
    return any(
        (candidate_hash ^ previous_hash).bit_count()
        <= NEAR_DUPLICATE_HAMMING_DISTANCE
        for previous_hash in previous_hashes
    )


def _read_rgb_image(image_path: Path) -> Image.Image:
    with Image.open(image_path) as image:
        image.verify()
    with Image.open(image_path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def _crop_face(image: Image.Image, box: np.ndarray) -> Image.Image | None:
    left, top, right, bottom = (int(round(float(value))) for value in box)
    left = max(0, left)
    top = max(0, top)
    right = min(image.width, right)
    bottom = min(image.height, bottom)
    if right <= left or bottom <= top:
        return None
    return image.crop((left, top, right, bottom)).resize(
        (IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.LANCZOS
    )


def _split_manifest(
    class_images: dict[str, list[Path]], display_names: dict[str, str]
) -> list[dict[str, str]]:
    """Hold out exactly the configured number of images from each retained class."""
    rng = random.Random(RANDOM_SEED)
    rows: list[dict[str, str]] = []
    for folder_name, image_paths in sorted(class_images.items()):
        if len(image_paths) <= TEST_IMAGES_PER_PLAYER:
            raise ValueError(
                f"{folder_name!r} has {len(image_paths)} usable images; "
                f"at least {TEST_IMAGES_PER_PLAYER + 1} are needed for a train/test split."
            )
        shuffled_paths = sorted(image_paths)
        rng.shuffle(shuffled_paths)
        test_paths = set(shuffled_paths[:TEST_IMAGES_PER_PLAYER])
        for image_path in sorted(image_paths):
            rows.append(
                {
                    "image_path": image_path.resolve()
                    .relative_to(PROCESSED_DIR.parent.resolve())
                    .as_posix(),
                    "folder_name": folder_name,
                    "display_name": display_names[folder_name],
                    "split": "test" if image_path in test_paths else "train",
                }
            )
    return rows


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def preprocess_dataset() -> None:
    if not RAW_DIR.is_dir():
        raise FileNotFoundError(
            f"Raw dataset directory not found: {RAW_DIR}. "
            "Create data/raw/<player_name>/ and add that player's images."
        )

    player_dirs = sorted(
        (path for path in RAW_DIR.iterdir() if path.is_dir() and not path.name.startswith(".")),
        key=lambda path: path.name.casefold(),
    )
    if not player_dirs:
        raise FileNotFoundError(
            f"No player folders found in {RAW_DIR}. "
            "Expected data/raw/<player_name>/*.jpg."
        )

    display_names = {
        player_dir.name: display_name_for_folder(player_dir.name)
        for player_dir in player_dirs
    }
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    # Processed faces are reproducible outputs, so remove stale output before a fresh run.
    for child in PROCESSED_DIR.iterdir():
        if child.name == ".gitkeep":
            continue
        if child.is_dir() and not child.is_symlink():
            shutil.rmtree(child)
        else:
            child.unlink()

    detector = MTCNN(keep_all=True, device=DETECTOR_DEVICE)
    report_rows: list[dict[str, object]] = []
    class_images: dict[str, list[Path]] = {}

    print(f"Using {DETECTOR_DEVICE.upper()} for MTCNN face detection.")
    for player_dir in player_dirs:
        image_paths = sorted(
            (
                path
                for path in player_dir.iterdir()
                if path.is_file() and path.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
            ),
            key=lambda path: path.name.casefold(),
        )
        counts = {
            "unreadable_images": 0,
            "no_face_images": 0,
            "multiple_face_images": 0,
            "invalid_face_crops": 0,
            "near_duplicate_faces": 0,
        }
        class_output_dir = PROCESSED_DIR / player_dir.name
        class_output_dir.mkdir(parents=True, exist_ok=True)
        hashes: list[int] = []
        saved_images: list[Path] = []

        for image_index, image_path in enumerate(image_paths, start=1):
            try:
                image = _read_rgb_image(image_path)
            except (UnidentifiedImageError, OSError, ValueError):
                counts["unreadable_images"] += 1
                continue

            boxes, probabilities = detector.detect(image)
            if boxes is None or probabilities is None:
                counts["no_face_images"] += 1
                continue

            detected_boxes = [
                box
                for box, probability in zip(boxes, probabilities)
                if probability is not None
                and float(probability) >= FACE_DETECTION_CONFIDENCE
            ]
            if not detected_boxes:
                counts["no_face_images"] += 1
                continue
            if len(detected_boxes) > 1:
                counts["multiple_face_images"] += 1
                continue

            face = _crop_face(image, detected_boxes[0])
            if face is None:
                counts["invalid_face_crops"] += 1
                continue
            face_hash = perceptual_hash(face)
            if is_near_duplicate(face_hash, hashes):
                counts["near_duplicate_faces"] += 1
                continue

            output_path = class_output_dir / f"{image_path.stem}__{image_index:04d}.jpg"
            face.save(output_path, format="JPEG", quality=95)
            hashes.append(face_hash)
            saved_images.append(output_path)

        usable_faces = len(saved_images)
        dropped = usable_faces < MIN_FACES_PER_PLAYER
        drop_reason = (
            f"fewer than {MIN_FACES_PER_PLAYER} usable faces"
            if dropped
            else ""
        )
        if dropped:
            shutil.rmtree(class_output_dir)
            print(
                f"WARNING: {display_names[player_dir.name]}: {usable_faces} usable faces; "
                f"dropped ({drop_reason})."
            )
        else:
            class_images[player_dir.name] = saved_images
            print(f"{display_names[player_dir.name]}: {usable_faces} usable faces.")

        report_rows.append(
            {
                "folder_name": player_dir.name,
                "display_name": display_names[player_dir.name],
                "source_images": len(image_paths),
                "usable_faces": usable_faces,
                "unreadable_images": counts["unreadable_images"],
                "no_face_images": counts["no_face_images"],
                "multiple_face_images": counts["multiple_face_images"],
                "invalid_face_crops": counts["invalid_face_crops"],
                "near_duplicate_faces": counts["near_duplicate_faces"],
                "status": "dropped" if dropped else "kept",
                "drop_reason": drop_reason,
            }
        )

    split_rows = _split_manifest(class_images, display_names)
    _write_csv(
        DATASET_REPORT_PATH,
        [
            "folder_name",
            "display_name",
            "source_images",
            "usable_faces",
            "unreadable_images",
            "no_face_images",
            "multiple_face_images",
            "invalid_face_crops",
            "near_duplicate_faces",
            "status",
            "drop_reason",
        ],
        report_rows,
    )
    _write_csv(
        SPLIT_MANIFEST_PATH,
        ["image_path", "folder_name", "display_name", "split"],
        split_rows,
    )
    with CLASS_NAMES_PATH.open("w", encoding="utf-8") as json_file:
        json.dump(display_names, json_file, ensure_ascii=False, indent=2)
        json_file.write("\n")

    kept_players = len(class_images)
    dropped_players = len(player_dirs) - kept_players
    print(
        f"Finished: {kept_players} players kept, {dropped_players} dropped. "
        f"Reports saved to {REPORTS_DIR}."
    )


if __name__ == "__main__":
    preprocess_dataset()
