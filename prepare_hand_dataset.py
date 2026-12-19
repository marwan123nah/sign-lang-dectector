import hashlib
import json
import os
import random
import csv
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

from hand_segmentation import extract_hand_roi
from landmarks import FEATURE_COUNT, LandmarkExtractor


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
CACHE_VERSION = 3
# Use every available training image. The previous 600-image cap threw away
# most of the variation in the ASL Alphabet dataset.
MAX_SOURCE_IMAGES_PER_CLASS = None
SEED = 123
ROOT = Path(__file__).resolve().parent
LANDMARK_SOURCE_CANDIDATES = (
    ROOT / "database" / "archive" / "asl_alphabet_train" / "asl_alphabet_train",
    ROOT / "data" / "asl_alphabet_train" / "asl_alphabet_train",
    ROOT / "data" / "asl_alphabet_train",
)
LANDMARK_SOURCE_ROOT = next(
    (path for path in LANDMARK_SOURCE_CANDIDATES if path.is_dir()),
    LANDMARK_SOURCE_CANDIDATES[0],
)
LANDMARK_CACHE_ROOT = ROOT / "data" / "landmark_feature_cache"
LANDMARK_DATASET_PATH = ROOT / "data" / "landmark_dataset.npz"
WEBCAM_FEATURES_PATH = ROOT / "data" / "webcam_landmarks.csv"
LANDMARK_CACHE_VERSION = 3
EXCLUDED_LANDMARK_LABELS = {"J", "Z", "nothing"}


def _images_in(folder: Path) -> list[Path]:
    return sorted(
        path for path in folder.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def _source_fingerprint(images: list[Path]) -> dict[str, int | str]:
    count = 0
    total_bytes = 0
    latest_mtime_ns = 0
    digest = hashlib.sha256()
    for path in images:
        stat = path.stat()
        count += 1
        total_bytes += stat.st_size
        latest_mtime_ns = max(latest_mtime_ns, stat.st_mtime_ns)
        # Include every file's metadata so changing an older image invalidates
        # the class cache even when the newest file did not change.
        digest.update(path.name.encode("utf-8", errors="surrogatepass"))
        digest.update(b"\0")
        digest.update(f"{stat.st_size}:{stat.st_mtime_ns}".encode("ascii"))
        digest.update(b"\n")
    return {
        "count": count,
        "total_bytes": total_bytes,
        "latest_mtime_ns": latest_mtime_ns,
        "digest": digest.hexdigest(),
    }


def _source_images(
    source_root: Path,
) -> tuple[dict[str, list[Path]], dict[str, dict[str, int | str]]]:
    if not source_root.is_dir():
        raise FileNotFoundError(f"ASL dataset not found: {source_root.resolve()}")

    all_images_by_class = {
        folder.name: _images_in(folder)
        for folder in sorted(source_root.iterdir())
        if folder.is_dir() and folder.name != "nothing"
    }
    if not all_images_by_class or any(
        not images for images in all_images_by_class.values()
    ):
        raise ValueError("Every sign class must contain at least one source image.")
    fingerprints = {
        name: _source_fingerprint(images)
        for name, images in all_images_by_class.items()
    }
    images_by_class = {}
    for class_index, (name, images) in enumerate(all_images_by_class.items()):
        if (
            MAX_SOURCE_IMAGES_PER_CLASS is not None
            and len(images) > MAX_SOURCE_IMAGES_PER_CLASS
        ):
            sampler = random.Random(SEED + class_index)
            images = sorted(sampler.sample(images, MAX_SOURCE_IMAGES_PER_CLASS))
        images_by_class[name] = images
    return images_by_class, fingerprints


def _process_image(
    image_path: Path,
    output_path: Path,
    hands: mp.solutions.hands.Hands,
) -> Path | None:
    image = cv2.imread(str(image_path))
    if image is None:
        raise OSError(f"Could not read dataset image: {image_path}")

    results = hands.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    roi_result = None
    if results.multi_hand_landmarks:
        landmarks = [
            (landmark.x, landmark.y)
            for landmark in results.multi_hand_landmarks[0].landmark
        ]
        roi_result = extract_hand_roi(image, landmarks)

    if roi_result is None:
        if output_path.exists():
            output_path.unlink()
        return None

    crop, _ = roi_result
    if not cv2.imwrite(str(output_path), crop):
        raise OSError(f"Could not save segmented crop: {output_path}")
    return output_path


def _cached_crops(
    source_images: dict[str, list[Path]],
    output_root: Path,
    manifest_path: Path,
    source_fingerprints: dict[str, dict[str, int | str]],
) -> dict[str, list[Path]] | None:
    if not manifest_path.is_file():
        return None

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None

    if not isinstance(manifest, dict) or manifest.get("version") != CACHE_VERSION:
        return None
    cached_fingerprints = manifest.get("source_fingerprints")
    detected_counts = manifest.get("detected_counts")
    if not isinstance(cached_fingerprints, dict) or not isinstance(detected_counts, dict):
        return None

    cached: dict[str, list[Path]] = {}
    for class_name, image_paths in source_images.items():
        if cached_fingerprints.get(class_name) != source_fingerprints[class_name]:
            continue
        class_root = output_root / class_name
        crops = [
            class_root / f"{image_path.stem}.jpg"
            for image_path in image_paths
        ]
        existing_crops = [path for path in crops if path.is_file()]
        expected_count = detected_counts.get(class_name, 0)
        if not isinstance(expected_count, int) or expected_count < 1 or len(existing_crops) != expected_count:
            continue
        cached[class_name] = existing_crops

    return cached


def load_hand_crop_cache(
    source_root: Path,
    output_root: Path,
) -> tuple[list[str], dict[str, list[Path]]] | None:
    source_images, source_fingerprints = _source_images(source_root)
    cached = _cached_crops(
        source_images,
        output_root,
        output_root / "manifest.json",
        source_fingerprints,
    )
    if cached is None or len(cached) != len(source_images):
        return None
    return list(source_images), cached


def prepare_hand_dataset(
    source_root: Path,
    output_root: Path,
) -> tuple[list[str], dict[str, list[Path]]]:
    source_images, source_fingerprints = _source_images(source_root)
    class_names = list(source_images)
    manifest_path = output_root / "manifest.json"
    cached = _cached_crops(
        source_images,
        output_root,
        manifest_path,
        source_fingerprints,
    )
    if cached is None:
        cached = {}
    if len(cached) == len(source_images):
        print(f"Using cached hand crops from {output_root.resolve()}")
        return class_names, cached

    print("Segmenting hand crops for training. The 'nothing' class is excluded.")
    output_root.mkdir(parents=True, exist_ok=True)
    cropped_paths: dict[str, list[Path]] = {}
    detected_counts: dict[str, int] = {
        class_name: len(paths)
        for class_name, paths in cached.items()
    }
    hands = mp.solutions.hands.Hands(
        static_image_mode=True,
        max_num_hands=1,
        min_detection_confidence=0.30,
    )
    try:
        for class_name, image_paths in source_images.items():
            if class_name in cached:
                cropped_paths[class_name] = cached[class_name]
                print(f"{class_name}: reusing {len(cached[class_name])} cached crops")
                continue
            class_output = output_root / class_name
            class_output.mkdir(parents=True, exist_ok=True)
            expected_names = {f"{path.stem}.jpg" for path in image_paths}
            for stale_crop in class_output.glob("*.jpg"):
                if stale_crop.name not in expected_names:
                    stale_crop.unlink()

            crops = []
            skipped = 0
            for index, image_path in enumerate(image_paths, start=1):
                output_path = class_output / f"{image_path.stem}.jpg"
                crop_path = _process_image(image_path, output_path, hands)
                if crop_path is None:
                    skipped += 1
                else:
                    crops.append(crop_path)
                if index % 500 == 0:
                    print(
                        f"{class_name}: processed {index}/{len(image_paths)}"
                    )

            if not crops:
                raise ValueError(
                    f"MediaPipe found no hands in class '{class_name}'. "
                    "Training cannot continue with an empty class."
                )
            cropped_paths[class_name] = crops
            detected_counts[class_name] = len(crops)
            print(
                f"{class_name}: kept {len(crops)}, skipped {skipped} "
                "(no hand detected)"
            )
    finally:
        hands.close()

    manifest = {
        "version": CACHE_VERSION,
        "source_fingerprints": source_fingerprints,
        "detected_counts": detected_counts,
    }
    temporary_manifest = manifest_path.with_suffix(".tmp")
    temporary_manifest.write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )
    os.replace(temporary_manifest, manifest_path)
    print(f"Hand-crop dataset ready: {output_root.resolve()}")
    return class_names, cropped_paths


def _save_npz_atomic(path: Path, **arrays: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(f"{path.stem}.tmp.npz")
    with temporary_path.open("wb") as file:
        np.savez_compressed(file, **arrays)
    os.replace(temporary_path, path)


def _read_landmark_cache(
    cache_path: Path,
    label: str,
    fingerprint: dict[str, int | str],
    source_root: Path,
) -> tuple[np.ndarray, np.ndarray] | None:
    if not cache_path.is_file():
        return None
    try:
        with np.load(cache_path, allow_pickle=False) as cache:
            metadata = json.loads(str(cache["metadata"].item()))
            features = np.asarray(cache["features"], dtype=np.float32)
            # Older cache files contain Kaggle rows only; preserve them as
            # Kaggle samples while the affected class is next refreshed.
            sources = (
                np.asarray(cache["source"], dtype=np.uint8)
                if "source" in cache.files
                else np.zeros(len(features), dtype=np.uint8)
            )
        if not isinstance(metadata, dict):
            return None
        if (
            metadata.get("version") != LANDMARK_CACHE_VERSION
            or metadata.get("label") != label
            or metadata.get("fingerprint") != fingerprint
            or metadata.get("source_root") != str(source_root.resolve())
            or features.ndim != 2
            or features.shape[1] != FEATURE_COUNT
            or sources.shape != (len(features),)
            or not np.isfinite(features).all()
            or np.any((sources != 0) & (sources != 1))
        ):
            return None
        return features, sources
    except (OSError, EOFError, ValueError, KeyError, TypeError, AttributeError, zipfile.BadZipFile):
        return None


def _build_landmark_class_cache(
    label: str,
    image_paths: list[Path],
    cache_path: Path,
    fingerprint: dict[str, int | str],
    source_root: Path,
) -> tuple[np.ndarray, np.ndarray, int]:
    extractor = LandmarkExtractor(static_image_mode=True)
    rows: list[np.ndarray] = []
    row_sources: list[int] = []
    missed = 0
    try:
        for index, image_path in enumerate(image_paths, start=1):
            frame = cv2.imread(str(image_path))
            if frame is None:
                missed += 1
                continue
            vector, _ = extractor.process(frame)
            if vector is None:
                missed += 1
            else:
                rows.append(vector)
                row_sources.append(int(image_path.stem.startswith("camera_")))
            if index % 500 == 0:
                print(f"{label}: processed {index}/{len(image_paths)}")
    finally:
        extractor.close()

    features = np.asarray(rows, dtype=np.float32).reshape(-1, FEATURE_COUNT)
    sources = np.asarray(row_sources, dtype=np.uint8)
    metadata = json.dumps({
        "version": LANDMARK_CACHE_VERSION,
        "label": label,
        "fingerprint": fingerprint,
        "source_root": str(source_root.resolve()),
    })
    _save_npz_atomic(
        cache_path,
        features=features,
        source=sources,
        metadata=np.asarray(metadata),
    )
    print(f"{label}: kept {len(features)}, skipped {missed} (no hand/read failure)")
    return features, sources, missed


def _read_webcam_landmarks(path: Path, label_names: list[str]) -> tuple[list[np.ndarray], list[str]]:
    if not path.is_file():
        return [], []
    features: list[np.ndarray] = []
    labels: list[str] = []
    with path.open("r", newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        expected_columns = {f"f{index:02d}" for index in range(FEATURE_COUNT)}
        if not reader.fieldnames or not expected_columns.issubset(reader.fieldnames) or "label" not in reader.fieldnames:
            raise ValueError(f"Webcam feature CSV has an invalid header: {path}")
        for row_number, row in enumerate(reader, start=2):
            label = (row.get("label") or "").strip()
            if label not in label_names:
                raise ValueError(f"Unknown webcam label '{label}' on row {row_number} of {path}")
            vector = np.asarray([float(row[f"f{index:02d}"]) for index in range(FEATURE_COUNT)], dtype=np.float32)
            if not np.isfinite(vector).all():
                raise ValueError(f"Non-finite webcam feature on row {row_number} of {path}")
            features.append(vector)
            labels.append(label)
    return features, labels


def prepare_landmark_dataset(
    source_root: Path = LANDMARK_SOURCE_ROOT,
    output_path: Path = LANDMARK_DATASET_PATH,
    webcam_path: Path = WEBCAM_FEATURES_PATH,
    cache_root: Path = LANDMARK_CACHE_ROOT,
) -> dict[str, np.ndarray | list[str]]:
    """Extract/cached landmark features and merge labeled webcam samples."""
    source_images, fingerprints = _source_images(source_root)
    label_names = [name for name in source_images if name not in EXCLUDED_LANDMARK_LABELS]
    if len(label_names) < 2:
        raise ValueError(f"No usable ASL class folders found in {source_root}")

    features_by_label: dict[str, np.ndarray] = {}
    sources_by_label: dict[str, np.ndarray] = {}
    pending_labels = []
    for label in label_names:
        cache_path = cache_root / f"{label}.npz"
        cached = _read_landmark_cache(cache_path, label, fingerprints[label], source_root)
        if cached is None:
            pending_labels.append(label)
        else:
            features_by_label[label], sources_by_label[label] = cached
            print(f"{label}: reused {len(features_by_label[label])} cached landmark rows")

    if pending_labels:
        worker_count = min(4, len(pending_labels))
        print(f"Extracting {len(pending_labels)} classes with {worker_count} workers.")
        with ThreadPoolExecutor(max_workers=worker_count) as executor:
            futures = {
                executor.submit(
                    _build_landmark_class_cache,
                    label,
                    source_images[label],
                    cache_root / f"{label}.npz",
                    fingerprints[label],
                    source_root,
                ): label
                for label in pending_labels
            }
            for future in as_completed(futures):
                label = futures[future]
                features, sources, _ = future.result()
                features_by_label[label] = features
                sources_by_label[label] = sources

    all_features: list[np.ndarray] = []
    all_labels: list[str] = []
    all_sources: list[int] = []
    for label in label_names:
        features = features_by_label[label]
        if len(features) == 0:
            raise ValueError(f"No hand landmarks were detected for class '{label}'.")
        all_features.extend(features)
        all_labels.extend([label] * len(features))
        all_sources.extend(int(source) for source in sources_by_label[label])

    webcam_features, webcam_labels = _read_webcam_landmarks(webcam_path, label_names)
    all_features.extend(webcam_features)
    all_labels.extend(webcam_labels)
    all_sources.extend([1] * len(webcam_labels))
    label_to_index = {name: index for index, name in enumerate(label_names)}
    source_flags = np.asarray(all_sources, dtype=np.uint8)
    sample_weights = np.where(source_flags == 1, 3.0, 1.0).astype(np.float32)
    features_array = np.asarray(all_features, dtype=np.float32).reshape(-1, FEATURE_COUNT)
    labels_array = np.asarray([label_to_index[label] for label in all_labels], dtype=np.int32)
    _save_npz_atomic(
        output_path,
        features=features_array,
        labels=labels_array,
        source=source_flags,
        sample_weights=sample_weights,
        label_names=np.asarray(label_names),
    )
    print(f"Saved {len(features_array)} examples ({len(webcam_labels)} webcam) to {output_path}")
    return {
        "features": features_array,
        "labels": labels_array,
        "source": source_flags,
        "sample_weights": sample_weights,
        "label_names": label_names,
    }


if __name__ == "__main__":
    prepare_landmark_dataset()
