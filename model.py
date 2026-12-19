"""Train the landmark-based ASL MLP with webcam-weighted examples."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split

from landmarks import FEATURE_COUNT
from preprocessing import load_landmark_dataset


ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "models"
ACTIVE_MODEL_PATH = MODELS_DIR / "landmark_model.keras"
LABELS_PATH = MODELS_DIR / "labels.json"
TEST_SET_PATH = ROOT / "data" / "landmark_test.npz"
SEED = 123
TEST_FRACTION = 0.15
VALIDATION_FRACTION = 0.15
BATCH_SIZE = 128
EPOCHS = 150


def _split_dataset(labels: np.ndarray):
    indices = np.arange(len(labels))
    counts = np.bincount(labels)
    # The test and validation splits each need at least one sample per class.
    # With two 15% held-out splits, seven samples per class is the smallest
    # balanced dataset size that gives both splits enough rows for every class.
    if len(counts) < 2 or np.min(counts) < 7:
        raise ValueError(
            "Each included sign needs at least seven examples for stratified "
            "train/validation/test splits. Collect more webcam samples and "
            "prepare the dataset again."
        )
    train_validation, test = train_test_split(
        indices,
        test_size=TEST_FRACTION,
        random_state=SEED,
        stratify=labels,
    )
    validation_share = VALIDATION_FRACTION / (1.0 - TEST_FRACTION)
    train, validation = train_test_split(
        train_validation,
        test_size=validation_share,
        random_state=SEED,
        stratify=labels[train_validation],
    )
    return train, validation, test


def _make_train_dataset(
    x: np.ndarray,
    y: np.ndarray,
    weights: np.ndarray,
) -> tf.data.Dataset:
    dataset = tf.data.Dataset.from_tensor_slices((x, y, weights))
    dataset = dataset.shuffle(len(x), seed=SEED, reshuffle_each_iteration=True)

    def augment(features, label, sample_weight):
        points = tf.reshape(features, (21, 3))
        angle = tf.random.uniform((), minval=-0.12, maxval=0.12)
        scale = tf.random.uniform((), minval=0.92, maxval=1.08)
        mirror_x = tf.random.uniform(()) < 0.5
        cosine = tf.cos(angle)
        sine = tf.sin(angle)
        x_coord = points[:, 0] * cosine - points[:, 1] * sine
        y_coord = points[:, 0] * sine + points[:, 1] * cosine
        x_coord = tf.where(mirror_x, -x_coord, x_coord)
        xy = tf.stack((x_coord, y_coord), axis=1) * scale
        z = points[:, 2:3] * scale
        points = tf.concat((xy, z), axis=1)
        points += tf.random.normal(tf.shape(points), stddev=0.012)
        # Keep the applied scale variation; bound only rare rotation/noise peaks.
        points = tf.clip_by_value(points, -1.15, 1.15)
        return tf.reshape(points, (FEATURE_COUNT,)), label, sample_weight

    return (
        dataset
        .map(augment, num_parallel_calls=tf.data.AUTOTUNE)
        .batch(BATCH_SIZE)
        .prefetch(tf.data.AUTOTUNE)
    )


def _save_test_split(
    features: np.ndarray,
    labels: np.ndarray,
    sources: np.ndarray,
    label_names: list[str],
) -> None:
    TEST_SET_PATH.parent.mkdir(parents=True, exist_ok=True)
    temp_path = TEST_SET_PATH.with_name("landmark_test.tmp.npz")
    with temp_path.open("wb") as file:
        np.savez_compressed(
            file,
            features=features,
            labels=labels,
            source=sources,
            label_names=np.asarray(label_names),
        )
    os.replace(temp_path, TEST_SET_PATH)


def _fit_model(
    model: tf.keras.Model,
    train_data: tf.data.Dataset,
    validation_data: tuple[np.ndarray, np.ndarray],
) -> tf.keras.Model:
    """Fit with a run-local checkpoint so stale checkpoints cannot leak in."""
    with tempfile.TemporaryDirectory(prefix="landmark-training-", dir=MODELS_DIR) as temp_dir:
        checkpoint_path = Path(temp_dir) / "best.keras"
        callbacks = [
            tf.keras.callbacks.EarlyStopping(
                monitor="val_accuracy",
                mode="max",
                patience=14,
                restore_best_weights=True,
            ),
            tf.keras.callbacks.ModelCheckpoint(
                str(checkpoint_path),
                monitor="val_accuracy",
                mode="max",
                save_best_only=True,
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss",
                factor=0.5,
                patience=5,
                min_lr=1e-5,
            ),
        ]
        model.fit(
            train_data,
            validation_data=validation_data,
            epochs=EPOCHS,
            callbacks=callbacks,
            verbose=2,
        )
        if not checkpoint_path.is_file():
            raise RuntimeError("Training did not produce a best-validation checkpoint.")
        return tf.keras.models.load_model(checkpoint_path)


def train_model() -> None:
    tf.keras.utils.set_random_seed(SEED)
    dataset = load_landmark_dataset()
    features = np.asarray(dataset["features"], dtype=np.float32)
    labels = np.asarray(dataset["labels"], dtype=np.int32)
    sources = np.asarray(dataset["source"], dtype=np.uint8)
    sample_weights = np.asarray(dataset["sample_weights"], dtype=np.float32)
    label_names = list(dataset["label_names"])

    if features.ndim != 2 or features.shape[1] != FEATURE_COUNT:
        raise ValueError(f"Expected an N x {FEATURE_COUNT} feature matrix, got {features.shape}.")
    if len(features) != len(labels) or len(labels) != len(sample_weights):
        raise ValueError("Feature, label, and sample-weight counts do not match.")
    if len(labels) != len(sources):
        raise ValueError("Feature, label, and source counts do not match.")
    if len(label_names) < 2:
        raise ValueError("At least two sign classes are required for training.")
    if not np.isfinite(features).all() or not np.isfinite(sample_weights).all():
        raise ValueError("Training features and sample weights must be finite.")
    if np.any(labels < 0) or np.any(labels >= len(label_names)):
        raise ValueError("Training labels do not match the label_names order.")
    if np.any(sample_weights <= 0):
        raise ValueError("Every training sample must have a positive weight.")

    train_indices, validation_indices, test_indices = _split_dataset(labels)
    _save_test_split(
        features[test_indices],
        labels[test_indices],
        sources[test_indices],
        label_names,
    )
    train_data = _make_train_dataset(
        features[train_indices],
        labels[train_indices],
        sample_weights[train_indices],
    )
    validation_data = (
        features[validation_indices],
        labels[validation_indices],
    )

    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(FEATURE_COUNT,)),
            tf.keras.layers.Dense(128, activation="relu"),
            tf.keras.layers.Dropout(0.3),
            tf.keras.layers.Dense(64, activation="relu"),
            tf.keras.layers.Dropout(0.3),
            tf.keras.layers.Dense(len(label_names), activation="softmax"),
        ],
        name="asl_landmark_mlp",
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Training {len(train_indices)} rows across labels: {label_names}")
    print(f"Webcam examples in training split: {int(np.sum(sources[train_indices] == 1))}")
    best_model = _fit_model(model, train_data, validation_data)
    test_loss, test_accuracy = best_model.evaluate(
        features[test_indices],
        labels[test_indices],
        batch_size=BATCH_SIZE,
        verbose=0,
    )
    file_descriptor, temp_model_path = tempfile.mkstemp(
        suffix=".keras",
        dir=str(MODELS_DIR),
    )
    os.close(file_descriptor)
    try:
        best_model.save(temp_model_path)
        verified_model = tf.keras.models.load_model(temp_model_path)
        if verified_model.output_shape[-1] != len(label_names):
            raise RuntimeError("Saved model output does not match the class labels.")
        os.replace(temp_model_path, ACTIVE_MODEL_PATH)
    finally:
        if os.path.exists(temp_model_path):
            os.remove(temp_model_path)
    labels_temp = LABELS_PATH.with_suffix(".tmp")
    labels_temp.write_text(json.dumps(label_names, indent=2), encoding="utf-8")
    os.replace(labels_temp, LABELS_PATH)
    print(f"Held-out test accuracy: {test_accuracy:.4f} (loss {test_loss:.4f})")
    print(f"Model saved to {ACTIVE_MODEL_PATH}")
    print(f"Labels saved to {LABELS_PATH}")
    print(f"Held-out test rows saved to {TEST_SET_PATH}")


if __name__ == "__main__":
    train_model()
