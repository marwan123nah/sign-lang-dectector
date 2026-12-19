"""Report held-out webcam-capture accuracy separately from Kaggle images."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import tensorflow as tf

from evaluation_utils import report_predictions
from landmarks import FEATURE_COUNT
from model import ACTIVE_MODEL_PATH, LABELS_PATH, TEST_SET_PATH


ROOT = Path(__file__).resolve().parent
CONFUSION_PATH = ROOT / "results" / "confusion_matrix_webcam.png"
MIN_WEBCAM_TEST_EXAMPLES_PER_LABEL = 10


def main() -> None:
    if not TEST_SET_PATH.is_file():
        raise FileNotFoundError("Run 'python model.py' first to create the held-out test split.")
    if not ACTIVE_MODEL_PATH.is_file() or not LABELS_PATH.is_file():
        raise FileNotFoundError("Run 'python model.py' first to train the landmark model and labels.")
    model = tf.keras.models.load_model(ACTIVE_MODEL_PATH)
    labels = json.loads(LABELS_PATH.read_text(encoding="utf-8"))
    if model.input_shape[-1] != FEATURE_COUNT:
        raise ValueError(f"The active model is not a {FEATURE_COUNT}-feature landmark model.")
    with np.load(TEST_SET_PATH, allow_pickle=False) as data:
        features = np.asarray(data["features"], dtype=np.float32)
        expected = np.asarray(data["labels"], dtype=np.int32)
        sources = np.asarray(data["source"], dtype=np.uint8)
        stored_labels = data["label_names"].tolist()
    if labels != stored_labels or model.output_shape[-1] != len(labels):
        raise ValueError("Model output and test-set label order do not match labels.json.")
    webcam_mask = sources == 1
    if not np.any(webcam_mask):
        raise ValueError(
            "The held-out test split contains no webcam samples yet. Collect more "
            "webcam examples, prepare the dataset, and train again."
        )
    webcam_counts = np.bincount(expected[webcam_mask], minlength=len(labels))
    underrepresented = [
        f"{label} ({int(count)})"
        for label, count in zip(labels, webcam_counts)
        if count < MIN_WEBCAM_TEST_EXAMPLES_PER_LABEL
    ]
    if underrepresented:
        raise ValueError(
            "The held-out webcam set is too small to report reliable accuracy. "
            f"Need at least {MIN_WEBCAM_TEST_EXAMPLES_PER_LABEL} samples per label; "
            f"underrepresented: {', '.join(underrepresented)}. Collect more webcam "
            "examples, prepare the dataset, and train again."
        )
    predicted = np.argmax(
        model.predict(features[webcam_mask], batch_size=256, verbose=0),
        axis=1,
    )
    report_predictions(
        expected[webcam_mask],
        predicted,
        labels,
        CONFUSION_PATH,
        "Held-out webcam landmark samples",
    )


if __name__ == "__main__":
    main()
