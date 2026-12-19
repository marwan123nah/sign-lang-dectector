"""Evaluate the landmark model on its held-out stratified test set."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import tensorflow as tf

from evaluation_utils import report_predictions
from landmarks import FEATURE_COUNT
from model import ACTIVE_MODEL_PATH, LABELS_PATH, TEST_SET_PATH


ROOT = Path(__file__).resolve().parent
CONFUSION_PATH = ROOT / "results" / "confusion_matrix_test.png"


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
        stored_labels = data["label_names"].tolist()
    if labels != stored_labels or model.output_shape[-1] != len(labels):
        raise ValueError("Model output and test-set label order do not match labels.json.")
    probabilities = model.predict(features, batch_size=256, verbose=0)
    predicted = np.argmax(probabilities, axis=1)
    report_predictions(
        expected,
        predicted,
        labels,
        CONFUSION_PATH,
        "Held-out ASL landmark test set",
    )


if __name__ == "__main__":
    main()
