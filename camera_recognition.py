"""Real-time static ASL recognition from MediaPipe hand landmarks."""

from __future__ import annotations

import json
from collections import Counter, deque
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import tensorflow as tf

from landmarks import FEATURE_COUNT, LandmarkExtractor
from text_builder import SpellingBuffer, apply_sign_to_text


ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "landmark_model.keras"
LABELS_PATH = ROOT / "models" / "labels.json"
WINDOW_NAME = "ASL Landmark Recognition"
CONFIDENCE_THRESHOLD = 0.80
SMOOTHING_FRAMES = 10
MIN_VOTE_RATIO = 0.50


def main() -> None:
    if not MODEL_PATH.is_file() or not LABELS_PATH.is_file():
        raise SystemExit("Landmark model not found. Run prepare_hand_dataset.py and model.py first.")
    model = tf.keras.models.load_model(MODEL_PATH)
    labels = json.loads(LABELS_PATH.read_text(encoding="utf-8"))
    if not isinstance(labels, list) or not labels or not all(isinstance(label, str) for label in labels):
        raise ValueError("labels.json must contain an ordered list of label strings.")
    if model.input_shape[-1] != FEATURE_COUNT:
        raise ValueError(f"Expected a landmark model with {FEATURE_COUNT} input features.")
    if model.output_shape[-1] != len(labels):
        raise ValueError("The landmark model output does not match labels.json.")

    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        camera.release()
        raise SystemExit("Cannot open webcam. Check camera permissions.")
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    extractor = LandmarkExtractor(static_image_mode=False)
    spelling = SpellingBuffer()
    recent: deque[tuple[str, float]] = deque(maxlen=SMOOTHING_FRAMES)
    no_hand_frames = 0

    try:
        while True:
            ok, frame = camera.read()
            if not ok:
                print("Camera frame unavailable.")
                break
            features, hand_landmarks = extractor.process(frame)
            if hand_landmarks is not None:
                mp.solutions.drawing_utils.draw_landmarks(
                    frame,
                    hand_landmarks,
                    mp.solutions.hands.HAND_CONNECTIONS,
                )

            current_label = "?"
            current_confidence = 0.0
            if features is None:
                recent.clear()
                no_hand_frames += 1
                if no_hand_frames >= 6:
                    spelling.rearm()
            else:
                no_hand_frames = 0
                model_input = np.asarray(features, dtype=np.float32).reshape(1, FEATURE_COUNT)
                probabilities = model(model_input, training=False).numpy()[0]
                prediction_index = int(np.argmax(probabilities))
                raw_label = labels[prediction_index]
                raw_confidence = float(probabilities[prediction_index])
                recent.append((raw_label, raw_confidence))
                winner, votes = Counter(label for label, _ in recent).most_common(1)[0]
                winner_confidence = float(np.mean([
                    score for label, score in recent if label == winner
                ]))
                enough_votes = (
                    len(recent) == SMOOTHING_FRAMES
                    and votes > len(recent) * MIN_VOTE_RATIO
                )
                current_confidence = winner_confidence
                if enough_votes and winner_confidence >= CONFIDENCE_THRESHOLD:
                    current_label = winner
                    spelling.propose(winner)

            display = cv2.flip(frame, 1)
            cv2.putText(display, f"Sign: {current_label}", (20, 42), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (70, 230, 130), 2)
            confidence_text = "Confidence: --" if features is None else f"Confidence: {current_confidence * 100:.1f}%"
            cv2.putText(display, confidence_text, (20, 82), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (245, 245, 245), 2)
            if spelling.pending_sign is not None:
                status = f"Add {spelling.pending_sign}? Y=Yes  N=No"
            elif features is None:
                status = "Show one hand in the camera"
            else:
                status = "Hold the sign steady · ? means confidence below 80%"
            cv2.putText(display, status, (20, display.shape[0] - 66), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (245, 245, 245), 2)
            cv2.putText(display, f"Sentence: {spelling.text[-45:]}", (20, display.shape[0] - 28), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (100, 230, 240), 2)
            cv2.imshow(WINDOW_NAME, display)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            if key in (ord("y"), ord("Y"), 10, 13):
                spelling.confirm_pending()
            elif key in (ord("n"), ord("N")):
                spelling.reject_pending()
            elif key in (ord("c"), ord("C")):
                spelling.clear()
            elif key == 32:
                spelling.text = apply_sign_to_text(spelling.text, "space")
            elif key in (8, 127):
                spelling.text = apply_sign_to_text(spelling.text, "del")
    finally:
        camera.release()
        extractor.close()
        cv2.destroyAllWindows()
    print("Recognized text:", spelling.text)


if __name__ == "__main__":
    # J and Z are omitted because their ASL forms require motion. Add them by
    # collecting ordered landmark frame sequences and training an LSTM model.
    main()
