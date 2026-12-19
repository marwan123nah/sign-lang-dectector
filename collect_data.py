"""Collect labeled landmark examples from the webcam for ASL letters."""

from __future__ import annotations

import csv
import time
from pathlib import Path

import cv2
import mediapipe as mp

from landmarks import FEATURE_COUNT, LandmarkExtractor
from prepare_hand_dataset import (
    EXCLUDED_LANDMARK_LABELS,
    LANDMARK_SOURCE_ROOT,
    WEBCAM_FEATURES_PATH,
)


WINDOW_NAME = "ASL Landmark Data Collector"
LETTERS = [chr(code) for code in range(ord("A"), ord("Z") + 1) if chr(code) not in {"J", "Z"}]
LABELS = [*LETTERS, "del", "space"]


def _load_counts(path: Path) -> dict[str, int]:
    counts = {label: 0 for label in LABELS}
    if path.is_file():
        with path.open("r", newline="", encoding="utf-8") as file:
            reader = csv.DictReader(file)
            if not reader.fieldnames or "label" not in reader.fieldnames:
                raise ValueError(f"Invalid webcam sample CSV header: {path}")
            for row in reader:
                label = (row.get("label") or "").strip()
                if label in counts:
                    counts[label] += 1
    for label in counts:
        class_dir = LANDMARK_SOURCE_ROOT / label
        if class_dir.is_dir():
            counts[label] += sum(
                image.stem.startswith("camera_")
                for image in class_dir.iterdir()
                if image.is_file() and image.suffix.lower() in {".jpg", ".jpeg", ".png"}
            )
    return counts


def main() -> None:
    WEBCAM_FEATURES_PATH.parent.mkdir(parents=True, exist_ok=True)
    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        camera.release()
        raise SystemExit("Cannot open webcam. Check camera permissions.")
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    extractor = LandmarkExtractor(static_image_mode=False)
    counts = _load_counts(WEBCAM_FEATURES_PATH)
    header = ["label", *(f"f{index:02d}" for index in range(FEATURE_COUNT))]
    need_header = not WEBCAM_FEATURES_PATH.exists() or WEBCAM_FEATURES_PATH.stat().st_size == 0
    sample_message = "Hold a static sign, press its key; vary angle, distance and lighting."
    message_until = 0.0
    last_saved = 0.0

    try:
        with WEBCAM_FEATURES_PATH.open("a", newline="", encoding="utf-8") as output:
            writer = csv.writer(output)
            if need_header:
                writer.writerow(header)
                output.flush()
            while True:
                ok, frame = camera.read()
                if not ok:
                    sample_message = "Camera frame unavailable."
                    time.sleep(0.02)
                    continue
                features, landmarks = extractor.process(frame)
                if message_until and time.monotonic() > message_until:
                    sample_message = "Hold a static sign, press its key; vary angle, distance and lighting."
                    message_until = 0.0
                if landmarks is not None:
                    mp.solutions.drawing_utils.draw_landmarks(
                        frame,
                        landmarks,
                        mp.solutions.hands.HAND_CONNECTIONS,
                    )

                shown = cv2.flip(frame, 1)
                height, width = shown.shape[:2]
                cv2.rectangle(shown, (0, 0), (width, 74), (25, 28, 40), -1)
                cv2.putText(shown, sample_message, (16, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (245, 245, 255), 2)
                cv2.putText(shown, "Q: quit | Backspace: del | Space: space", (16, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (190, 195, 210), 1)

                labels_per_row = max(6, min(13, width // 75))
                cell_width = width // labels_per_row
                row_count = (len(LABELS) + labels_per_row - 1) // labels_per_row
                start_y = height - row_count * 20 - 8
                for index, label in enumerate(LABELS):
                    row, col = divmod(index, labels_per_row)
                    x = 10 + col * cell_width
                    y = start_y + row * 20
                    text = f"{label}:{counts[label]}"
                    cv2.putText(shown, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (210, 220, 245), 1)

                cv2.imshow(WINDOW_NAME, shown)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q"), 27):
                    break
                now = time.monotonic()
                if now - last_saved < 0.18:
                    continue
                if key == 32:
                    label = "space"
                elif key in (8, 127):
                    label = "del"
                elif key != 255 and chr(key).isalpha():
                    label = chr(key).upper()
                else:
                    continue
                if label in EXCLUDED_LANDMARK_LABELS or label not in counts:
                    sample_message = f"{label} is excluded for now (J/Z need motion)."
                    message_until = now + 2.0
                    continue
                if features is None:
                    sample_message = "No hand detected; sample not saved."
                    message_until = now + 2.0
                    continue
                writer.writerow([label, *(f"{value:.7f}" for value in features)])
                output.flush()
                counts[label] += 1
                last_saved = now
                sample_message = f"Saved {label} · {counts[label]} total. Aim for 300+ varied samples per label."
                message_until = now + 1.5
    finally:
        camera.release()
        extractor.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
