"""MediaPipe hand-landmark feature extraction for static ASL signs."""

from __future__ import annotations

import atexit
from collections.abc import Sequence

import cv2
import mediapipe as mp
import numpy as np


FEATURE_COUNT = 21 * 3
# Improve recall for smaller or partially occluded hands while keeping the
# live model's confidence/vote gate responsible for suppressing weak signs.
MIN_DETECTION_CONFIDENCE = 0.5


def normalize_landmarks(points: Sequence[Sequence[float]]) -> np.ndarray | None:
    """Return 63 wrist-relative, scale-normalized x/y/z features."""
    values = np.asarray(points, dtype=np.float32)
    if values.shape != (21, 3) or not np.isfinite(values).all():
        return None
    relative = values - values[0]
    scale = float(np.max(np.abs(relative)))
    if scale > 1e-8:
        relative /= scale
    else:
        relative.fill(0.0)
    return relative.reshape(FEATURE_COUNT)


class LandmarkExtractor:
    """Own one MediaPipe graph; reuse it across frames or dataset images."""

    def __init__(
        self,
        *,
        static_image_mode: bool = False,
        min_detection_confidence: float = MIN_DETECTION_CONFIDENCE,
    ) -> None:
        self._hands = mp.solutions.hands.Hands(
            static_image_mode=static_image_mode,
            max_num_hands=2,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=0.5,
        )
        self.last_landmarks = None

    def process(self, frame_bgr: np.ndarray) -> tuple[np.ndarray | None, object | None]:
        """Return features and landmarks for the first detected hand."""
        hands = self.process_all(frame_bgr)
        if not hands:
            return None, None
        return hands[0]

    def process_all(self, frame_bgr: np.ndarray) -> list[tuple[np.ndarray | None, object]]:
        """Return features and landmarks for each detected hand."""
        if frame_bgr is None or frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
            raise ValueError("Expected a three-channel BGR frame.")
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        result = self._hands.process(frame_rgb)
        if not result.multi_hand_landmarks:
            self.last_landmarks = None
            return []

        hands = []
        for landmarks in result.multi_hand_landmarks:
            points = [(point.x, point.y, point.z) for point in landmarks.landmark]
            hands.append((normalize_landmarks(points), landmarks))
        self.last_landmarks = result.multi_hand_landmarks[0]
        return hands

    def close(self) -> None:
        if self._hands is not None:
            self._hands.close()
            self._hands = None


def detect_thumb_gesture(landmarks: object) -> str | None:
    """Recognize a clear thumbs up/down hand pose from MediaPipe landmarks."""
    points = np.asarray(
        [(point.x, point.y) for point in landmarks.landmark],
        dtype=np.float32,
    )
    if points.shape != (21, 2) or not np.isfinite(points).all():
        return None

    wrist = points[0]
    thumb_mcp = points[2]
    thumb_tip = points[4]
    palm_scale = float(np.linalg.norm(points[9] - wrist))
    thumb_length = float(np.linalg.norm(thumb_tip - thumb_mcp))
    if palm_scale < 1e-5 or thumb_length < palm_scale * 0.45:
        return None

    # A confirmation pose requires all four non-thumb fingers to be curled.
    for tip, pip in ((8, 6), (12, 10), (16, 14), (20, 18)):
        if np.linalg.norm(points[tip] - wrist) >= np.linalg.norm(points[pip] - wrist) * 1.05:
            return None

    vertical_delta = float(thumb_mcp[1] - thumb_tip[1])
    if vertical_delta >= palm_scale * 0.22:
        return "up"
    if vertical_delta <= -palm_scale * 0.22:
        return "down"
    return None

_default_extractor: LandmarkExtractor | None = None


def extract_features(frame_bgr: np.ndarray) -> np.ndarray | None:
    """Extract 63 normalized features, or return None when no hand is found."""
    global _default_extractor
    if _default_extractor is None:
        _default_extractor = LandmarkExtractor(static_image_mode=True)
    features, _ = _default_extractor.process(frame_bgr)
    return features


def _close_default_extractor() -> None:
    if _default_extractor is not None:
        _default_extractor.close()


atexit.register(_close_default_extractor)
