from collections.abc import Sequence

import cv2
import numpy as np


def extract_hand_roi(
    frame: np.ndarray,
    landmarks: Sequence[tuple[float, float]],
    padding_ratio: float = 0.35,
) -> tuple[np.ndarray, tuple[int, int, int, int]] | None:
    if frame is None or frame.ndim < 2 or frame.shape[0] == 0 or frame.shape[1] == 0:
        return None
    if not np.isfinite(padding_ratio) or padding_ratio < 0:
        raise ValueError("padding_ratio must be a finite, non-negative number")
    if len(landmarks) == 0:
        return None

    height, width = frame.shape[:2]
    points = [
        (float(x), float(y))
        for x, y in landmarks
        if np.isfinite(x) and np.isfinite(y)
    ]
    if not points:
        return None

    left = int(np.floor(min(point[0] for point in points) * width))
    right = int(np.ceil(max(point[0] for point in points) * width))
    top = int(np.floor(min(point[1] for point in points) * height))
    bottom = int(np.ceil(max(point[1] for point in points) * height))

    padding_x = int((right - left) * padding_ratio)
    padding_y = int((bottom - top) * padding_ratio)
    left = max(0, min(width, left - padding_x))
    right = max(0, min(width, right + padding_x))
    top = max(0, min(height, top - padding_y))
    bottom = max(0, min(height, bottom + padding_y))

    if left >= right or top >= bottom:
        return None

    # Expand to a square around the padded hand box. Shift the square inside
    # the frame at edges so it keeps as much hand context as possible.
    side = max(bottom - top, right - left)
    center_x = (left + right) / 2
    center_y = (top + bottom) / 2
    square_left = int(np.floor(center_x - side / 2))
    square_top = int(np.floor(center_y - side / 2))
    square_left = min(max(0, square_left), max(0, width - side))
    square_top = min(max(0, square_top), max(0, height - side))
    square_right = min(width, square_left + side)
    square_bottom = min(height, square_top + side)
    crop = frame[square_top:square_bottom, square_left:square_right]
    crop_height, crop_width = crop.shape[:2]
    output_side = max(crop_height, crop_width)
    horizontal_padding = output_side - crop_width
    vertical_padding = output_side - crop_height

    crop = cv2.copyMakeBorder(
        crop,
        vertical_padding // 2,
        vertical_padding - vertical_padding // 2,
        horizontal_padding // 2,
        horizontal_padding - horizontal_padding // 2,
        cv2.BORDER_REPLICATE,
    )

    return crop, (left, top, right, bottom)
