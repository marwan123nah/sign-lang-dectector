import unittest

import numpy as np

from hand_segmentation import extract_hand_roi


class ExtractHandRoiTests(unittest.TestCase):
    def setUp(self):
        self.frame = np.zeros((100, 200, 3), dtype=np.uint8)

    def test_returns_square_padded_crop_and_hand_bounds(self):
        roi, bounds = extract_hand_roi(
            self.frame,
            [(0.25, 0.25), (0.50, 0.75)],
        )

        self.assertEqual(roi.shape, (84, 84, 3))
        self.assertEqual(bounds, (33, 8, 117, 92))

    def test_clamps_crop_at_frame_edges(self):
        roi, bounds = extract_hand_roi(
            self.frame,
            [(0.01, 0.02), (0.20, 0.50)],
        )

        self.assertEqual(roi.shape[0], roi.shape[1])
        self.assertEqual(bounds[0:2], (0, 0))

    def test_edge_hand_stays_in_a_square_crop_without_losing_context(self):
        roi, bounds = extract_hand_roi(
            self.frame,
            [(0.0, 0.0), (0.2, 0.4)],
        )

        self.assertEqual(roi.shape[0], roi.shape[1])
        self.assertEqual(bounds[0:2], (0, 0))
        self.assertGreaterEqual(roi.shape[0], bounds[3] - bounds[1])
        self.assertGreaterEqual(roi.shape[1], bounds[2] - bounds[0])

    def test_rejects_negative_padding(self):
        with self.assertRaises(ValueError):
            extract_hand_roi(self.frame, [(0.2, 0.2), (0.5, 0.5)], -0.1)

    def test_returns_none_without_landmarks(self):
        self.assertIsNone(extract_hand_roi(self.frame, []))


if __name__ == "__main__":
    unittest.main()
