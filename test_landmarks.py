import unittest

import numpy as np

from landmarks import FEATURE_COUNT, LandmarkExtractor, normalize_landmarks


class LandmarkNormalizationTests(unittest.TestCase):
    def test_returns_63_wrist_relative_scale_normalized_features(self):
        points = np.arange(63, dtype=np.float32).reshape(21, 3)
        features = normalize_landmarks(points)

        self.assertEqual(features.shape, (FEATURE_COUNT,))
        np.testing.assert_array_equal(features[:3], np.zeros(3, dtype=np.float32))
        self.assertAlmostEqual(float(np.max(np.abs(features))), 1.0)

    def test_translation_and_scale_do_not_change_features(self):
        points = np.random.default_rng(5).normal(size=(21, 3)).astype(np.float32)
        shifted_scaled = points * 4.0 + np.array([3.0, -2.0, 0.5], dtype=np.float32)

        first = normalize_landmarks(points)
        second = normalize_landmarks(shifted_scaled)

        np.testing.assert_allclose(first, second, atol=1e-6)

    def test_rejects_invalid_landmark_shapes_and_non_finite_points(self):
        self.assertIsNone(normalize_landmarks(np.zeros((20, 3), dtype=np.float32)))
        points = np.zeros((21, 3), dtype=np.float32)
        points[3, 1] = np.nan
        self.assertIsNone(normalize_landmarks(points))

    def test_zero_size_pose_returns_finite_zeros(self):
        features = normalize_landmarks(np.zeros((21, 3), dtype=np.float32))
        self.assertEqual(features.shape, (FEATURE_COUNT,))
        self.assertTrue(np.isfinite(features).all())
        self.assertFalse(np.any(features))

    def test_extractor_returns_none_for_blank_frame(self):
        extractor = LandmarkExtractor(static_image_mode=True)
        try:
            features, landmarks = extractor.process(np.zeros((160, 160, 3), dtype=np.uint8))
        finally:
            extractor.close()
        self.assertIsNone(features)
        self.assertIsNone(landmarks)


if __name__ == "__main__":
    unittest.main()
