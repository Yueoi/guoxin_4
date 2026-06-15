from __future__ import annotations

import unittest

import numpy as np

from emg_features import extract_features_from_windows, extract_window_features, get_feature_names


class EmgFeatureTests(unittest.TestCase):
    def test_extract_window_features_matches_feature_name_count(self):
        fs = 500
        t = np.arange(200, dtype=np.float64) / fs
        window = np.column_stack(
            [
                np.sin(2.0 * np.pi * 20.0 * t),
                np.cos(2.0 * np.pi * 35.0 * t),
            ]
        )

        features = extract_window_features(window, fs=fs)
        names = get_feature_names(channel_count=2)

        self.assertEqual(features.shape, (len(names),))
        self.assertTrue(np.isfinite(features).all())

    def test_extract_features_from_windows_returns_matrix(self):
        fs = 500
        window_a = np.tile(np.array([[1.0, 2.0]]), (200, 1))
        window_b = np.tile(np.array([[3.0, 4.0]]), (200, 1))
        matrix, names = extract_features_from_windows(np.stack([window_a, window_b]), fs=fs)

        self.assertEqual(matrix.shape, (2, len(names)))
        self.assertTrue(np.isfinite(matrix).all())
        self.assertGreater(len(names), 0)


if __name__ == "__main__":
    unittest.main()
