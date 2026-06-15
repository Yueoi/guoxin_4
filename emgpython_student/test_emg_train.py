from __future__ import annotations

import unittest

import numpy as np

from emg_features import DEFAULT_FEATURES
from emg_train import build_window_feature_dataset, split_segments


class EmgTrainTests(unittest.TestCase):
    def test_build_window_feature_dataset_expands_segments_to_window_features(self):
        fs = 500
        t = np.arange(500, dtype=np.float64) / fs
        segment_front = np.column_stack(
            [
                np.sin(2.0 * np.pi * 18.0 * t),
                np.cos(2.0 * np.pi * 24.0 * t),
            ]
        )
        segment_back = np.column_stack(
            [
                2.0 * np.sin(2.0 * np.pi * 36.0 * t),
                2.0 * np.cos(2.0 * np.pi * 42.0 * t),
            ]
        )

        features, labels, feature_names, window_counts = build_window_feature_dataset(
            [segment_front, segment_back],
            np.asarray(["front", "back"], dtype=str),
            sample_rate=fs,
            window_size=200,
            stride=100,
            enabled_features=DEFAULT_FEATURES,
        )

        self.assertEqual(window_counts, [4, 4])
        self.assertEqual(features.shape, (8, len(feature_names)))
        self.assertEqual(labels.tolist(), ["front"] * 4 + ["back"] * 4)

    def test_split_segments_handles_small_stratified_dataset(self):
        segments = [np.ones((300, 2), dtype=np.float64) * i for i in range(12)]
        labels = np.asarray(
            ["front"] * 3 + ["back"] * 3 + ["left"] * 3 + ["right"] * 3,
            dtype=str,
        )

        train_segments, test_segments, train_labels, test_labels = split_segments(
            segments,
            labels,
            test_size=0.2,
            random_state=42,
        )

        self.assertEqual(len(train_segments), 8)
        self.assertEqual(len(test_segments), 4)
        self.assertEqual(set(train_labels.tolist()), {"front", "back", "left", "right"})
        self.assertEqual(set(test_labels.tolist()), {"front", "back", "left", "right"})


if __name__ == "__main__":
    unittest.main()
