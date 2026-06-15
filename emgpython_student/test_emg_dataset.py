from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from emg_dataset import (
    add_segment,
    create_empty_dataset,
    dataset_summary,
    load_dataset,
    load_segments_labels,
    save_dataset,
)
from gesture_session import collect_gesture_segment


class FakeStream:
    sample_rate_hz = 500

    def read_for_duration(self, duration_sec: float):
        n = int(round(duration_sec * self.sample_rate_hz))
        return np.column_stack([np.arange(n), np.arange(n) + 1000.0])


class EmgDatasetTests(unittest.TestCase):
    def test_collect_segment_reads_time_based_nx2_block(self):
        segment = collect_gesture_segment(FakeStream(), "front", 0.2)

        self.assertEqual(segment.shape, (100, 2))
        self.assertEqual(segment.dtype, np.float64)
        np.testing.assert_allclose(segment[0], [0.0, 1000.0])

    def test_save_and_load_dataset_without_pickle(self):
        dataset = create_empty_dataset(["front", "back", "left", "right"])
        add_segment(dataset, "front", np.ones((5, 2)))
        add_segment(dataset, "front", np.ones((6, 2)) * 2)
        add_segment(dataset, "back", np.ones((7, 2)) * 3)

        with tempfile.TemporaryDirectory() as tmp:
            path = save_dataset(dataset, Path(tmp) / "gesture_dataset.npz", sample_rate=500)
            loaded, metadata = load_dataset(path)
            segments, labels, _ = load_segments_labels(path)

        self.assertEqual(metadata["sample_rate"], 500)
        self.assertEqual(metadata["channel_count"], 2)
        self.assertEqual(len(loaded["front"]), 2)
        self.assertEqual(len(loaded["back"]), 1)
        self.assertEqual(len(segments), 3)
        self.assertEqual(labels.tolist(), ["front", "front", "back"])
        np.testing.assert_allclose(loaded["front"][1], np.ones((6, 2)) * 2)

    def test_summary_reports_per_class_counts(self):
        dataset = create_empty_dataset(["front", "back", "left", "right"])
        add_segment(dataset, "left", np.zeros((10, 2)))

        summary = dataset_summary(dataset)

        self.assertEqual(summary["gesture_count"], 4)
        self.assertEqual(summary["segment_count"], 1)
        self.assertEqual(summary["gestures"]["left"]["samples"], 10)


if __name__ == "__main__":
    unittest.main()
