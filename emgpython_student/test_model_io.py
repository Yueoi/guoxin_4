from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from model_io import load_model_bundle, save_model_bundle


class ModelIoTests(unittest.TestCase):
    def test_save_and_load_model_bundle(self):
        bundle = {
            "model": {"name": "dummy"},
            "labels": ["front", "back"],
            "sample_rate": 500,
            "window_size": 200,
            "stride": 100,
            "channel_count": 2,
            "feature_names": ["rms_ch1", "rms_ch2"],
        }

        with tempfile.TemporaryDirectory() as tmp:
            path = save_model_bundle(bundle, Path(tmp) / "demo_model.pkl")
            loaded = load_model_bundle(path)

        self.assertEqual(loaded["labels"], ["front", "back"])
        self.assertEqual(loaded["sample_rate"], 500)
        self.assertEqual(loaded["format"], "emg_gesture_model_bundle")


if __name__ == "__main__":
    unittest.main()
