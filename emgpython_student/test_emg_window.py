from __future__ import annotations

import unittest

import numpy as np

from emg_window import make_windows


class EmgWindowTests(unittest.TestCase):
    def test_make_windows_returns_expected_shape(self):
        segment = np.column_stack([np.arange(10), np.arange(10) + 100.0])
        windows = make_windows(segment, window_size=4, stride=2)

        self.assertEqual(windows.shape, (4, 4, 2))
        np.testing.assert_allclose(windows[0, 0], [0.0, 100.0])
        np.testing.assert_allclose(windows[-1, -1], [9.0, 109.0])

    def test_make_windows_returns_empty_for_short_segment(self):
        segment = np.ones((3, 2))
        windows = make_windows(segment, window_size=5, stride=2)
        self.assertEqual(windows.shape, (0, 5, 2))


if __name__ == "__main__":
    unittest.main()
