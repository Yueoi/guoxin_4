from __future__ import annotations

import numpy as np


def make_windows(data: np.ndarray, window_size: int, stride: int) -> np.ndarray:
    """Slice one EMG segment into overlapping windows with shape (W, N, C)."""
    samples = np.asarray(data, dtype=np.float64)
    if samples.ndim != 2:
        raise ValueError(f"data must be a 2D array, got shape {samples.shape}")
    if samples.shape[0] == 0:
        raise ValueError("data must contain at least one sample")
    if not np.isfinite(samples).all():
        raise ValueError("data contains NaN or infinite values")
    if window_size <= 0:
        raise ValueError("window_size must be positive")
    if stride <= 0:
        raise ValueError("stride must be positive")

    sample_count, channel_count = samples.shape
    if sample_count < window_size:
        return np.empty((0, window_size, channel_count), dtype=np.float64)

    starts = range(0, sample_count - window_size + 1, stride)
    windows = [samples[start : start + window_size] for start in starts]
    return np.stack(windows, axis=0)
