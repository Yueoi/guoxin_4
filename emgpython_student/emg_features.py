from __future__ import annotations

from typing import Iterable

import numpy as np
from scipy import signal

from ads_filter import EmgFilter

DEFAULT_WINDOW_SIZE = 200
DEFAULT_STRIDE = 150
DEFAULT_SAMPLE_RATE = 500
DEFAULT_CHANNEL_COUNT = 2
DEFAULT_INACTIVE_STD_THRESHOLD = 1e-9


def normalize_gesture_label(label: str) -> str:
    text = str(label).strip().lower()
    if text in {"fist", "grip"}:
        return "grip"
    if text in {"open", "hand_open"}:
        return "open"
    if text in {"relax", "rest"}:
        return "relax"
    return text


def make_windows(data: np.ndarray, window_size: int, stride: int) -> np.ndarray:
    array = np.asarray(data, dtype=np.float64)
    if array.ndim != 2:
        raise ValueError(f"data must be 2D, got shape {array.shape}")
    if window_size <= 0 or stride <= 0:
        raise ValueError("window_size and stride must be positive")
    if array.shape[0] < window_size:
        return np.empty((0, window_size, array.shape[1]), dtype=np.float64)

    windows = []
    for start in range(0, array.shape[0] - window_size + 1, stride):
        windows.append(array[start : start + window_size])
    return np.asarray(windows, dtype=np.float64)


def select_active_channels(
    segments: Iterable[np.ndarray],
    *,
    std_threshold: float = DEFAULT_INACTIVE_STD_THRESHOLD,
) -> list[int]:
    active: list[int] | None = None
    for segment in segments:
        array = np.asarray(segment, dtype=np.float64)
        if array.ndim != 2 or array.shape[0] == 0:
            continue
        current = [idx for idx, value in enumerate(np.std(array, axis=0)) if value > std_threshold]
        if active is None:
            active = current
        else:
            active = sorted(set(active) | set(current))
    return active or [0]


def preprocess_window(window: np.ndarray, active_channels: list[int] | None = None) -> np.ndarray:
    data = np.asarray(window, dtype=np.float64)
    if data.ndim != 2:
        raise ValueError(f"window must be 2D, got shape {data.shape}")
    if active_channels is not None:
        data = data[:, active_channels]
    # Remove the large DC offset that appears in raw ADS samples.
    return data - np.mean(data, axis=0, keepdims=True)


def apply_project_filters(segment: np.ndarray, sample_rate: int) -> np.ndarray:
    data = np.asarray(segment, dtype=np.float64)
    if data.ndim != 2:
        raise ValueError(f"segment must be 2D, got shape {data.shape}")
    filters = [EmgFilter() for _ in range(data.shape[1])]
    output = np.empty_like(data, dtype=np.float64)
    for row_index, row in enumerate(data):
        for channel_index in range(data.shape[1]):
            output[row_index, channel_index] = filters[channel_index].process_sample(sample_rate, float(row[channel_index]))
    return output


def preprocess_segment(
    segment: np.ndarray,
    *,
    sample_rate: int,
    preprocessing: str = "project_filter",
) -> np.ndarray:
    data = np.asarray(segment, dtype=np.float64)
    if data.ndim != 2:
        raise ValueError(f"segment must be 2D, got shape {data.shape}")
    if data.shape[0] == 0:
        return data.copy()

    if preprocessing == "none":
        return data.copy()
    if preprocessing == "center":
        return data - np.mean(data, axis=0, keepdims=True)
    if preprocessing == "project_filter":
        filtered = apply_project_filters(data, sample_rate)
        return filtered - np.mean(filtered, axis=0, keepdims=True)
    raise ValueError(f"unknown preprocessing mode: {preprocessing}")


def _zero_crossings(x: np.ndarray, threshold: float = 1e-6) -> float:
    if x.size < 2:
        return 0.0
    diff = np.abs(np.diff(x))
    sign_change = x[:-1] * x[1:] < 0
    return float(np.sum((diff > threshold) & sign_change) / x.size)


def _slope_sign_changes(x: np.ndarray, threshold: float = 1e-6) -> float:
    if x.size < 3:
        return 0.0
    diff1 = x[1:-1] - x[:-2]
    diff2 = x[1:-1] - x[2:]
    sign_change = diff1 * diff2 > 0
    valid = (np.abs(diff1) > threshold) | (np.abs(diff2) > threshold)
    return float(np.sum(sign_change & valid) / x.size)


def _waveform_length(x: np.ndarray) -> float:
    if x.size < 2:
        return 0.0
    return float(np.sum(np.abs(np.diff(x))) / x.size)


def _frequency_features(x: np.ndarray, sample_rate: int) -> tuple[float, float]:
    if x.size < 4 or np.allclose(x, x[0]):
        return 0.0, 0.0
    nperseg = min(128, x.size)
    freq, pxx = signal.welch(x, fs=sample_rate, nperseg=nperseg)
    power = float(np.trapezoid(pxx, freq))
    if power <= 0:
        return 0.0, 0.0
    mean_freq = float(np.trapezoid(freq * pxx, freq) / power)
    cumulative = np.cumsum(pxx)
    median_idx = int(np.searchsorted(cumulative, cumulative[-1] / 2.0))
    median_freq = float(freq[min(median_idx, freq.size - 1)])
    return mean_freq, median_freq


def extract_window_features(
    window: np.ndarray,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    *,
    active_channels: list[int] | None = None,
) -> np.ndarray:
    data = preprocess_window(window, active_channels=active_channels)
    if data.shape[0] == 0:
        raise ValueError("window must not be empty")
    if not np.isfinite(data).all():
        raise ValueError("window contains NaN or infinite values")

    features: list[float] = []
    for ch in range(data.shape[1]):
        x = data[:, ch]
        rectified = np.abs(x)
        if x.size >= 21:
            envelope = signal.savgol_filter(rectified, 21, 3, mode="interp")
        else:
            envelope = rectified
        rms = float(np.sqrt(np.mean(x * x)))
        mav = float(np.mean(rectified))
        wl = _waveform_length(x)
        zc = _zero_crossings(x)
        ssc = _slope_sign_changes(x)
        var = float(np.var(x))
        mean_value = float(np.mean(x))
        abs_max = float(np.max(rectified))
        mean_freq, median_freq = _frequency_features(x, sample_rate)
        envelope_mean = float(np.mean(envelope))
        envelope_std = float(np.std(envelope))
        envelope_max = float(np.max(envelope))
        features.extend(
            [
                rms,
                mav,
                wl,
                zc,
                ssc,
                var,
                mean_value,
                abs_max,
                envelope_mean,
                envelope_std,
                envelope_max,
                mean_freq,
                median_freq,
            ]
        )

    if data.shape[1] >= 2:
        ch0 = data[:, 0]
        ch1 = data[:, 1]
        corr = 0.0 if np.std(ch0) == 0 or np.std(ch1) == 0 else float(np.corrcoef(ch0, ch1)[0, 1])
        diff_rms = float(np.sqrt(np.mean((ch0 - ch1) ** 2)))
        features.extend([corr, diff_rms])

    return np.asarray(features, dtype=np.float64)


def feature_names(channel_count: int = DEFAULT_CHANNEL_COUNT) -> list[str]:
    names: list[str] = []
    per_channel = [
        "rms",
        "mav",
        "wl",
        "zc",
        "ssc",
        "var",
        "mean",
        "abs_max",
        "envelope_mean",
        "envelope_std",
        "envelope_max",
        "mean_freq",
        "median_freq",
    ]
    for ch in range(channel_count):
        names.extend([f"ch{ch+1}_{name}" for name in per_channel])
    if channel_count >= 2:
        names.extend(["ch1_ch2_corr", "ch1_ch2_diff_rms"])
    return names


def windows_from_segments(
    segments: Iterable[np.ndarray],
    *,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    window_size: int = DEFAULT_WINDOW_SIZE,
    stride: int = DEFAULT_STRIDE,
    active_channels: list[int] | None = None,
) -> np.ndarray:
    windows = []
    for segment in segments:
        windows.extend(make_windows(segment, window_size=window_size, stride=stride))
    if not windows:
        channel_count = len(active_channels) if active_channels is not None else DEFAULT_CHANNEL_COUNT
        return np.empty((0, len(feature_names(channel_count)),), dtype=np.float64)
    return np.asarray(
        [extract_window_features(w, sample_rate=sample_rate, active_channels=active_channels) for w in windows],
        dtype=np.float64,
    )
