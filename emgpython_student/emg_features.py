from __future__ import annotations

from collections.abc import Iterable

import numpy as np

DEFAULT_FEATURES = ("rms", "mav", "wl", "zc", "ssc", "var", "ar", "mpf")
SUPPORTED_FEATURES = frozenset(DEFAULT_FEATURES)


def _validate_window(window: np.ndarray) -> np.ndarray:
    data = np.asarray(window, dtype=np.float64)
    if data.ndim != 2:
        raise ValueError(f"window must be a 2D array, got shape {data.shape}")
    if data.shape[0] < 2:
        raise ValueError("window must contain at least two samples")
    if not np.isfinite(data).all():
        raise ValueError("window contains NaN or infinite values")
    return data


def _normalize_features(enabled_features: Iterable[str] | None) -> tuple[str, ...]:
    names = tuple(DEFAULT_FEATURES if enabled_features is None else enabled_features)
    if not names:
        raise ValueError("enabled_features must contain at least one feature")
    unknown = [name for name in names if name not in SUPPORTED_FEATURES]
    if unknown:
        raise ValueError(f"unsupported feature names: {unknown}")
    return names


def feature_rms(window: np.ndarray) -> np.ndarray:
    data = _validate_window(window)
    return np.sqrt(np.mean(data**2, axis=0))


def feature_mav(window: np.ndarray) -> np.ndarray:
    data = _validate_window(window)
    return np.mean(np.abs(data), axis=0)


def feature_wl(window: np.ndarray) -> np.ndarray:
    data = _validate_window(window)
    return np.sum(np.abs(np.diff(data, axis=0)), axis=0) / data.shape[0]


def feature_zc(window: np.ndarray, threshold: float = 1e-6) -> np.ndarray:
    data = _validate_window(window)
    left = data[:-1]
    right = data[1:]
    crossings = (left * right) < 0.0
    large_enough = np.abs(right - left) > threshold
    return np.sum(crossings & large_enough, axis=0) / data.shape[0]


def feature_ssc(window: np.ndarray, threshold: float = 1e-6) -> np.ndarray:
    data = _validate_window(window)
    if data.shape[0] < 3:
        return np.zeros(data.shape[1], dtype=np.float64)
    diff1 = data[2:] - data[1:-1]
    diff2 = data[1:-1] - data[:-2]
    same_direction = (diff1 * diff2) > 0.0
    large_enough = (np.abs(diff1) > threshold) | (np.abs(diff2) > threshold)
    return np.sum(same_direction & large_enough, axis=0) / data.shape[0]


def feature_var(window: np.ndarray) -> np.ndarray:
    data = _validate_window(window)
    return np.var(data, axis=0)


def _ar_coefficients_1d(signal_1d: np.ndarray, order: int) -> np.ndarray:
    if order <= 0:
        raise ValueError("ar_order must be positive")
    if signal_1d.shape[0] <= order:
        raise ValueError(
            f"window length {signal_1d.shape[0]} must be greater than ar_order {order}"
        )

    y = signal_1d[order:]
    x = np.column_stack([signal_1d[order - lag - 1 : -lag - 1] for lag in range(order)])
    coeffs, _, _, _ = np.linalg.lstsq(x, y, rcond=None)
    return coeffs.astype(np.float64, copy=False)


def feature_ar(window: np.ndarray, order: int = 7) -> np.ndarray:
    data = _validate_window(window)
    coeffs = [_ar_coefficients_1d(data[:, channel], order) for channel in range(data.shape[1])]
    return np.vstack(coeffs)


def feature_mpf(window: np.ndarray, fs: int) -> np.ndarray:
    data = _validate_window(window)
    if fs <= 0:
        raise ValueError("fs must be positive")

    centered = data - np.mean(data, axis=0, keepdims=True)
    freqs = np.fft.rfftfreq(centered.shape[0], d=1.0 / fs)
    spectrum = np.fft.rfft(centered, axis=0)
    power = np.abs(spectrum) ** 2
    total_power = np.sum(power, axis=0)
    safe_power = np.where(total_power > 0.0, total_power, 1.0)
    mpf = np.sum(freqs[:, None] * power, axis=0) / safe_power
    mpf[total_power <= 0.0] = 0.0
    return mpf


def get_feature_names(
    channel_count: int,
    *,
    enabled_features: Iterable[str] | None = None,
    ar_order: int = 7,
) -> list[str]:
    features = _normalize_features(enabled_features)
    if channel_count <= 0:
        raise ValueError("channel_count must be positive")

    names: list[str] = []
    for channel_index in range(channel_count):
        channel_name = f"ch{channel_index + 1}"
        for feature_name in features:
            if feature_name == "ar":
                for ar_index in range(ar_order):
                    names.append(f"ar_{ar_index + 1}_{channel_name}")
            else:
                names.append(f"{feature_name}_{channel_name}")
    return names


def extract_window_features(
    window: np.ndarray,
    fs: int,
    *,
    enabled_features: Iterable[str] | None = None,
    ar_order: int = 7,
    zc_threshold: float = 1e-6,
    ssc_threshold: float = 1e-6,
) -> np.ndarray:
    data = _validate_window(window)
    features = _normalize_features(enabled_features)

    per_feature: dict[str, np.ndarray] = {}
    if "rms" in features:
        per_feature["rms"] = feature_rms(data)
    if "mav" in features:
        per_feature["mav"] = feature_mav(data)
    if "wl" in features:
        per_feature["wl"] = feature_wl(data)
    if "zc" in features:
        per_feature["zc"] = feature_zc(data, threshold=zc_threshold)
    if "ssc" in features:
        per_feature["ssc"] = feature_ssc(data, threshold=ssc_threshold)
    if "var" in features:
        per_feature["var"] = feature_var(data)
    if "ar" in features:
        per_feature["ar"] = feature_ar(data, order=ar_order)
    if "mpf" in features:
        per_feature["mpf"] = feature_mpf(data, fs=fs)

    rows: list[np.ndarray] = []
    for channel_index in range(data.shape[1]):
        channel_values: list[float] = []
        for feature_name in features:
            value = per_feature[feature_name]
            if feature_name == "ar":
                channel_values.extend(value[channel_index].tolist())
            else:
                channel_values.append(float(value[channel_index]))
        rows.append(np.asarray(channel_values, dtype=np.float64))

    return np.concatenate(rows)


def extract_features_from_windows(
    windows: np.ndarray,
    fs: int,
    *,
    enabled_features: Iterable[str] | None = None,
    ar_order: int = 7,
    zc_threshold: float = 1e-6,
    ssc_threshold: float = 1e-6,
) -> tuple[np.ndarray, list[str]]:
    data = np.asarray(windows, dtype=np.float64)
    if data.ndim != 3:
        raise ValueError(f"windows must be a 3D array, got shape {data.shape}")
    if data.shape[0] == 0:
        names = get_feature_names(
            channel_count=data.shape[2],
            enabled_features=enabled_features,
            ar_order=ar_order,
        )
        return np.empty((0, len(names)), dtype=np.float64), names

    names = get_feature_names(
        channel_count=data.shape[2],
        enabled_features=enabled_features,
        ar_order=ar_order,
    )
    matrix = np.vstack(
        [
            extract_window_features(
                window,
                fs,
                enabled_features=enabled_features,
                ar_order=ar_order,
                zc_threshold=zc_threshold,
                ssc_threshold=ssc_threshold,
            )
            for window in data
        ]
    )
    return matrix, names
