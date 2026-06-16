from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Any

import numpy as np

from emg_features import extract_window_features, preprocess_segment
from model_io import load_model_bundle


class EmgOnlinePredictor:
    def __init__(
        self,
        model_bundle: dict[str, Any],
        *,
        sample_rate: int | None = None,
        channel_count: int | None = None,
    ):
        self.model_bundle = dict(model_bundle)
        self.model = self.model_bundle["model"]
        self.label_encoder = self.model_bundle.get("label_encoder")
        self.labels = list(self.model_bundle.get("labels", []))
        self.window_size = int(self.model_bundle.get("window_size", 200))
        self.stride = int(self.model_bundle.get("stride", self.window_size))
        self.sample_rate = int(sample_rate or self.model_bundle.get("sample_rate", 500))
        self.preprocessing = str(self.model_bundle.get("preprocessing", "project_filter"))
        self.active_channels = self.model_bundle.get("active_channels")
        self.channel_count = int(channel_count or self.model_bundle.get("channel_count", 2))

        self._buffer: deque[np.ndarray] = deque(maxlen=self.window_size)
        self._samples_since_prediction = 0
        self._last_result: dict[str, Any] | None = None

    @classmethod
    def from_path(
        cls,
        model_path: str | Path,
        *,
        sample_rate: int | None = None,
        channel_count: int | None = None,
    ) -> "EmgOnlinePredictor":
        return cls(load_model_bundle(model_path), sample_rate=sample_rate, channel_count=channel_count)

    def reset(self) -> None:
        self._buffer.clear()
        self._samples_since_prediction = 0
        self._last_result = None

    def push_samples(self, samples: np.ndarray) -> int:
        data = np.asarray(samples, dtype=np.float64)
        if data.size == 0:
            return len(self._buffer)
        if data.ndim != 2:
            raise ValueError(f"samples must be 2D, got shape {data.shape}")
        if data.shape[1] < self.channel_count:
            raise ValueError(f"samples must have at least {self.channel_count} channels, got shape {data.shape}")

        for row in data[:, : self.channel_count]:
            self._buffer.append(np.asarray(row, dtype=np.float64))
            self._samples_since_prediction += 1
        return len(self._buffer)

    def ready(self) -> bool:
        return len(self._buffer) >= self.window_size

    def predict_latest(self, force: bool = False) -> dict[str, Any] | None:
        if not self.ready():
            return None
        if not force and self._last_result is not None and self._samples_since_prediction < self.stride:
            return self._last_result

        window = np.asarray(self._buffer, dtype=np.float64)
        prepared = preprocess_segment(window, sample_rate=self.sample_rate, preprocessing=self.preprocessing)
        features = extract_window_features(
            prepared,
            sample_rate=self.sample_rate,
            active_channels=self.active_channels,
        ).reshape(1, -1)

        pred_index = int(np.asarray(self.model.predict(features)).reshape(-1)[0])
        if self.label_encoder is not None:
            label = str(self.label_encoder.inverse_transform([pred_index])[0])
        elif self.labels:
            label = str(self.labels[pred_index])
        else:
            label = str(pred_index)

        confidence = None
        probabilities = None
        if hasattr(self.model, "predict_proba"):
            proba = np.asarray(self.model.predict_proba(features), dtype=np.float64)
            if proba.ndim == 2 and proba.shape[0] > 0:
                probabilities = proba[0]
                confidence = float(np.max(probabilities))

        self._samples_since_prediction = 0
        self._last_result = {
            "label": label,
            "confidence": confidence,
            "probabilities": probabilities,
            "sample_rate": self.sample_rate,
            "window_size": self.window_size,
            "stride": self.stride,
        }
        return self._last_result
