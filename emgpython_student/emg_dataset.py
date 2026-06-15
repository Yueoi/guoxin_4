from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_GESTURES = ("front", "back", "left", "right")
DEFAULT_CHANNEL_COUNT = 2
DATASET_FORMAT_VERSION = 1


def create_empty_dataset(gesture_names: tuple[str, ...] | list[str] = DEFAULT_GESTURES) -> dict[str, list[np.ndarray]]:
    """Create the standard gesture -> segments dataset container."""
    names = tuple(gesture_names)
    if not names:
        raise ValueError("gesture_names must contain at least one gesture")
    if len(set(names)) != len(names):
        raise ValueError("gesture_names must be unique")
    return {name: [] for name in names}


def normalize_segment(segment: np.ndarray, channel_count: int = DEFAULT_CHANNEL_COUNT) -> np.ndarray:
    """Return one EMG segment as a float64 array with shape (N, channel_count)."""
    data = np.asarray(segment, dtype=np.float64)
    if data.ndim != 2:
        raise ValueError(f"segment must be a 2D array, got shape {data.shape}")
    if data.shape[1] != channel_count:
        raise ValueError(f"segment must have {channel_count} channels, got shape {data.shape}")
    if data.shape[0] == 0:
        raise ValueError("segment must contain at least one sample")
    if not np.isfinite(data).all():
        raise ValueError("segment contains NaN or infinite values")
    return data.copy()


def add_segment(
    dataset: dict[str, list[np.ndarray]],
    gesture_name: str,
    segment: np.ndarray,
    channel_count: int = DEFAULT_CHANNEL_COUNT,
) -> dict[str, list[np.ndarray]]:
    """Append one validated segment to a gesture class."""
    if gesture_name not in dataset:
        raise KeyError(f"unknown gesture_name {gesture_name!r}; known gestures: {list(dataset)}")
    dataset[gesture_name].append(normalize_segment(segment, channel_count=channel_count))
    return dataset


def dataset_summary(dataset: dict[str, list[np.ndarray]], channel_count: int = DEFAULT_CHANNEL_COUNT) -> dict[str, Any]:
    """Validate a dataset and return class/sample counts for quick checks."""
    summary: dict[str, Any] = {
        "gesture_count": len(dataset),
        "segment_count": 0,
        "sample_count": 0,
        "gestures": {},
    }
    for gesture_name, segments in dataset.items():
        if not isinstance(segments, list):
            raise ValueError(f"dataset[{gesture_name!r}] must be a list of segments")
        lengths = []
        for segment in segments:
            normalized = normalize_segment(segment, channel_count=channel_count)
            lengths.append(int(normalized.shape[0]))
        summary["gestures"][gesture_name] = {
            "segments": len(segments),
            "samples": int(sum(lengths)),
            "min_len": int(min(lengths)) if lengths else 0,
            "max_len": int(max(lengths)) if lengths else 0,
        }
        summary["segment_count"] += len(segments)
        summary["sample_count"] += int(sum(lengths))
    return summary


def dataset_to_segments_labels(
    dataset: dict[str, list[np.ndarray]],
    channel_count: int = DEFAULT_CHANNEL_COUNT,
) -> tuple[list[np.ndarray], np.ndarray]:
    """Flatten the standard dataset into segment and label lists for training."""
    segments: list[np.ndarray] = []
    labels: list[str] = []
    for gesture_name in dataset:
        for segment in dataset[gesture_name]:
            segments.append(normalize_segment(segment, channel_count=channel_count))
            labels.append(gesture_name)
    return segments, np.asarray(labels, dtype=str)


def save_dataset(
    dataset: dict[str, list[np.ndarray]],
    output_path: str | Path,
    *,
    sample_rate: int = 500,
    use_filtered: bool = True,
    channel_count: int = DEFAULT_CHANNEL_COUNT,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Save a gesture dataset as a compressed NPZ file without pickle."""
    output = Path(output_path)
    if output.suffix.lower() != ".npz":
        output = output.with_suffix(".npz")
    output.parent.mkdir(parents=True, exist_ok=True)

    segments, labels = dataset_to_segments_labels(dataset, channel_count=channel_count)
    summary = dataset_summary(dataset, channel_count=channel_count)
    meta = {
        "format": "emg_gesture_dataset_npz",
        "format_version": DATASET_FORMAT_VERSION,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "gesture_names": list(dataset.keys()),
        "sample_rate": int(sample_rate),
        "use_filtered": bool(use_filtered),
        "channel_count": int(channel_count),
        "summary": summary,
    }
    if metadata:
        meta.update(metadata)

    arrays: dict[str, np.ndarray] = {
        "metadata_json": np.asarray(json.dumps(meta, ensure_ascii=False, indent=2)),
        "labels": labels,
        "segment_keys": np.asarray([f"segment_{i:04d}" for i in range(len(segments))], dtype=str),
    }
    for i, segment in enumerate(segments):
        arrays[f"segment_{i:04d}"] = segment

    np.savez_compressed(output, **arrays)
    return output


def load_dataset(path: str | Path) -> tuple[dict[str, list[np.ndarray]], dict[str, Any]]:
    """Load a dataset saved by save_dataset()."""
    source = Path(path)
    with np.load(source, allow_pickle=False) as npz:
        metadata = json.loads(str(npz["metadata_json"]))
        labels = np.asarray(npz["labels"], dtype=str)
        segment_keys = np.asarray(npz["segment_keys"], dtype=str)
        gesture_names = metadata.get("gesture_names") or list(dict.fromkeys(labels.tolist()))
        dataset = create_empty_dataset(tuple(gesture_names))

        for key, label in zip(segment_keys, labels):
            dataset[str(label)].append(np.asarray(npz[str(key)], dtype=np.float64))

    return dataset, metadata


def load_segments_labels(path: str | Path) -> tuple[list[np.ndarray], np.ndarray, dict[str, Any]]:
    """Load the training-friendly segments, labels, metadata triple."""
    dataset, metadata = load_dataset(path)
    channel_count = int(metadata.get("channel_count", DEFAULT_CHANNEL_COUNT))
    segments, labels = dataset_to_segments_labels(dataset, channel_count=channel_count)
    return segments, labels, metadata
