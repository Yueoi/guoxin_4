from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import LabelEncoder

from emg_dataset import load_dataset
from emg_features import (
    DEFAULT_SAMPLE_RATE,
    DEFAULT_STRIDE,
    DEFAULT_WINDOW_SIZE,
    extract_window_features,
    feature_names,
    make_windows,
    normalize_gesture_label,
    preprocess_segment,
    select_active_channels,
)
from model_io import save_model_bundle


def _build_window_dataset(
    dataset: dict[str, list[np.ndarray]],
    sample_rate: int,
    window_size: int,
    stride: int,
    *,
    active_channels: list[int],
    preprocessing: str,
):
    records = []
    groups = []
    labels = []

    for label, segments in dataset.items():
        normalized_label = normalize_gesture_label(label)
        for segment_index, segment in enumerate(segments):
            prepared = preprocess_segment(
                segment,
                sample_rate=sample_rate,
                preprocessing=preprocessing,
            )
            windows = make_windows(prepared, window_size=window_size, stride=stride)
            for window_index, window in enumerate(windows):
                records.append(
                    extract_window_features(
                        window,
                        sample_rate=sample_rate,
                        active_channels=active_channels,
                    )
                )
                labels.append(normalized_label)
                groups.append(f"{normalized_label}:{segment_index}")

    return np.asarray(records, dtype=np.float64), np.asarray(labels, dtype=str), np.asarray(groups, dtype=str)


def train_model(
    dataset_path: str | Path,
    output_path: str | Path = "models/emg_gesture_rf.joblib",
    *,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    window_size: int = DEFAULT_WINDOW_SIZE,
    stride: int = DEFAULT_STRIDE,
    test_size: float = 0.2,
    random_state: int = 42,
    preprocessing: str = "project_filter",
):
    dataset, metadata = load_dataset(dataset_path)
    unsupported_labels = [
        label for label in dataset.keys() if normalize_gesture_label(label) not in {"open", "grip"}
    ]
    if unsupported_labels:
        raise ValueError(f"D group only supports open/grip, got labels: {unsupported_labels}")
    resolved_sample_rate = int(metadata.get("sample_rate", sample_rate))
    all_segments = [
        preprocess_segment(segment, sample_rate=resolved_sample_rate, preprocessing=preprocessing)
        for segments in dataset.values()
        for segment in segments
    ]
    active_channels = select_active_channels(all_segments)
    features, labels, groups = _build_window_dataset(
        dataset,
        sample_rate=resolved_sample_rate,
        window_size=window_size,
        stride=stride,
        active_channels=active_channels,
        preprocessing=preprocessing,
    )

    if features.size == 0:
        raise ValueError("No windows were generated from the dataset")

    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    train_idx, test_idx = next(splitter.split(features, labels, groups))

    x_train, x_test = features[train_idx], features[test_idx]
    y_train, y_test = labels[train_idx], labels[test_idx]

    encoder = LabelEncoder()
    y_train_enc = encoder.fit_transform(y_train)
    y_test_enc = encoder.transform(y_test)

    model = RandomForestClassifier(n_estimators=400, random_state=random_state, class_weight="balanced", n_jobs=-1)
    model.fit(x_train, y_train_enc)
    pred_enc = model.predict(x_test)

    accuracy = accuracy_score(y_test_enc, pred_enc)
    report = classification_report(
        y_test_enc,
        pred_enc,
        target_names=encoder.classes_,
        zero_division=0,
    )
    matrix = confusion_matrix(y_test_enc, pred_enc)

    split_accuracies: list[float] = []
    cv_splitter = GroupShuffleSplit(n_splits=20, test_size=test_size, random_state=random_state)
    for cv_train_idx, cv_test_idx in cv_splitter.split(features, labels, groups):
        cv_model = RandomForestClassifier(
            n_estimators=400,
            random_state=random_state,
            class_weight="balanced",
            n_jobs=-1,
        )
        cv_model.fit(features[cv_train_idx], encoder.transform(labels[cv_train_idx]))
        cv_pred = cv_model.predict(features[cv_test_idx])
        cv_true = encoder.transform(labels[cv_test_idx])
        split_accuracies.append(float(accuracy_score(cv_true, cv_pred)))

    bundle = {
        "model": model,
        "label_encoder": encoder,
        "labels": encoder.classes_.tolist(),
        "sample_rate": resolved_sample_rate,
        "window_size": int(window_size),
        "stride": int(stride),
        "preprocessing": preprocessing,
        "channel_count": int(metadata.get("channel_count", 2)),
        "active_channels": active_channels,
        "feature_names": feature_names(len(active_channels)),
        "accuracy": float(accuracy),
        "cv_accuracy_mean": float(np.mean(split_accuracies)),
        "cv_accuracy_std": float(np.std(split_accuracies)),
        "metadata": metadata,
        "class_counts": Counter(labels.tolist()),
    }
    model_path = save_model_bundle(bundle, output_path)

    print(f"saved: {model_path}")
    print(f"windows: {len(features)}")
    print(f"active_channels: {active_channels}")
    print(f"preprocessing: {preprocessing}")
    print(f"accuracy: {accuracy:.4f}")
    print(f"cv_accuracy_mean: {np.mean(split_accuracies):.4f}")
    print(f"cv_accuracy_std: {np.std(split_accuracies):.4f}")
    print("confusion_matrix:")
    print(matrix)
    print(report)
    return bundle


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a 2-class EMG gesture model for open/grip")
    parser.add_argument("--data", default="datasets/gesture_dataset_demo.npz")
    parser.add_argument("--output", default="models/emg_gesture_rf.joblib")
    parser.add_argument("--sample-rate", type=int, default=DEFAULT_SAMPLE_RATE)
    parser.add_argument("--window-size", type=int, default=DEFAULT_WINDOW_SIZE)
    parser.add_argument("--stride", type=int, default=DEFAULT_STRIDE)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--preprocessing", choices=["none", "center", "project_filter"], default="project_filter")
    args = parser.parse_args()

    train_model(
        args.data,
        args.output,
        sample_rate=args.sample_rate,
        window_size=args.window_size,
        stride=args.stride,
        test_size=args.test_size,
        random_state=args.random_state,
        preprocessing=args.preprocessing,
    )


if __name__ == "__main__":
    main()
