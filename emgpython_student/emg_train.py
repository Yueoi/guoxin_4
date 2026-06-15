from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
from scipy import signal

from emg_dataset import load_segments_labels
from emg_features import DEFAULT_FEATURES, extract_features_from_windows
from emg_window import make_windows
from model_io import save_model_bundle


def _require_sklearn():
    try:
        from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.metrics import accuracy_score, classification_report
        from sklearn.model_selection import StratifiedKFold, train_test_split
        from sklearn.neighbors import KNeighborsClassifier
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        from sklearn.svm import SVC
    except ImportError as exc:
        raise ImportError(
            "emg_train.py requires scikit-learn. Install it with "
            "'pip install scikit-learn' or add it from requirements.txt."
        ) from exc
    return (
        RandomForestClassifier,
        LinearDiscriminantAnalysis,
        KNeighborsClassifier,
        SVC,
        StandardScaler,
        make_pipeline,
        accuracy_score,
        classification_report,
        train_test_split,
        StratifiedKFold,
    )


def build_window_feature_dataset(
    segments: list[np.ndarray],
    labels: np.ndarray,
    *,
    sample_rate: int,
    window_size: int = 200,
    stride: int = 100,
    enabled_features: tuple[str, ...] = DEFAULT_FEATURES,
    ar_order: int = 7,
    zc_threshold: float = 1e-6,
    ssc_threshold: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray, list[str], list[int]]:
    """Convert labeled EMG segments into a window-level feature matrix."""
    if len(segments) != len(labels):
        raise ValueError("segments and labels must have the same length")
    if not segments:
        raise ValueError("segments must not be empty")

    feature_blocks: list[np.ndarray] = []
    window_labels: list[str] = []
    window_counts: list[int] = []
    feature_names: list[str] | None = None

    for index, (segment, label) in enumerate(zip(segments, labels)):
        windows = make_windows(segment, window_size=window_size, stride=stride)
        if windows.shape[0] == 0:
            raise ValueError(
                f"segment {index} for label {label!r} is shorter than window_size={window_size}"
            )
        features, names = extract_features_from_windows(
            windows,
            fs=sample_rate,
            enabled_features=enabled_features,
            ar_order=ar_order,
            zc_threshold=zc_threshold,
            ssc_threshold=ssc_threshold,
        )
        if feature_names is None:
            feature_names = names
        feature_blocks.append(features)
        window_labels.extend([str(label)] * features.shape[0])
        window_counts.append(int(features.shape[0]))

    return (
        np.vstack(feature_blocks),
        np.asarray(window_labels, dtype=str),
        feature_names or [],
        window_counts,
    )


def aggregate_window_features(
    feature_matrix: np.ndarray,
    feature_names: list[str],
) -> tuple[np.ndarray, list[str]]:
    """Aggregate one segment's window-level feature matrix into one segment-level vector."""
    data = np.asarray(feature_matrix, dtype=np.float64)
    if data.ndim != 2:
        raise ValueError(f"feature_matrix must be a 2D array, got shape {data.shape}")
    if data.shape[0] == 0:
        raise ValueError("feature_matrix must contain at least one window")

    reducers = (
        ("mean", np.mean(data, axis=0)),
        ("std", np.std(data, axis=0)),
        ("max", np.max(data, axis=0)),
        ("min", np.min(data, axis=0)),
    )
    vector = np.concatenate([values for _, values in reducers])
    names = [f"{name}_{suffix}" for suffix, _ in reducers for name in feature_names]
    return vector, names


def build_segment_feature_dataset(
    segments: list[np.ndarray],
    labels: np.ndarray,
    *,
    sample_rate: int,
    window_size: int = 200,
    stride: int = 100,
    enabled_features: tuple[str, ...] = DEFAULT_FEATURES,
    ar_order: int = 7,
    zc_threshold: float = 1e-6,
    ssc_threshold: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray, list[str], list[int]]:
    """Convert segments into one aggregated feature vector per segment."""
    if len(segments) != len(labels):
        raise ValueError("segments and labels must have the same length")
    if not segments:
        raise ValueError("segments must not be empty")

    rows: list[np.ndarray] = []
    window_counts: list[int] = []
    segment_feature_names: list[str] | None = None

    for segment, label in zip(segments, labels):
        del label
        windows = make_windows(segment, window_size=window_size, stride=stride)
        if windows.shape[0] == 0:
            raise ValueError(f"segment is shorter than window_size={window_size}")
        window_features, window_feature_names = extract_features_from_windows(
            windows,
            fs=sample_rate,
            enabled_features=enabled_features,
            ar_order=ar_order,
            zc_threshold=zc_threshold,
            ssc_threshold=ssc_threshold,
        )
        aggregated, names = aggregate_window_features(window_features, window_feature_names)
        rows.append(aggregated)
        window_counts.append(int(window_features.shape[0]))
        if segment_feature_names is None:
            segment_feature_names = names

    return (
        np.vstack(rows),
        np.asarray(labels, dtype=str),
        segment_feature_names or [],
        window_counts,
    )


def _zscore_segment(segment: np.ndarray) -> np.ndarray:
    data = np.asarray(segment, dtype=np.float64)
    centered = data - np.mean(data, axis=0, keepdims=True)
    scale = np.std(centered, axis=0, keepdims=True)
    scale[scale < 1e-8] = 1.0
    return centered / scale


def _resampled_raw_representation(segment: np.ndarray, resample_length: int) -> np.ndarray:
    data = _zscore_segment(segment)
    resampled = signal.resample(data, resample_length, axis=0)
    return resampled.reshape(-1)


def _fft_representation(segment: np.ndarray, fft_bins: int) -> np.ndarray:
    data = _zscore_segment(segment)
    magnitude = np.abs(np.fft.rfft(data, axis=0))[:fft_bins]
    magnitude = magnitude / (np.linalg.norm(magnitude, axis=0, keepdims=True) + 1e-8)
    return magnitude.reshape(-1)


def build_resampled_segment_feature_dataset(
    segments: list[np.ndarray],
    labels: np.ndarray,
    *,
    resample_length: int = 256,
    fft_bins: int = 128,
) -> tuple[np.ndarray, np.ndarray, list[str], list[int]]:
    """Convert each segment into one hybrid waveform+FFT feature vector."""
    if len(segments) != len(labels):
        raise ValueError("segments and labels must have the same length")
    if not segments:
        raise ValueError("segments must not be empty")
    if resample_length <= 0:
        raise ValueError("resample_length must be positive")
    if fft_bins <= 0:
        raise ValueError("fft_bins must be positive")

    rows: list[np.ndarray] = []
    window_counts: list[int] = []
    feature_names: list[str] | None = None

    for segment in segments:
        raw_vector = _resampled_raw_representation(segment, resample_length=resample_length)
        fft_vector = _fft_representation(segment, fft_bins=fft_bins)
        rows.append(np.concatenate([raw_vector, fft_vector]))
        window_counts.append(1)

        if feature_names is None:
            channel_count = int(np.asarray(segment).shape[1])
            names: list[str] = []
            for sample_index in range(resample_length):
                for channel_index in range(channel_count):
                    names.append(f"raw_t{sample_index:03d}_ch{channel_index + 1}")
            for bin_index in range(fft_bins):
                for channel_index in range(channel_count):
                    names.append(f"fft_f{bin_index:03d}_ch{channel_index + 1}")
            feature_names = names

    return (
        np.vstack(rows),
        np.asarray(labels, dtype=str),
        feature_names or [],
        window_counts,
    )


def split_segments(
    segments: list[np.ndarray],
    labels: np.ndarray,
    *,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[list[np.ndarray], list[np.ndarray], np.ndarray, np.ndarray]:
    """Split segment-level data to avoid train/test leakage across adjacent windows."""
    *_, train_test_split, _ = _require_sklearn()

    if len(segments) != len(labels):
        raise ValueError("segments and labels must have the same length")
    if not 0.0 < test_size < 1.0:
        raise ValueError("test_size must be between 0 and 1")

    total_count = len(labels)
    label_counts = Counter(labels.tolist())
    class_count = len(label_counts)
    can_stratify = class_count > 1 and min(label_counts.values()) >= 2

    requested_test_count = int(np.ceil(total_count * test_size))
    requested_train_count = total_count - requested_test_count
    effective_test_size = float(test_size)
    stratify = None

    if can_stratify:
        min_test_count = class_count
        min_train_count = class_count
        if requested_test_count < min_test_count or requested_train_count < min_train_count:
            adjusted_test_count = max(requested_test_count, min_test_count)
            adjusted_test_count = min(adjusted_test_count, total_count - min_train_count)
            if adjusted_test_count < min_test_count:
                can_stratify = False
            else:
                effective_test_size = adjusted_test_count / total_count

        if can_stratify:
            stratify = labels

    train_segments, test_segments, train_labels, test_labels = train_test_split(
        list(segments),
        np.asarray(labels, dtype=str),
        test_size=effective_test_size,
        random_state=random_state,
        stratify=stratify,
    )
    return train_segments, test_segments, train_labels, test_labels


def train_model(
    train_x: np.ndarray,
    train_y: np.ndarray,
    *,
    model_name: str = "rf",
    n_estimators: int = 200,
    random_state: int = 42,
    n_jobs: int = -1,
) -> Any:
    (
        RandomForestClassifier,
        LinearDiscriminantAnalysis,
        KNeighborsClassifier,
        SVC,
        StandardScaler,
        make_pipeline,
        *_,
    ) = _require_sklearn()
    from sklearn.svm import LinearSVC

    if model_name == "rf":
        model = RandomForestClassifier(
            n_estimators=n_estimators,
            random_state=random_state,
            n_jobs=n_jobs,
            class_weight="balanced_subsample",
        )
    elif model_name == "lda":
        model = make_pipeline(StandardScaler(), LinearDiscriminantAnalysis())
    elif model_name == "svm":
        model = make_pipeline(StandardScaler(), SVC(C=3.0, kernel="rbf", gamma="scale"))
    elif model_name == "svm_linear":
        model = make_pipeline(StandardScaler(), LinearSVC(C=0.5, dual=False, max_iter=30000))
    elif model_name == "knn":
        model = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=3))
    else:
        raise ValueError(f"unsupported model_name {model_name!r}")

    model.fit(train_x, train_y)
    return model


def evaluate_model(model, test_x: np.ndarray, test_y: np.ndarray) -> dict[str, Any]:
    *_, accuracy_score, classification_report, _, _ = _require_sklearn()
    predict_y = model.predict(test_x)
    accuracy = float(accuracy_score(test_y, predict_y))
    report = classification_report(test_y, predict_y, output_dict=True, zero_division=0)
    return {
        "accuracy": accuracy,
        "classification_report": report,
    }


def cross_validate_training(
    segments: list[np.ndarray],
    labels: np.ndarray,
    *,
    sample_rate: int,
    representation: str,
    model_name: str,
    window_size: int,
    stride: int,
    enabled_features: tuple[str, ...],
    ar_order: int,
    resample_length: int,
    fft_bins: int,
    cv_folds: int,
    n_estimators: int,
    random_state: int,
) -> dict[str, Any] | None:
    if cv_folds <= 1:
        return None

    *_, StratifiedKFold = _require_sklearn()
    label_counts = Counter(labels.tolist())
    max_folds = min(label_counts.values())
    if max_folds < 2:
        return None
    folds = min(cv_folds, max_folds)
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=random_state)

    fold_scores: list[float] = []
    for train_index, test_index in splitter.split(np.arange(len(segments)), labels):
        train_segments = [segments[i] for i in train_index]
        test_segments = [segments[i] for i in test_index]
        train_labels = labels[train_index]
        test_labels = labels[test_index]

        if representation == "window":
            train_x, train_y, _, _ = build_window_feature_dataset(
                train_segments,
                train_labels,
                sample_rate=sample_rate,
                window_size=window_size,
                stride=stride,
                enabled_features=enabled_features,
                ar_order=ar_order,
            )
            test_x, test_y, _, _ = build_window_feature_dataset(
                test_segments,
                test_labels,
                sample_rate=sample_rate,
                window_size=window_size,
                stride=stride,
                enabled_features=enabled_features,
                ar_order=ar_order,
            )
        elif representation == "segment_stats":
            train_x, train_y, _, _ = build_segment_feature_dataset(
                train_segments,
                train_labels,
                sample_rate=sample_rate,
                window_size=window_size,
                stride=stride,
                enabled_features=enabled_features,
                ar_order=ar_order,
            )
            test_x, test_y, _, _ = build_segment_feature_dataset(
                test_segments,
                test_labels,
                sample_rate=sample_rate,
                window_size=window_size,
                stride=stride,
                enabled_features=enabled_features,
                ar_order=ar_order,
            )
        elif representation == "segment_hybrid":
            train_x, train_y, _, _ = build_resampled_segment_feature_dataset(
                train_segments,
                train_labels,
                resample_length=resample_length,
                fft_bins=fft_bins,
            )
            test_x, test_y, _, _ = build_resampled_segment_feature_dataset(
                test_segments,
                test_labels,
                resample_length=resample_length,
                fft_bins=fft_bins,
            )
        else:
            raise ValueError(f"unsupported representation {representation!r}")

        model = train_model(
            train_x,
            train_y,
            model_name=model_name,
            n_estimators=n_estimators,
            random_state=random_state,
        )
        fold_scores.append(evaluate_model(model, test_x, test_y)["accuracy"])

    return {
        "folds": folds,
        "accuracies": fold_scores,
        "mean_accuracy": float(np.mean(fold_scores)),
        "std_accuracy": float(np.std(fold_scores)),
    }


def train_from_dataset(
    dataset_path: str | Path,
    *,
    output_path: str | Path | None = None,
    sample_rate: int | None = None,
    representation: str = "window",
    model_name: str = "rf",
    window_size: int = 200,
    stride: int = 100,
    resample_length: int = 256,
    fft_bins: int = 128,
    enabled_features: tuple[str, ...] = DEFAULT_FEATURES,
    ar_order: int = 7,
    test_size: float = 0.2,
    cv_folds: int = 0,
    n_estimators: int = 200,
    random_state: int = 42,
) -> tuple[Path, dict[str, Any]]:
    segments, labels, metadata = load_segments_labels(dataset_path)
    actual_sample_rate = int(sample_rate or metadata.get("sample_rate", 500))
    train_segments, test_segments, train_labels, test_labels = split_segments(
        segments,
        labels,
        test_size=test_size,
        random_state=random_state,
    )

    if representation == "window":
        train_x, train_y, feature_names, train_window_counts = build_window_feature_dataset(
            train_segments,
            train_labels,
            sample_rate=actual_sample_rate,
            window_size=window_size,
            stride=stride,
            enabled_features=enabled_features,
            ar_order=ar_order,
        )
        test_x, test_y, _, test_window_counts = build_window_feature_dataset(
            test_segments,
            test_labels,
            sample_rate=actual_sample_rate,
            window_size=window_size,
            stride=stride,
            enabled_features=enabled_features,
            ar_order=ar_order,
        )
    elif representation == "segment_stats":
        train_x, train_y, feature_names, train_window_counts = build_segment_feature_dataset(
            train_segments,
            train_labels,
            sample_rate=actual_sample_rate,
            window_size=window_size,
            stride=stride,
            enabled_features=enabled_features,
            ar_order=ar_order,
        )
        test_x, test_y, _, test_window_counts = build_segment_feature_dataset(
            test_segments,
            test_labels,
            sample_rate=actual_sample_rate,
            window_size=window_size,
            stride=stride,
            enabled_features=enabled_features,
            ar_order=ar_order,
        )
    elif representation == "segment_hybrid":
        train_x, train_y, feature_names, train_window_counts = build_resampled_segment_feature_dataset(
            train_segments,
            train_labels,
            resample_length=resample_length,
            fft_bins=fft_bins,
        )
        test_x, test_y, _, test_window_counts = build_resampled_segment_feature_dataset(
            test_segments,
            test_labels,
            resample_length=resample_length,
            fft_bins=fft_bins,
        )
    else:
        raise ValueError(f"unsupported representation {representation!r}")

    model = train_model(
        train_x,
        train_y,
        model_name=model_name,
        n_estimators=n_estimators,
        random_state=random_state,
    )
    train_metrics = evaluate_model(model, train_x, train_y)
    test_metrics = evaluate_model(model, test_x, test_y)
    cv_metrics = cross_validate_training(
        segments,
        labels,
        sample_rate=actual_sample_rate,
        representation=representation,
        model_name=model_name,
        window_size=window_size,
        stride=stride,
        enabled_features=enabled_features,
        ar_order=ar_order,
        resample_length=resample_length,
        fft_bins=fft_bins,
        cv_folds=cv_folds,
        n_estimators=n_estimators,
        random_state=random_state,
    )

    if output_path is None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = Path("models") / f"emg_rf_{stamp}.pkl"

    bundle = {
        "model": model,
        "labels": list(model.classes_),
        "dataset_path": str(Path(dataset_path)),
        "sample_rate": actual_sample_rate,
        "representation": representation,
        "model_name": model_name,
        "window_size": int(window_size),
        "stride": int(stride),
        "resample_length": int(resample_length),
        "fft_bins": int(fft_bins),
        "channel_count": int(metadata.get("channel_count", 2)),
        "use_filtered": bool(metadata.get("use_filtered", True)),
        "gesture_names": list(metadata.get("gesture_names", [])),
        "feature_names": feature_names,
        "enabled_features": list(enabled_features),
        "ar_order": int(ar_order),
        "train_accuracy": train_metrics["accuracy"],
        "test_accuracy": test_metrics["accuracy"],
        "train_report": train_metrics["classification_report"],
        "test_report": test_metrics["classification_report"],
        "cross_validation": cv_metrics,
        "train_segment_count": len(train_segments),
        "test_segment_count": len(test_segments),
        "train_sample_count": int(train_x.shape[0]),
        "test_sample_count": int(test_x.shape[0]),
        "train_window_counts_per_segment": train_window_counts,
        "test_window_counts_per_segment": test_window_counts,
        "feature_dim": int(train_x.shape[1]),
        "dataset_metadata": metadata,
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }
    saved_path = save_model_bundle(bundle, output_path)
    return saved_path, bundle


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a gesture classifier from EMG dataset segments.")
    parser.add_argument("--dataset", required=True, help="Input dataset .npz path")
    parser.add_argument("--output", default=None, help="Output model path, default: models/emg_rf_*.pkl")
    parser.add_argument("--sample-rate", type=int, default=None, help="Override dataset sample rate")
    parser.add_argument(
        "--representation",
        choices=["window", "segment_stats", "segment_hybrid"],
        default="window",
        help="Use window-level samples, aggregated window stats, or hybrid segment waveform+FFT features",
    )
    parser.add_argument(
        "--model",
        choices=["rf", "lda", "svm", "knn", "svm_linear"],
        default="rf",
        help="Classifier to train",
    )
    parser.add_argument("--window-size", type=int, default=200, help="Sliding window length in samples")
    parser.add_argument("--stride", type=int, default=100, help="Sliding window step in samples")
    parser.add_argument("--resample-length", type=int, default=256, help="Segment_hybrid waveform resample length")
    parser.add_argument("--fft-bins", type=int, default=128, help="Segment_hybrid FFT bins per channel")
    parser.add_argument("--test-size", type=float, default=0.2, help="Segment-level test split ratio")
    parser.add_argument("--cv-folds", type=int, default=0, help="Optional stratified segment-level cross validation")
    parser.add_argument("--n-estimators", type=int, default=200, help="Random forest tree count")
    parser.add_argument("--random-state", type=int, default=42, help="Random seed for splitting and training")
    parser.add_argument(
        "--features",
        nargs="+",
        default=list(DEFAULT_FEATURES),
        help="Enabled features, choose from: rms mav wl zc ssc var ar mpf",
    )
    parser.add_argument("--ar-order", type=int, default=7, help="Autoregressive coefficient order")
    return parser.parse_args()


def main():
    args = _parse_args()
    saved_path, bundle = train_from_dataset(
        args.dataset,
        output_path=args.output,
        sample_rate=args.sample_rate,
        representation=args.representation,
        model_name=args.model,
        window_size=args.window_size,
        stride=args.stride,
        resample_length=args.resample_length,
        fft_bins=args.fft_bins,
        enabled_features=tuple(args.features),
        ar_order=args.ar_order,
        test_size=args.test_size,
        cv_folds=args.cv_folds,
        n_estimators=args.n_estimators,
        random_state=args.random_state,
    )

    print(f"Model saved: {saved_path}")
    print(f"Train accuracy: {bundle['train_accuracy']:.4f}")
    print(f"Test accuracy:  {bundle['test_accuracy']:.4f}")
    if bundle["cross_validation"]:
        cv = bundle["cross_validation"]
        print(f"CV accuracy:   {cv['mean_accuracy']:.4f} +- {cv['std_accuracy']:.4f} ({cv['folds']} folds)")
    print(f"Model:         {bundle['model_name']}")
    print(f"Representation:{bundle['representation']}")
    print(f"Feature dim:    {bundle['feature_dim']}")
    if bundle["representation"] == "window":
        print(f"Train windows:  {bundle['train_sample_count']}")
        print(f"Test windows:   {bundle['test_sample_count']}")
    else:
        print(f"Train samples:  {bundle['train_sample_count']}")
        print(f"Test samples:   {bundle['test_sample_count']}")
    print(f"Features:       {', '.join(bundle['enabled_features'])}")


if __name__ == "__main__":
    main()
