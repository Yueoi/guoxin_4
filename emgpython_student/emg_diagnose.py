from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from emg_dataset import load_dataset
from emg_features import preprocess_segment, select_active_channels


def diagnose_dataset(dataset_path: str | Path, *, preprocessing: str = "none") -> None:
    dataset, metadata = load_dataset(dataset_path)
    sample_rate = int(metadata.get("sample_rate", 500))
    channel_count = int(metadata.get("channel_count", 2))

    print(f"dataset: {dataset_path}")
    print(f"sample_rate: {sample_rate}")
    print(f"channel_count: {channel_count}")
    print(f"labels: {list(dataset.keys())}")
    print(f"preprocessing: {preprocessing}")

    processed_segments = []
    for segments in dataset.values():
        for segment in segments:
            processed_segments.append(preprocess_segment(segment, sample_rate=sample_rate, preprocessing=preprocessing))

    active_channels = select_active_channels(processed_segments)
    print(f"active_channels: {active_channels}")

    for label, segments in dataset.items():
        print(f"\n[{label}]")
        for channel_index in range(channel_count):
            series = np.concatenate([segment[:, channel_index] for segment in segments], axis=0)
            print(
                f"ch{channel_index + 1}: "
                f"mean={np.mean(series):.3f}, std={np.std(series):.3f}, "
                f"min={np.min(series):.3f}, max={np.max(series):.3f}, "
                f"ptp={np.ptp(series):.3f}"
            )

    print("\nPer-segment std summary:")
    for label, segments in dataset.items():
        stds = np.asarray([np.std(segment, axis=0) for segment in segments], dtype=np.float64)
        print(f"{label}: mean_std={np.mean(stds, axis=0)}, min_std={np.min(stds, axis=0)}, max_std={np.max(stds, axis=0)}")

    if len(active_channels) < channel_count:
        inactive = [index for index in range(channel_count) if index not in active_channels]
        print(f"\nwarning: inactive or near-constant channels detected: {inactive}")
        print("suggestion: check electrode contact, wiring order, reference electrode, and firmware channel mapping")


def main() -> None:
    parser = argparse.ArgumentParser(description="Diagnose EMG dataset channel quality")
    parser.add_argument("--data", default="datasets/gesture_dataset_relax_grip_open_raw.npz")
    parser.add_argument("--preprocessing", choices=["none", "center", "project_filter"], default="none")
    args = parser.parse_args()
    diagnose_dataset(args.data, preprocessing=args.preprocessing)


if __name__ == "__main__":
    main()
