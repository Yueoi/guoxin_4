from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
from time import monotonic, sleep

import numpy as np

from emg_dataset import DEFAULT_GESTURES, add_segment, create_empty_dataset, dataset_summary, save_dataset
from emg_stream_adapter import EMGStream, get_new_emg_block


def _read_for_duration_from_ads_data(ads_data, duration_sec: float, use_filtered: bool) -> np.ndarray:
    source = ads_data.chx_val if use_filtered else ads_data.chx_raw
    start_index = int(source.shape[0])
    deadline = monotonic() + duration_sec
    while monotonic() < deadline:
        sleep(min(0.01, max(0.0, deadline - monotonic())))
    block, _ = get_new_emg_block(ads_data, start_index=start_index, use_filtered=use_filtered)
    return block


def collect_gesture_segment(
    ads_data,
    gesture_name: str,
    duration_sec: float,
    use_filtered: bool = True,
) -> np.ndarray:
    """Collect one time-based EMG segment for a gesture."""
    if not gesture_name:
        raise ValueError("gesture_name must not be empty")
    if duration_sec <= 0:
        raise ValueError("duration_sec must be positive")

    if hasattr(ads_data, "read_for_duration"):
        segment = ads_data.read_for_duration(duration_sec)
    else:
        segment = _read_for_duration_from_ads_data(ads_data, duration_sec, use_filtered=use_filtered)

    segment = np.asarray(segment, dtype=np.float64)
    if segment.ndim != 2 or segment.shape[1] != 2:
        raise ValueError(f"collected segment must have shape (N, 2), got {segment.shape}")
    if segment.shape[0] == 0:
        raise RuntimeError(f"no samples collected for gesture {gesture_name!r}")
    return segment


def collect_gesture_dataset(
    stream,
    *,
    gesture_names: tuple[str, ...] | list[str] = DEFAULT_GESTURES,
    rounds: int = 5,
    duration_sec: float = 2.5,
    countdown_sec: float = 1.5,
    rest_sec: float = 0.5,
    use_filtered: bool = True,
) -> dict[str, list[np.ndarray]]:
    """Run an interactive multi-round collection session."""
    if rounds <= 0:
        raise ValueError("rounds must be positive")
    dataset = create_empty_dataset(gesture_names)

    for round_index in range(1, rounds + 1):
        for gesture_name in gesture_names:
            print(f"\nRound {round_index}/{rounds} | Gesture: {gesture_name}")
            if countdown_sec > 0:
                print(f"Prepare for gesture '{gesture_name}'. Recording starts in {countdown_sec:.1f}s...")
                sleep(countdown_sec)
            print(f"Recording {duration_sec:.1f}s. Hold the gesture.")
            segment = collect_gesture_segment(
                stream,
                gesture_name=gesture_name,
                duration_sec=duration_sec,
                use_filtered=use_filtered,
            )
            add_segment(dataset, gesture_name, segment)
            print(f"Saved segment shape={segment.shape}")
            if rest_sec > 0:
                sleep(rest_sec)

    return dataset


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Collect time-based EMG gesture dataset segments.")
    parser.add_argument("--ports", nargs="+", required=True, help="Serial ports, for example: COM5")
    parser.add_argument("--gestures", nargs="+", default=list(DEFAULT_GESTURES), help="Gesture labels to collect")
    parser.add_argument("--rounds", type=int, default=5, help="Collection rounds per gesture")
    parser.add_argument("--duration", type=float, default=2.5, help="Seconds recorded for each segment")
    parser.add_argument("--countdown", type=float, default=1.5, help="Seconds before each recording")
    parser.add_argument("--rest", type=float, default=0.5, help="Seconds between recordings")
    parser.add_argument("--rate", default="500sps", help="ADS1292 sample rate option, for example 500sps")
    parser.add_argument("--raw", action="store_true", help="Save raw samples instead of filtered samples")
    parser.add_argument("--output", default=None, help="Output .npz path")
    parser.add_argument("--debug", action="store_true", help="Print low-level serial parser logs")
    return parser.parse_args()


def main():
    args = _parse_args()
    use_filtered = not args.raw
    output = args.output
    if output is None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output = Path("datasets") / f"gesture_dataset_{stamp}.npz"

    with EMGStream(ports=args.ports, rate=args.rate, use_filtered=use_filtered, debug=args.debug) as stream:
        dataset = collect_gesture_dataset(
            stream,
            gesture_names=args.gestures,
            rounds=args.rounds,
            duration_sec=args.duration,
            countdown_sec=args.countdown,
            rest_sec=args.rest,
            use_filtered=use_filtered,
        )
        saved_path = save_dataset(
            dataset,
            output,
            sample_rate=stream.sample_rate_hz,
            use_filtered=use_filtered,
            metadata={
                "ports": args.ports,
                "rate_option": args.rate,
                "duration_sec": args.duration,
                "rounds": args.rounds,
                "countdown_sec": args.countdown,
            },
        )

    print("\nDataset saved:", saved_path)
    print("Summary:", dataset_summary(dataset))


if __name__ == "__main__":
    main()
