from __future__ import annotations

from pathlib import Path

import numpy as np

from emg_dataset import DEFAULT_GESTURES, add_segment, create_empty_dataset, dataset_summary, save_dataset


def _synthetic_segment(gesture_index: int, round_index: int, sample_rate: int, duration_sec: float) -> np.ndarray:
    n = int(round(sample_rate * duration_sec))
    t = np.arange(n, dtype=np.float64) / sample_rate
    rng = np.random.default_rng(seed=20260615 + gesture_index * 100 + round_index)

    base_freq = 18.0 + gesture_index * 7.0
    ch1 = (gesture_index + 1) * 35.0 * np.sin(2.0 * np.pi * base_freq * t)
    ch2 = (gesture_index + 1) * 28.0 * np.cos(2.0 * np.pi * (base_freq + 4.0) * t)
    envelope = 0.6 + 0.4 * np.sin(np.pi * t / duration_sec) ** 2
    noise = rng.normal(0.0, 4.0 + gesture_index, size=(n, 2))

    return np.column_stack([ch1 * envelope, ch2 * envelope]) + noise


def main():
    sample_rate = 500
    duration_sec = 2.0
    rounds = 3
    dataset = create_empty_dataset(DEFAULT_GESTURES)

    for gesture_index, gesture_name in enumerate(DEFAULT_GESTURES):
        for round_index in range(rounds):
            segment = _synthetic_segment(gesture_index, round_index, sample_rate, duration_sec)
            add_segment(dataset, gesture_name, segment)

    output = save_dataset(
        dataset,
        Path("datasets") / "gesture_dataset_demo.npz",
        sample_rate=sample_rate,
        use_filtered=True,
        metadata={
            "source": "synthetic_demo",
            "note": "Demo data for format and training-pipeline verification; replace with real hardware collection.",
            "duration_sec": duration_sec,
            "rounds": rounds,
        },
    )
    print(output)
    print(dataset_summary(dataset))


if __name__ == "__main__":
    main()
