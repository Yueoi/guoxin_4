from __future__ import annotations

import platform
import time
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
import numpy as np

from ads_cmd import AdsCmd
from ads_data import SAMPLE_RATES
from ads_multi_uart import (
    DEFAULT_RATE,
    DEFAULT_RANGE,
    close_uarts,
    init_devices,
    start_acquisition,
    stop_acquisition,
    uarts_read_parse,
)
from emg_envelope import EmgLevelAnalyzer
from emg_lpf import lowpass_curve
from emg_predict import EmgOnlinePredictor

PORTS = ["COM5"]
SAMPLE_RATE = DEFAULT_RATE
SAMPLE_RANGE = DEFAULT_RANGE
DEBUG = True
PLOT_MODE = "filtered"
WIN_LEN = 2500
LPF_CUTOFF_HZ = 3.0
LPF_ORDER = 4
LPF_YMAX = 80.0
LEVEL_SLOW_SEC = 0.4
LEVEL_CALIB_SEC = 10.0
MODEL_PATH = Path("models/emg_gesture_rf.joblib")


def setup_matplotlib_font():
    if platform.system() == "Windows":
        plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "sans-serif"]
    else:
        plt.rcParams["font.sans-serif"] = ["Arial Unicode MS", "PingFang SC", "sans-serif"]
    plt.rcParams["axes.unicode_minus"] = False
    warnings.filterwarnings("ignore", message="Glyph .* missing from font")


class EmgPlotter:
    def __init__(self, device_num: int, level_analyzers: list[EmgLevelAnalyzer]):
        self.is_exit_collect = False
        self.device_num = device_num
        self.level_analyzers = level_analyzers
        self._processed_len = [0] * device_num

        self.fig, self.axes = plt.subplots(device_num * 2, 1, figsize=(12, 3 * device_num * 2), sharex=True)
        if device_num * 2 == 1:
            self.axes = [self.axes]

        self.fig.canvas.manager.set_window_title("EMG Data")
        self.fig.subplots_adjust(hspace=0.35)
        self.lines = []
        channel_names = ["CH1", f"|CH1| LPF {LPF_CUTOFF_HZ:g}Hz"]

        for idx, ax in enumerate(self.axes):
            dev = idx // 2 + 1
            label = channel_names[idx % 2]
            (line,) = ax.plot([], [], lw=1.2, color="#1f77b4" if idx % 2 == 0 else "#ff7f0e")
            self.lines.append(line)
            ax.set_ylabel(f"Dev{dev} {label}")
            ax.grid(True, alpha=0.3)
            if idx % 2 == 1:
                ax.set_ylim(0.0, LPF_YMAX)

        self.axes[-1].set_xlabel("Sample")
        self.fig.canvas.mpl_connect("close_event", self._on_close)

    def _on_close(self, _event):
        self.is_exit_collect = True

    def update_device(self, device_idx: int, chx_data: np.ndarray, chx_raw: np.ndarray, rate: int):
        if self.is_exit_collect or chx_data.size == 0:
            return 0, 0.0, False

        analyzer = self.level_analyzers[device_idx]
        if analyzer.rate != rate:
            analyzer.reset(rate=rate)
            self._processed_len[device_idx] = 0

        source = chx_raw if PLOT_MODE == "raw" else chx_data
        prev = self._processed_len[device_idx]
        if source.shape[0] > prev:
            analyzer.feed_block(source[prev:, 0])
            self._processed_len[device_idx] = source.shape[0]

        n = len(source)
        if n <= WIN_LEN:
            x = np.arange(n)
            start = 0
        else:
            start = n - WIN_LEN
            x = np.arange(start, n)

        ch1 = source[start:, 0]

        line_idx = device_idx * 2
        y1 = ch1 - np.mean(ch1)
        self.lines[line_idx].set_data(x, y1)
        ax1 = self.axes[line_idx]
        if len(y1) > 0:
            margin1 = max(float(np.std(y1)) * 4, 1.0)
            ax1.set_xlim(x[0], x[-1] if len(x) > 1 else x[0] + 1)
            ax1.set_ylim(float(np.min(y1)) - margin1, float(np.max(y1)) + margin1)

        line_idx = device_idx * 2 + 1
        y2 = lowpass_curve(np.abs(ch1), rate, LPF_CUTOFF_HZ, LPF_ORDER)
        y2 = np.clip(y2, 0.0, LPF_YMAX)
        self.lines[line_idx].set_data(x, y2)
        ax2 = self.axes[line_idx]
        if len(y2) > 0:
            ax2.set_xlim(x[0], x[-1] if len(x) > 1 else x[0] + 1)
            ax2.set_ylim(0.0, LPF_YMAX)

        return analyzer.level, analyzer.activity_slow, analyzer.calib_done

    def set_title(self, title: str):
        self.fig.suptitle(title, fontsize=11)

    def refresh(self):
        if self.is_exit_collect:
            return
        self.fig.canvas.draw()
        self.fig.canvas.flush_events()


def run():
    setup_matplotlib_font()
    device_num = len(PORTS)
    uarts, ads_data_list, ads_cmd = init_devices(PORTS, debug=DEBUG)

    rate_idx = AdsCmd.RATES.index(SAMPLE_RATE) if SAMPLE_RATE in AdsCmd.RATES else 2
    init_rate = SAMPLE_RATES[rate_idx]

    plotter = EmgPlotter(
        device_num,
        [
            EmgLevelAnalyzer(
                rate=init_rate,
                lpf_cutoff_hz=LPF_CUTOFF_HZ,
                slow_sec=LEVEL_SLOW_SEC,
                calib_sec=LEVEL_CALIB_SEC,
            )
            for _ in range(device_num)
        ],
    )
    predictors: list[EmgOnlinePredictor | None] = []
    for _ in range(device_num):
        predictors.append(
            EmgOnlinePredictor.from_path(MODEL_PATH, sample_rate=init_rate, channel_count=2)
            if MODEL_PATH.exists()
            else None
        )

    plt.ion()
    plt.show(block=False)

    try:
        start_acquisition(uarts, ads_cmd, ads_data_list, SAMPLE_RATE, SAMPLE_RANGE)
        for analyzer in plotter.level_analyzers:
            analyzer.reset(rate=init_rate, lpf_cutoff_hz=LPF_CUTOFF_HZ)
        plotter._processed_len = [0] * device_num
        for predictor in predictors:
            if predictor is not None:
                predictor.reset()

        while not plotter.is_exit_collect:
            time.sleep(0.2)
            uarts_read_parse(uarts, ads_data_list)

            has_data = False
            for i in range(device_num):
                chx_data = ads_data_list[i].chx_val
                chx_raw = ads_data_list[i].chx_raw
                if chx_data.size == 0:
                    continue

                has_data = True
                predictor = predictors[i]
                prev_len = plotter._processed_len[i]
                source = chx_raw if PLOT_MODE == "raw" else chx_data
                level, act_slow, calib_done = plotter.update_device(i, chx_data, chx_raw, ads_data_list[i].rate)

                gesture_text = "Gesture=model-missing"
                if predictor is not None and source.shape[0] > prev_len:
                    predictor.push_samples(source[prev_len:, :2])
                    prediction = predictor.predict_latest()
                    if prediction is None:
                        gesture_text = "Gesture=warming-up"
                    else:
                        confidence = prediction["confidence"]
                        gesture_text = (
                            f"Gesture={prediction['label']}"
                            if confidence is None
                            else f"Gesture={prediction['label']} | Conf={confidence:.2f}"
                        )

                raw_std = float(np.std(chx_raw))
                calib_txt = "Calibrating" if not calib_done else "Ready"
                plotter.set_title(
                    f"EMG Dev{i + 1} | {ads_data_list[i].rate}Hz | "
                    f"Level {level}/5 | LPF={act_slow:.0f} | {gesture_text} | {calib_txt} | raw std={raw_std:.1f}"
                )

            if has_data:
                plotter.refresh()

            plt.pause(0.05)

    finally:
        stop_acquisition(uarts, ads_cmd)
        close_uarts(uarts, ads_cmd)

    fig2, axes2 = plt.subplots(device_num * 2, 1, figsize=(12, 3 * device_num * 2), sharex=True)
    if device_num * 2 == 1:
        axes2 = [axes2]

    for i in range(device_num):
        chx_val = ads_data_list[i].chx_val
        chx_raw = ads_data_list[i].chx_raw
        if chx_val.size == 0:
            continue
        source = chx_raw if PLOT_MODE == "raw" else chx_val
        ch1 = source[:, 0]

        ax = axes2[i * 2]
        y1 = ch1 - np.mean(ch1)
        ax.plot(y1, lw=0.8, label=f"Dev{i + 1} CH1")
        ax.set_ylabel(f"Dev{i + 1} CH1")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right")

        ax = axes2[i * 2 + 1]
        y2 = lowpass_curve(np.abs(ch1), ads_data_list[i].rate, LPF_CUTOFF_HZ, LPF_ORDER)
        y2 = np.clip(y2, 0.0, LPF_YMAX)
        ax.plot(y2, lw=0.8, color="#ff7f0e", label=f"Dev{i + 1} LPF {LPF_CUTOFF_HZ:g}Hz")
        ax.set_ylabel(f"Dev{i + 1} LPF")
        ax.set_ylim(0.0, LPF_YMAX)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right")

    axes2[-1].set_xlabel("Sample")
    fig2.suptitle("EMG Recorded Data (demeaned)")
    plt.tight_layout()
    plt.ioff()
    plt.show()


if __name__ == "__main__":
    run()
