from __future__ import annotations

import argparse

from emg_stream_adapter import EMGStream


def parse_args():
    parser = argparse.ArgumentParser(description="Read one EMG block from serial device.")
    parser.add_argument("--ports", nargs="+", default=["COM3"], help="Serial ports, for example: COM3")
    parser.add_argument("--rate", default="500sps", help="ADS1292 sample rate option, for example: 500sps")
    parser.add_argument("--seconds", type=float, default=0.5, help="Read duration in seconds")
    parser.add_argument("--raw", action="store_true", help="Read raw samples instead of filtered samples")
    return parser.parse_args()


def main():
    args = parse_args()

    with EMGStream(ports=args.ports, rate=args.rate, use_filtered=not args.raw) as stream:
        block = stream.read_for_duration(args.seconds, timeout_sec=max(args.seconds * 2.0, 3.0))
        print(f"type={type(block)}")
        print(f"shape={block.shape}")
        print(f"dtype={block.dtype}")
        print("first_5_rows=")
        print(block[:5])


if __name__ == "__main__":
    main()
