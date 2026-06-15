from __future__ import annotations

import argparse
import time

import serial


def parse_args():
    parser = argparse.ArgumentParser(description="Probe raw bytes/text from a serial port.")
    parser.add_argument("--port", default="COM3", help="Serial port, for example: COM3")
    parser.add_argument("--baud", type=int, default=256000, help="Baud rate to test")
    parser.add_argument("--seconds", type=float, default=3.0, help="Probe duration")
    parser.add_argument("--send-start", action="store_true", help="Send ADS1292 start/config commands before probing")
    return parser.parse_args()


def main():
    args = parse_args()
    with serial.Serial(args.port, args.baud, timeout=0.1) as uart:
        uart.dtr = False
        uart.rts = False
        uart.reset_input_buffer()
        uart.reset_output_buffer()

        if args.send_start:
            from ads_cmd import AdsCmd

            cmd = AdsCmd()
            uart.write(cmd.conn_status_update(1))
            time.sleep(0.05)
            uart.write(cmd.stop_collect_cmd())
            time.sleep(0.1)
            uart.write(cmd.set_sample_par_cmd("500sps", "卤200mV"))
            time.sleep(0.05)
            uart.write(cmd.start_collect_cmd())

        deadline = time.monotonic() + args.seconds
        chunks = []
        while time.monotonic() < deadline:
            waiting = uart.in_waiting
            if waiting:
                chunks.append(uart.read(waiting))
            else:
                time.sleep(0.02)

    data = b"".join(chunks)
    print(f"port={args.port} baud={args.baud} seconds={args.seconds}")
    print(f"bytes_received={len(data)}")
    if not data:
        print("No bytes received.")
        return

    preview = data[:200]
    print("hex_preview:")
    print(preview.hex(" "))
    print("text_preview:")
    print(preview.decode("ascii", errors="replace"))
    print(f"count_0xA5={data.count(bytes([0xA5]))}")
    print(f"count_newline={data.count(bytes([10]))}")


if __name__ == "__main__":
    main()
