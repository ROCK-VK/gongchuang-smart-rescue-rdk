#!/usr/bin/env python3
from __future__ import annotations

import argparse
import signal
import subprocess
import sys
import time
from pathlib import Path

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CompressedImage, Image


class Snapshot(Node):
    def __init__(self, args):
        super().__init__("rdk_vision_snapshot")
        self.args = args
        self.result = None
        self.subscription = self.create_subscription(CompressedImage if args.compressed else Image, args.topic, self.on_image, qos_profile_sensor_data)

    def on_image(self, msg: Image) -> None:
        if self.result is not None:
            return
        if self.args.compressed:
            data = bytes(msg.data)
            if not data.startswith(b"\xff\xd8"):
                self.result = "camera frame is not JPEG"
                return
            Path(self.args.output).write_bytes(data)
            self.result = str(Path(self.args.output))
            return
        width, height, step = msg.width, msg.height, msg.step
        encoding = msg.encoding.lower()
        if encoding in ("rgb8", "bgr8"):
            channels, pixel_format = 3, "rgb24" if encoding == "rgb8" else "bgr24"
        elif encoding in ("nv12", "yuv420", "yuv420sp"):
            channels, pixel_format = 1, "nv12"
        else:
            self.result = f"unsupported image encoding: {msg.encoding}"
            return
        row_bytes = width * channels
        plane_rows = height if channels == 3 else height * 3 // 2
        if step < row_bytes:
            self.result = f"invalid image step: {step} < {row_bytes}"
            return
        source = bytes(msg.data)
        raw = bytearray()
        for row in range(plane_rows):
            start = row * step
            raw.extend(source[start : start + row_bytes])
        path = Path(self.args.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        raw_path = path.with_suffix(".raw.tmp")
        raw_path.write_bytes(raw)
        command = [
            "/usr/bin/ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo",
            "-pixel_format", pixel_format, "-video_size", f"{width}x{height}", "-i", str(raw_path),
            "-frames:v", "1",
        ]
        if path.suffix.lower() in (".jpg", ".jpeg"):
            command += ["-q:v", "2"]
        command.append(str(path))
        run = subprocess.run(command, capture_output=True, text=True, timeout=8)
        raw_path.unlink(missing_ok=True)
        if run.returncode:
            self.result = run.stderr.strip() or "ffmpeg snapshot conversion failed"
        else:
            self.result = str(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--topic", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--compressed", action="store_true")
    parser.add_argument("--timeout", type=float, default=6.0)
    args = parser.parse_args()
    rclpy.init()
    node = Snapshot(args)
    deadline = time.monotonic() + args.timeout
    try:
        while rclpy.ok() and node.result is None and time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.2)
    finally:
        node.destroy_node()
        rclpy.shutdown()
    if node.result is None:
        raise SystemExit(f"timed out waiting for {args.topic}")
    if node.result != str(Path(args.output)):
        raise SystemExit(node.result)
    print(node.result)


if __name__ == "__main__":
    main()
