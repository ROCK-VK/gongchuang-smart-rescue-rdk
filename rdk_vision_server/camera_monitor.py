#!/usr/bin/env python3
from __future__ import annotations

import json
import os
import signal
import time
from pathlib import Path

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CompressedImage, Image


CONFIG_PATH = Path(__file__).with_name("config.json")
STATUS_PATH = Path(os.environ.get("RDKVISION_STATUS", "/userdata/rdk_vision_console/camera_status.json"))


def jpeg_dimensions(data: bytes) -> tuple[int, int]:
    """Read JPEG width/height from its header without decoding the image."""
    if len(data) < 4 or data[:2] != b"\xff\xd8":
        return 0, 0
    offset = 2
    sof_markers = {0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF}
    while offset + 4 <= len(data):
        if data[offset] != 0xFF:
            offset += 1
            continue
        while offset < len(data) and data[offset] == 0xFF:
            offset += 1
        if offset >= len(data):
            break
        marker = data[offset]
        offset += 1
        if marker in (0xD8, 0xD9) or 0xD0 <= marker <= 0xD7 or marker == 0x01:
            continue
        if offset + 2 > len(data):
            break
        segment_length = int.from_bytes(data[offset:offset + 2], "big")
        if segment_length < 2 or offset + segment_length > len(data):
            break
        if marker in sof_markers and segment_length >= 7:
            height = int.from_bytes(data[offset + 3:offset + 5], "big")
            width = int.from_bytes(data[offset + 5:offset + 7], "big")
            return width, height
        offset += segment_length
    return 0, 0


def enabled_camera_topics() -> dict[str, str]:
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    return {
        camera: options["topic"]
        for camera, options in config["cameras"].items()
        if options.get("enabled", True)
    }


class CameraMonitor(Node):
    def __init__(self):
        super().__init__("rdk_vision_camera_monitor")
        config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        self.camera_topics = enabled_camera_topics()
        self._samples = {
            camera: {
                "topic": topic,
                "working_topic": config["cameras"][camera].get("working_topic", ""),
                "last": 0.0,
                "working_last": 0.0,
                "count": 0,
                "working_count": 0,
                "encoding": "",
                "width": 0,
                "height": 0,
                "working_encoding": "",
                "working_width": 0,
                "working_height": 0,
            }
            for camera, topic in self.camera_topics.items()
        }
        self._window_start = time.monotonic()
        self._subscriptions = []
        for camera, value in self._samples.items():
            message_type = (
                CompressedImage
                if config["cameras"][camera].get("message_type") == "compressed"
                else Image
            )
            self._subscriptions.append(
                self.create_subscription(
                    message_type,
                    value["topic"],
                    lambda msg, c=camera: self._on_frame(c, msg, working=False),
                    qos_profile_sensor_data,
                )
            )
            if value["working_topic"]:
                self._subscriptions.append(
                    self.create_subscription(
                        message_type,
                        value["working_topic"],
                        lambda msg, c=camera: self._on_frame(c, msg, working=True),
                        qos_profile_sensor_data,
                    )
                )
        self.create_timer(1.0, self._write_status)

    def _on_frame(self, camera: str, msg: Image, *, working: bool) -> None:
        value = self._samples[camera]
        if isinstance(msg, CompressedImage):
            width, height = jpeg_dimensions(bytes(msg.data))
            encoding = msg.format or "jpeg"
            step = 0
        else:
            width, height = msg.width, msg.height
            encoding = msg.encoding
            step = msg.step
        if working:
            value.update(
                working_last=time.time(),
                working_count=value["working_count"] + 1,
                working_encoding=encoding,
                working_width=width,
                working_height=height,
            )
        else:
            value.update(
                last=time.time(),
                count=value["count"] + 1,
                encoding=encoding,
                width=width,
                height=height,
                step=step,
            )

    def _write_status(self) -> None:
        elapsed = max(0.001, time.monotonic() - self._window_start)
        snapshot = {}
        for camera, value in self._samples.items():
            snapshot[camera] = {
                "topic": value["topic"],
                "last": value["last"],
                "encoding": value["encoding"],
                "width": value["width"],
                "height": value["height"],
                "step": value.get("step", 0),
                "working_topic": value["working_topic"],
                "working_last": value["working_last"],
                "working_encoding": value["working_encoding"],
                "working_width": value["working_width"],
                "working_height": value["working_height"],
            }
            snapshot[camera]["fps"] = round(value["count"] / elapsed, 2)
            snapshot[camera]["working_fps"] = round(value["working_count"] / elapsed, 2)
            value["count"] = 0
            value["working_count"] = 0
        self._window_start = time.monotonic()
        STATUS_PATH.parent.mkdir(parents=True, exist_ok=True)
        temp = STATUS_PATH.with_suffix(".tmp")
        temp.write_text(json.dumps(snapshot), encoding="utf-8")
        temp.replace(STATUS_PATH)


def main() -> None:
    rclpy.init()
    node = CameraMonitor()
    stop = False

    def request_stop(_signum, _frame):
        nonlocal stop
        stop = True

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    try:
        while rclpy.ok() and not stop:
            rclpy.spin_once(node, timeout_sec=0.2)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
