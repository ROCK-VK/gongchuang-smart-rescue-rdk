#!/usr/bin/env python3
"""Convert RealSense IR mono8 or RGB images to NV12 for X5 hardware codecs."""
from __future__ import annotations

import argparse
import signal
import time
from array import array

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image


class RgbToNv12Bridge(Node):
    def __init__(self, input_topic: str, output_topic: str):
        node_name = "rdk_vision_" + output_topic.strip("/").replace("/", "_") + "_bridge"
        super().__init__(node_name)
        cv2.setNumThreads(2)
        qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.BEST_EFFORT,
        )
        encoder_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
        )
        self.publisher = self.create_publisher(Image, output_topic, encoder_qos)
        self.subscription = self.create_subscription(Image, input_topic, self.on_image, qos)
        self.output_topic = output_topic
        self.frames = 0
        self.window_start = time.monotonic()
        self.get_logger().info(f"Image→NV12 normalization: {input_topic} -> {output_topic}")

    def on_image(self, source: Image) -> None:
        width, height = int(source.width), int(source.height)
        if width <= 0 or height <= 0 or width % 2 or height % 2:
            self.get_logger().error(f"NV12 requires positive even dimensions, got {width}x{height}")
            return
        if source.encoding == "mono8":
            step = int(source.step)
            if step < width:
                self.get_logger().error(f"Invalid mono8 step={step}, expected at least {width}")
                return
            raw = np.frombuffer(source.data, dtype=np.uint8)
            if raw.size < step * height:
                self.get_logger().error(f"Short mono8 frame: {raw.size} bytes, expected {step * height}")
                return
            y_plane = raw[: step * height].reshape(height, step)[:, :width]
            nv12 = np.full((height * 3 // 2, width), 128, dtype=np.uint8)
            nv12[:height, :] = y_plane
        elif source.encoding in ("rgb8", "bgr8"):
            row_bytes = width * 3
            step = int(source.step)
            if step < row_bytes:
                self.get_logger().error(f"Invalid RGB step={step}, expected at least {row_bytes}")
                return
            raw = np.frombuffer(source.data, dtype=np.uint8)
            if raw.size < step * height:
                self.get_logger().error(f"Short RGB frame: {raw.size} bytes, expected {step * height}")
                return
            rgb = raw[: step * height].reshape(height, step)[:, :row_bytes].reshape(height, width, 3)
            code = cv2.COLOR_RGB2YUV_I420 if source.encoding == "rgb8" else cv2.COLOR_BGR2YUV_I420
            planar = cv2.cvtColor(rgb, code)

            # OpenCV emits I420 (Y, U, V planes); pack U and V into the NV12 UV plane.
            nv12 = np.empty((height * 3 // 2, width), dtype=np.uint8)
            nv12[:height, :] = planar[:height, :]
            u = planar[height : height + height // 4, :].reshape(height // 2, width // 2)
            v = planar[height + height // 4 :, :].reshape(height // 2, width // 2)
            uv = nv12[height:, :].reshape(height // 2, width)
            uv[:, 0::2] = u
            uv[:, 1::2] = v
        else:
            self.get_logger().error(f"Expected mono8/rgb8/bgr8, received {source.encoding}")
            return

        converted = Image()
        converted.header = source.header
        converted.height = height
        converted.width = width
        converted.encoding = "nv12"
        converted.is_bigendian = 0
        converted.step = width
        converted.data = array("B", nv12.tobytes())
        self.publisher.publish(converted)

        self.frames += 1
        now = time.monotonic()
        if now - self.window_start >= 5.0:
            self.get_logger().info(f"Image→NV12 published {self.frames / (now - self.window_start):.1f} FPS")
            self.frames = 0
            self.window_start = now


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-topic", required=True)
    parser.add_argument("--output-topic", required=True)
    args = parser.parse_args()
    rclpy.init()
    node = RgbToNv12Bridge(args.input_topic, args.output_topic)
    stopped = False

    def request_stop(_signum, _frame):
        nonlocal stopped
        stopped = True

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    try:
        while rclpy.ok() and not stopped:
            rclpy.spin_once(node, timeout_sec=0.1)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
