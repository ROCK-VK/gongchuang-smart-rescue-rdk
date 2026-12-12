#!/usr/bin/env python3
"""Sample a live ROS Image topic to a requested working FPS, keeping only fresh frames."""
from __future__ import annotations

import argparse
import signal
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CompressedImage, Image


class FrameRateGate(Node):
    def __init__(self, args: argparse.Namespace):
        super().__init__(f"rdk_vision_{args.camera}_frame_rate_gate")
        self.args = args
        self.period = 1.0 / args.fps
        self.message_type = CompressedImage if args.message_type == "compressed" else Image
        self.latest_image: Image | CompressedImage | None = None
        self.latest_sequence = 0
        self.published_sequence = 0
        self.frames = 0
        self.window_started = time.monotonic()

        input_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.BEST_EFFORT,
        )
        output_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
        )
        self.publisher = self.create_publisher(self.message_type, args.output_topic, output_qos)
        self.subscription = self.create_subscription(
            self.message_type, args.input_topic, self.on_image, input_qos
        )
        self.timer = self.create_timer(self.period, self.on_timer)
        self.get_logger().info(
            f"Frame-rate gate ready: {args.input_topic} -> {args.output_topic}, "
            f"target={args.fps} FPS; type={args.message_type}; source is sampled without image conversion"
        )

    def on_image(self, image: Image) -> None:
        # Overwrite the one-frame slot on every camera callback. A timer below
        # samples this slot at a stable cadence; intermediate camera frames are
        # discarded immediately instead of queued.
        self.latest_image = image
        self.latest_sequence += 1

    def on_timer(self) -> None:
        image = self.latest_image
        sequence = self.latest_sequence
        if image is None or sequence == self.published_sequence:
            return

        self.publisher.publish(image)
        self.published_sequence = sequence
        self.frames += 1

        now = time.monotonic()
        elapsed = now - self.window_started
        if elapsed >= 5.0:
            self.get_logger().info(
                f"working output {self.frames / elapsed:.2f} FPS "
                f"(target {self.args.fps} FPS)"
            )
            self.frames = 0
            self.window_started = now


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera", required=True)
    parser.add_argument("--input-topic", required=True)
    parser.add_argument("--output-topic", required=True)
    parser.add_argument("--fps", type=int, choices=(5, 15, 20, 30), required=True)
    parser.add_argument("--message-type", choices=("image", "compressed"), default="image")
    args = parser.parse_args()

    rclpy.init()
    node = FrameRateGate(args)
    stopped = False

    def request_stop(_signum, _frame):
        nonlocal stopped
        stopped = True

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    try:
        while rclpy.ok() and not stopped:
            rclpy.spin_once(node, timeout_sec=0.2)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
