#!/usr/bin/env python3
"""Feed one ROS NV12 topic into an X5 hardware H.264 encoder."""
from __future__ import annotations

import argparse
import signal
import time

import rclpy
from img_msgs.msg import H26XFrame
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from sensor_msgs.msg import Image
from hobot_vio import libsrcampy


class EncoderBridge(Node):
    def __init__(self, args):
        super().__init__(f"rdk_vision_{args.purpose}_{args.source}")
        self.args = args
        self.encoder = libsrcampy.Encoder()
        result = self.encoder.encode(args.channel, 1, args.width, args.height, args.bitrate_kbps)
        if result != 0:
            raise RuntimeError(f"X5 H.264 encoder initialization failed: {result}")
        self.publisher = self.create_publisher(H26XFrame, args.output_topic, QoSProfile(
            history=HistoryPolicy.KEEP_LAST, depth=1, reliability=ReliabilityPolicy.BEST_EFFORT
        ))
        self.last_sent = 0.0
        self.frame_index = 0
        self.rate_window_start = time.monotonic()
        self.rate_window_frames = 0
        self.subscription = self.create_subscription(
            Image, args.input_topic, self.on_image, QoSProfile(
                history=HistoryPolicy.KEEP_LAST, depth=1, reliability=ReliabilityPolicy.BEST_EFFORT
            )
        )
        self.get_logger().info(
            f"X5 H.264 encoder ready: source={args.source} input={args.input_topic} "
            f"output={args.output_topic} {args.width}x{args.height}@{args.fps} "
            f"bitrate={args.bitrate_kbps}kbps"
        )

    def on_image(self, image: Image) -> None:
        now = time.monotonic()
        if now - self.last_sent < 1.0 / self.args.fps:
            return
        if image.encoding.lower() not in ("nv12", "yuv420", "yuv420sp"):
            self.get_logger().error(f"expected NV12, received encoding={image.encoding}")
            return
        if image.width != self.args.width or image.height != self.args.height:
            self.get_logger().error(
                f"expected {self.args.width}x{self.args.height}, received {image.width}x{image.height}"
            )
            return
        expected = image.step * image.height * 3 // 2
        payload = bytes(image.data)
        if len(payload) < expected:
            self.get_logger().error(f"short NV12 frame: {len(payload)} bytes, expected at least {expected}")
            return
        try:
            # This is a live frame buffer rather than a file; the vendor API
            # exposes send_frame for this path and encode_file for file input.
            result = self.encoder.send_frame(payload[:expected])
            if result != 0:
                self.get_logger().error(f"hardware encoder rejected frame: {result}")
                return
            encoded = self.encoder.get_img()
            if encoded is None:
                return
            msg = H26XFrame()
            msg.index = self.frame_index
            msg.width = image.width
            msg.height = image.height
            msg.encoding = list(b"h264") + [0] * 8
            msg.dts = image.header.stamp
            msg.pts = image.header.stamp
            # ROS uint8[] accepts bytes directly. Converting to a Python list
            # creates one Python integer per encoded byte and caps throughput.
            msg.data = bytes(encoded)
            self.publisher.publish(msg)
            self.frame_index += 1
            self.rate_window_frames += 1
            self.last_sent = now
            elapsed = now - self.rate_window_start
            if elapsed >= 5.0:
                self.get_logger().info(
                    f"H.264 {self.args.purpose} output {self.rate_window_frames / elapsed:.1f} FPS"
                )
                self.rate_window_frames = 0
                self.rate_window_start = now
        except Exception as exc:
            self.get_logger().error(f"H.264 encode failed: {exc}")

    def close(self) -> None:
        try:
            self.encoder.close()
        except Exception:
            pass


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True)
    parser.add_argument("--purpose", choices=("preview", "record"), required=True)
    parser.add_argument("--input-topic", required=True)
    parser.add_argument("--output-topic", required=True)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--bitrate-kbps", type=int, required=True)
    parser.add_argument("--channel", type=int, required=True)
    return parser.parse_args()


def main():
    args = parse_args()
    rclpy.init()
    node = EncoderBridge(args)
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
        node.close()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
