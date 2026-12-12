#!/usr/bin/env python3
"""Apply the OpenMV ``lens_corr`` radial mapping to a decoded USB frame.

The input/output is sensor_msgs/Image (bgr8). JPEG decoding and encoding are
kept in the adjacent hobot_codec hardware nodes; this process only performs a
precomputed OpenCV remap and retains at most the newest pending frame.
"""
from __future__ import annotations

import argparse
import math
import threading
import time

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image


def build_openmv_maps(
    width: int,
    height: int,
    strength: float,
    zoom: float = 1.0,
    x_corr: float = 0.0,
    y_corr: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Build inverse maps matching OpenMV imlib_lens_corr().

    OpenMV uses ``atan(strength * radius / image_diagonal) / argument`` as a
    radial scale, a precomputed integer-radius lookup table, nearest-pixel
    sampling, and one temporary image copy.  This vectorized implementation
    reproduces that mapping while letting OpenCV's native remap loop do the
    per-pixel work.  ``zoom`` and center offsets follow OpenMV semantics.
    """
    if width <= 0 or height <= 0:
        raise ValueError("image dimensions must be positive")
    if strength < 0.0:
        raise ValueError("strength must be non-negative")
    if zoom <= 0.0:
        raise ValueError("zoom must be positive")

    half_w = width // 2
    half_h = height // 2
    max_diameter = math.hypot(width, height)
    radial_scale = strength / max_diameter

    # OpenMV computes each symmetric pair from x-halfWidth/y-halfHeight,
    # truncates sqrt(radius^2) to an integer lookup-table index, then rounds
    # the scaled offsets to the nearest source pixel.
    xs = np.arange(width, dtype=np.int32)
    ys = np.arange(height, dtype=np.int32)
    mirror_x = np.minimum(xs, width - 1 - xs)
    mirror_y = np.minimum(ys, height - 1 - ys)
    dx = mirror_x - half_w
    dy = mirror_y - half_h
    radius = np.floor(
        np.sqrt(dy.astype(np.float64)[:, None] ** 2 + dx.astype(np.float64)[None, :] ** 2)
    ).astype(np.int32)

    max_radius = int(math.ceil(max_diameter / 2.0)) + 1
    radii = np.arange(max_radius, dtype=np.float64)
    arguments = radial_scale * radii
    factors = np.ones_like(arguments)
    np.divide(np.arctan(arguments), arguments, out=factors, where=arguments != 0.0)
    factors *= 1.0 / zoom
    factor = factors[np.minimum(radius, max_radius - 1)]

    dx_scaled = np.floor(factor * dx[None, :] + 0.5).astype(np.int32)
    dy_scaled = np.floor(factor * dy[:, None] + 0.5).astype(np.int32)

    x_offset = int(width * x_corr)
    y_offset = int(height * y_corr)
    right_x = half_w + x_offset + dx_scaled
    left_x = width - 1 - half_w + x_offset - dx_scaled
    top_y = half_h + y_offset + dy_scaled
    bottom_y = height - 1 - half_h + y_offset - dy_scaled

    map_x = np.where(xs[None, :] < half_w, right_x, left_x).astype(np.float32)
    map_y = np.where(ys[:, None] < half_h, top_y, bottom_y).astype(np.float32)
    return map_x, map_y


class UsbLensCorrection(Node):
    def __init__(self, args: argparse.Namespace):
        super().__init__("rdk_vision_usb_lens_correction")
        self.args = args
        cv2.setNumThreads(max(1, args.cv_threads))
        self._condition = threading.Condition()
        self._pending: Image | None = None
        self._stopping = False
        self._last_error_at = 0.0
        self._map_cache: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
        self._received = 0
        self._overwritten = 0
        self._processed = 0
        self._stage_seconds = {"prepare": 0.0, "remap": 0.0, "publish": 0.0}
        self._report_started = time.monotonic()

        input_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.BEST_EFFORT,
        )
        # hobot_codec's BGR8 input subscriber requests RELIABLE QoS. Keep this
        # publisher compatible with that deployed node; the depth-one history
        # still bounds the local handoff.
        output_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
        )
        self.publisher = self.create_publisher(Image, args.output_topic, output_qos)
        self.subscription = self.create_subscription(
            Image, args.input_topic, self._on_image, input_qos
        )
        self._worker = threading.Thread(
            target=self._process_latest,
            name="usb-openmv-lens-correction",
            daemon=True,
        )
        self._worker.start()
        self._stats_timer = self.create_timer(10.0, self._report_stats)
        self.get_logger().info(
            "OpenMV radial lens mapping ready; "
            f"{args.input_topic} -> {args.output_topic}; "
            f"strength={args.strength:.3f}, zoom={args.zoom:.3f}, "
            f"center=({args.x_corr:.3f},{args.y_corr:.3f}), "
            f"OpenCV remap threads={args.cv_threads}; bgr8 in/out; latest-frame slot"
        )

    def _on_image(self, message: Image) -> None:
        with self._condition:
            self._received += 1
            if self._pending is not None:
                self._overwritten += 1
            self._pending = message
            self._condition.notify()

    def _maps(self, width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
        key = (width, height)
        maps = self._map_cache.get(key)
        if maps is None:
            float_map_x, float_map_y = build_openmv_maps(
                width, height, self.args.strength, self.args.zoom,
                self.args.x_corr, self.args.y_corr,
            )
            # OpenCV's fixed-point maps avoid converting 720p float maps on
            # every frame and are the recommended fast path for repeated remap.
            # nninterpolation=True emits integer source coordinates (map2=None),
            # matching OpenMV's nearest-pixel sampler.
            maps = cv2.convertMaps(
                float_map_x, float_map_y, cv2.CV_16SC2, nninterpolation=True
            )
            self._map_cache[key] = maps
            self.get_logger().info(
                f"OpenMV remap prepared for {width}x{height}; "
                "cached as fixed-point maps; source pixels outside the input are black"
            )
        return maps

    def _report_stats(self) -> None:
        elapsed = max(time.monotonic() - self._report_started, 1e-6)
        with self._condition:
            received, overwritten, processed = self._received, self._overwritten, self._processed
            stage_seconds = dict(self._stage_seconds)
            self._received = self._overwritten = self._processed = 0
            self._stage_seconds = {"prepare": 0.0, "remap": 0.0, "publish": 0.0}
            self._report_started = time.monotonic()
        divisor = max(processed, 1)
        self.get_logger().info(
            f"last 10s: received={received / elapsed:.1f} FPS, "
            f"corrected={processed / elapsed:.1f} FPS, latest-slot overwritten={overwritten}; "
            f"stage avg ms: prepare={stage_seconds['prepare'] * 1000 / divisor:.1f}, "
            f"remap={stage_seconds['remap'] * 1000 / divisor:.1f}, "
            f"publish={stage_seconds['publish'] * 1000 / divisor:.1f}"
        )

    def _process_latest(self) -> None:
        while True:
            with self._condition:
                while self._pending is None and not self._stopping:
                    self._condition.wait()
                if self._stopping:
                    return
                message = self._pending
                self._pending = None

            if message is None or not message.data:
                continue
            try:
                prepare_started = time.perf_counter()
                if message.encoding.lower() != "bgr8":
                    raise ValueError(f"expected bgr8, got {message.encoding!r}")
                height, width = int(message.height), int(message.width)
                row_bytes = width * 3
                if message.step < row_bytes or len(message.data) < message.step * height:
                    raise ValueError(
                        f"invalid Image layout: {width}x{height}, step={message.step}, "
                        f"data={len(message.data)}"
                    )
                rows = np.frombuffer(message.data, dtype=np.uint8).reshape(height, message.step)
                source = rows[:, :row_bytes].reshape(height, width, 3)
                map_x, map_y = self._maps(width, height)
                remap_started = time.perf_counter()
                corrected = cv2.remap(
                    source,
                    map_x,
                    map_y,
                    interpolation=cv2.INTER_NEAREST,
                    borderMode=cv2.BORDER_CONSTANT,
                    borderValue=(0, 0, 0),
                )
                publish_started = time.perf_counter()
                output = Image()
                output.header = message.header
                output.height = height
                output.width = width
                output.encoding = "bgr8"
                output.is_bigendian = 0
                output.step = row_bytes
                output.data = corrected.tobytes()
                self.publisher.publish(output)
                finished = time.perf_counter()
                with self._condition:
                    self._processed += 1
                    self._stage_seconds["prepare"] += remap_started - prepare_started
                    self._stage_seconds["remap"] += publish_started - remap_started
                    self._stage_seconds["publish"] += finished - publish_started
            except Exception as exc:  # One malformed frame must not stop preview.
                now = time.monotonic()
                if now - self._last_error_at >= 5.0:
                    self.get_logger().warning(f"USB OpenMV lens correction skipped a frame: {exc}")
                    self._last_error_at = now

    def close(self) -> None:
        with self._condition:
            self._stopping = True
            self._condition.notify_all()
        self._worker.join(timeout=2.0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-topic", required=True)
    parser.add_argument("--output-topic", required=True)
    parser.add_argument("--strength", type=float, default=1.6)
    parser.add_argument("--zoom", type=float, default=1.0)
    parser.add_argument("--x-corr", type=float, default=0.0)
    parser.add_argument("--y-corr", type=float, default=0.0)
    parser.add_argument("--cv-threads", type=int, choices=range(1, 5), default=2)
    args = parser.parse_args()
    if args.strength < 0.0:
        parser.error("strength must be non-negative")
    if args.zoom <= 0.0:
        parser.error("zoom must be positive")

    rclpy.init()
    node = UsbLensCorrection(args)
    try:
        rclpy.spin(node)
    finally:
        node.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
