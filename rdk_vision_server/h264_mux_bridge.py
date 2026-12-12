#!/usr/bin/env python3
"""Write X5 hardware-encoded H.264 frames into an MP4 recording."""
from __future__ import annotations

import argparse
import signal
import subprocess
import sys
import threading
from pathlib import Path

import rclpy
from img_msgs.msg import H26XFrame
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy


class MuxBridge(Node):
    def __init__(self, args):
        super().__init__("rdk_vision_h264_mux")
        self.args = args
        timestamp_scale = 30 // args.fps
        ffmpeg_args = [
            args.ffmpeg, "-hide_banner", "-loglevel", "warning", "-f", "h264",
            "-framerate", str(args.fps), "-i", "pipe:0", "-an", "-c:v", "copy",
            "-bsf:v", f"setts=pts=PTS*{timestamp_scale}:dts=DTS*{timestamp_scale}",
            "-movflags", "+faststart", "-f", "mp4", args.output,
        ]
        # Runtime stops this bridge by signalling its process group. Keep FFmpeg
        # out of that group so it can finish reading stdin and write the MP4
        # trailer after the bridge handles SIGINT and closes the pipe.
        self.ffmpeg = subprocess.Popen(
            ffmpeg_args,
            stdin=subprocess.PIPE,
            stderr=sys.stderr,
            start_new_session=True,
        )
        self.pending_lock = threading.Condition()
        self.pending_frame: bytes | None = None
        self.writer_stop = False
        self.dropped_frames = 0
        self.waiting_for_keyframe = True
        self.cached_sps: bytes | None = None
        self.cached_pps: bytes | None = None
        self.writer = threading.Thread(target=self._write_latest, name="h264-latest-writer", daemon=True)
        self.writer.start()
        self.subscription = self.create_subscription(
            H26XFrame, args.input_topic, self.on_frame,
            QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=1, reliability=ReliabilityPolicy.BEST_EFFORT),
        )
        if args.ready_file:
            Path(args.ready_file).write_text("ready\n", encoding="utf-8")
        self.get_logger().info(
            f"H.264 {args.mode} mux ready: {args.input_topic} -> {args.output}, "
            f"target={args.fps} FPS, timestamp scale={timestamp_scale}"
        )

    def on_frame(self, frame: H26XFrame) -> None:
        payload = bytes(frame.data)
        if not payload or self.ffmpeg.poll() is not None:
            return
        nals = self._annexb_nals(payload)
        nal_types = {nal_type for nal_type, _ in nals}
        for nal_type, nal in nals:
            if nal_type == 7:
                self.cached_sps = nal
            elif nal_type == 8:
                self.cached_pps = nal
        if self.waiting_for_keyframe:
            # H.264 parameter sets may arrive in earlier messages than the
            # first IDR. Cache them while waiting, then prepend them if this
            # IDR message does not contain both headers itself.
            if 5 not in nal_types or self.cached_sps is None or self.cached_pps is None:
                return
            if not {7, 8}.issubset(nal_types):
                payload = self.cached_sps + self.cached_pps + b"".join(
                    nal for nal_type, nal in nals if nal_type not in (7, 8)
                )
            self.waiting_for_keyframe = False
            self.get_logger().info("received H.264 SPS/PPS and IDR; starting MP4 stream")
        with self.pending_lock:
            if self.pending_frame is not None:
                self.dropped_frames += 1
            self.pending_frame = payload
            self.pending_lock.notify()

    @staticmethod
    def _annexb_nals(data: bytes) -> list[tuple[int, bytes]]:
        starts: list[tuple[int, int]] = []
        index = 0
        while index + 3 < len(data):
            if data[index:index + 4] == b"\x00\x00\x00\x01":
                starts.append((index, 4))
                index += 4
            elif data[index:index + 3] == b"\x00\x00\x01":
                starts.append((index, 3))
                index += 3
            else:
                index += 1
        result: list[tuple[int, bytes]] = []
        for i, (start, prefix_size) in enumerate(starts):
            end = starts[i + 1][0] if i + 1 < len(starts) else len(data)
            header = start + prefix_size
            if header < end:
                result.append((data[header] & 0x1F, data[start:end]))
        return result

    def _write_latest(self) -> None:
        while True:
            with self.pending_lock:
                self.pending_lock.wait_for(lambda: self.writer_stop or self.pending_frame is not None)
                if self.writer_stop and self.pending_frame is None:
                    return
                payload = self.pending_frame
                self.pending_frame = None
            if not payload or self.ffmpeg.poll() is not None:
                continue
            try:
                self.ffmpeg.stdin.write(payload)
                self.ffmpeg.stdin.flush()
            except (BrokenPipeError, OSError) as exc:
                self.get_logger().error(f"FFmpeg input pipe failed: {exc}")
                with self.pending_lock:
                    self.writer_stop = True
                    self.pending_frame = None
                    self.pending_lock.notify_all()
                return

    def close(self) -> None:
        with self.pending_lock:
            self.writer_stop = True
            self.pending_lock.notify_all()
        self.writer.join(timeout=2.0)
        if self.ffmpeg.poll() is not None:
            return
        try:
            if self.ffmpeg.stdin:
                self.ffmpeg.stdin.close()
            self.ffmpeg.wait(timeout=8)
        except subprocess.TimeoutExpired:
            self.ffmpeg.terminate()
            try:
                self.ffmpeg.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.ffmpeg.kill()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("mp4",), required=True)
    parser.add_argument("--input-topic", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--fps", type=int, required=True)
    parser.add_argument("--ffmpeg", default="/usr/bin/ffmpeg")
    parser.add_argument("--ready-file", default="")
    args = parser.parse_args()
    rclpy.init()
    node = MuxBridge(args)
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
