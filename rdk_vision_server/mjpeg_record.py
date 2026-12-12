#!/usr/bin/env python3
"""Record unmodified JPEG frames, with bounded buffering and fail-fast I/O."""
import argparse
import os
import queue
import select
import shutil
import signal
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CompressedImage


class Recorder(Node):
    def __init__(self, args):
        super().__init__('rdk_vision_mjpeg_recorder')
        self.args = args
        self.frames = 0
        self.error = None
        self.last_frame = time.monotonic()
        self.frames_to_write = queue.Queue(maxsize=60)
        self.proc = subprocess.Popen([
            '/usr/bin/ffmpeg', '-hide_banner', '-loglevel', 'warning', '-y',
            '-f', 'image2pipe', '-framerate', str(args.fps), '-c:v', 'mjpeg',
            '-i', 'pipe:0', '-an', '-c:v', 'copy', '-movflags', '+faststart',
            '-f', 'mp4', args.output], stdin=subprocess.PIPE, stderr=sys.stderr,
            start_new_session=True, bufsize=0)
        os.set_blocking(self.proc.stdin.fileno(), False)
        self.writer = threading.Thread(target=self.write_frames, daemon=True)
        self.writer.start()
        self.subscription = self.create_subscription(CompressedImage, args.input_topic, self.on_frame, qos_profile_sensor_data)
        self.timer = self.create_timer(2.0, self.check_health)

    def fail(self, message):
        if self.error is None:
            self.error = message
            print('recording_error=' + message, flush=True)

    def on_frame(self, frame):
        data = bytes(frame.data)
        if not data.startswith(b'\xff\xd8'):
            self.fail('camera frame is not JPEG')
            return
        self.last_frame = time.monotonic()
        try:
            self.frames_to_write.put_nowait(data)
        except queue.Full:
            self.fail('recording queue full; disk or encoder cannot keep up')

    def check_health(self):
        if time.monotonic() - self.last_frame > (8 if self.frames else 14):
            self.fail('camera frames stopped or did not arrive in time')
        if shutil.disk_usage(Path(self.args.output).parent).free < self.args.min_free_gb * 1024**3:
            self.fail('remaining storage below configured threshold')
        if self.proc.poll() is not None:
            self.fail(f'ffmpeg exited: {self.proc.returncode}')

    def write_frames(self):
        fd = self.proc.stdin.fileno()
        try:
            while True:
                data = self.frames_to_write.get()
                if data is None:
                    return
                remaining = memoryview(data)
                deadline = time.monotonic() + 5.0
                while remaining:
                    if self.error or self.proc.poll() is not None:
                        return
                    _, writable, _ = select.select([], [fd], [], 0.2)
                    if not writable:
                        if time.monotonic() > deadline:
                            self.fail('recording output blocked for 5 seconds')
                            return
                        continue
                    try:
                        written = os.write(fd, remaining)
                    except BlockingIOError:
                        continue
                    remaining = remaining[written:]
                self.frames += 1
                if self.frames == 1:
                    Path(self.args.ready_file).write_text(datetime.now().astimezone().isoformat(timespec='seconds'), encoding='utf-8')
        except (BrokenPipeError, OSError) as exc:
            self.fail(f'writing recording failed: {exc}')

    def close(self):
        try:
            self.frames_to_write.put(None, timeout=1)
        except queue.Full:
            self.fail('recording queue could not drain')
        self.writer.join(timeout=7)
        if self.writer.is_alive():
            self.fail('recording writer did not stop')
            self.proc.terminate()
            self.writer.join(timeout=2)
        try:
            self.proc.stdin.close()
        except OSError:
            pass
        try:
            code = self.proc.wait(timeout=8)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            code = self.proc.wait()
        print(f'frames={self.frames} ffmpeg_exit={code} error={self.error}', flush=True)
        return code == 0 and self.frames > 0 and not self.error


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input-topic', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--fps', type=int, choices=(5, 15, 20, 30), required=True)
    parser.add_argument('--ready-file', required=True)
    parser.add_argument('--min-free-gb', type=float, default=1.0)
    args = parser.parse_args()
    rclpy.init()
    node = Recorder(args)
    stopping = False
    def stop(*_):
        nonlocal stopping
        stopping = True
    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    try:
        while rclpy.ok() and not stopping and not node.error:
            rclpy.spin_once(node, timeout_sec=0.2)
    finally:
        success = node.close()
        node.destroy_node()
        rclpy.shutdown()
    if not success:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
