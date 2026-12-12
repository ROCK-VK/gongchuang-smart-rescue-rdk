#!/usr/bin/env python3
"""Forward the newest hardware-encoded ROS JPEG as one binary WebSocket message."""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import select
import signal
import socket
import struct
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

import rclpy
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CompressedImage


WEBSOCKET_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"


class LatestJpeg:
    def __init__(self):
        self._lock = threading.Lock()
        self._frames = {
            "imx219": (0, b""),
            "d435i": (0, b""),
            "d435i_rgb": (0, b""),
            "usb_camera": (0, b""),
        }

    def replace(self, camera: str, payload: bytes) -> None:
        if not payload:
            return
        with self._lock:
            sequence, _previous = self._frames[camera]
            self._frames[camera] = (sequence + 1, payload)

    def read_after(self, camera: str, sequence: int) -> tuple[int, bytes] | None:
        with self._lock:
            current_sequence, payload = self._frames[camera]
            if current_sequence <= sequence or not payload:
                return None
            return current_sequence, payload


class JpegSubscriber(Node):
    def __init__(self, latest: LatestJpeg, topics: dict[str, str]):
        super().__init__("rdk_vision_jpeg_ws")
        qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.BEST_EFFORT,
        )
        self._subscriptions = [
            self.create_subscription(
                CompressedImage,
                topic,
                lambda msg, camera=camera: latest.replace(camera, bytes(msg.data)),
                qos,
            )
            for camera, topic in topics.items()
        ]


def _websocket_message(opcode: int, payload: bytes) -> bytes:
    size = len(payload)
    if size < 126:
        header = struct.pack("!BB", 0x80 | opcode, size)
    elif size <= 0xFFFF:
        header = struct.pack("!BBH", 0x80 | opcode, 126, size)
    else:
        header = struct.pack("!BBQ", 0x80 | opcode, 127, size)
    return header + payload


def _recv_exact(sock: socket.socket, length: int) -> bytes:
    chunks = bytearray()
    while len(chunks) < length:
        chunk = sock.recv(length - len(chunks))
        if not chunk:
            raise ConnectionError("WebSocket peer closed")
        chunks.extend(chunk)
    return bytes(chunks)


def _read_client_control_frame(sock: socket.socket) -> tuple[int, bytes]:
    first, second = _recv_exact(sock, 2)
    opcode = first & 0x0F
    masked = bool(second & 0x80)
    size = second & 0x7F
    if size == 126:
        size = struct.unpack("!H", _recv_exact(sock, 2))[0]
    elif size == 127:
        size = struct.unpack("!Q", _recv_exact(sock, 8))[0]
    if size > 1_048_576:
        raise ValueError("oversized client WebSocket control frame")
    mask = _recv_exact(sock, 4) if masked else b""
    payload = bytearray(_recv_exact(sock, size))
    if masked:
        for index in range(len(payload)):
            payload[index] ^= mask[index & 3]
    return opcode, bytes(payload)


class JpegWebSocketServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address, latest: LatestJpeg, active_file: Path):
        self.latest = latest
        self.active_file = active_file
        self._active_lock = threading.Lock()
        self._active_cache: set[str] = set()
        self._active_cached_at = 0.0
        super().__init__(address, JpegWebSocketHandler)

    def active_cameras(self) -> set[str]:
        now = time.monotonic()
        with self._active_lock:
            if now - self._active_cached_at < 0.25:
                return set(self._active_cache)
            try:
                value = json.loads(self.active_file.read_text(encoding="utf-8"))
                cameras = {
                    camera for camera in value.get("cameras", [])
                    if camera in ("imx219", "d435i", "d435i_rgb", "usb_camera")
                }
            except (OSError, ValueError, TypeError, AttributeError):
                cameras = set()
            self._active_cache = cameras
            self._active_cached_at = now
            return set(cameras)


class JpegWebSocketHandler(BaseHTTPRequestHandler):
    server: JpegWebSocketServer
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        return

    def do_GET(self):  # noqa: N802 - BaseHTTPRequestHandler API
        request_path = urlsplit(self.path).path
        if request_path == "/health":
            self.send_response(200)
            self.send_header("X-RDKVision-Preview", "jpeg-ws-v3")
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"ok")
            return
        camera = request_path.strip("/").split("/")
        if len(camera) != 2 or camera[0] != "ws" or camera[1] not in (
            "imx219", "d435i", "d435i_rgb", "usb_camera"
        ):
            self.send_error(404, "Unknown camera stream")
            return
        camera_id = camera[1]
        if camera_id not in self.server.active_cameras():
            self.send_error(409, "Camera is not active in the current display mode")
            return
        key = self.headers.get("Sec-WebSocket-Key", "")
        if self.headers.get("Upgrade", "").lower() != "websocket" or not key:
            self.send_error(400, "WebSocket upgrade required")
            return
        accept = base64.b64encode(hashlib.sha1((key + WEBSOCKET_GUID).encode("ascii")).digest()).decode("ascii")
        self.send_response(101, "Switching Protocols")
        self.send_header("Upgrade", "websocket")
        self.send_header("Connection", "Upgrade")
        self.send_header("Sec-WebSocket-Accept", accept)
        self.end_headers()
        self.wfile.flush()
        self.close_connection = True
        conn = self.connection
        try:
            conn.settimeout(0.1)
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            conn.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 256 * 1024)
            sequence = 0
            while camera_id in self.server.active_cameras():
                latest = self.server.latest.read_after(camera_id, sequence)
                if latest is not None:
                    sequence, payload = latest
                    conn.settimeout(2.0)
                    conn.sendall(_websocket_message(0x2, payload))
                    conn.settimeout(0.1)
                readable, _writable, _exceptional = select.select([conn], [], [], 0.01)
                if readable:
                    try:
                        opcode, payload = _read_client_control_frame(conn)
                    except (ConnectionError, OSError, ValueError, socket.timeout):
                        break
                    if opcode == 0x8:
                        try:
                            conn.sendall(_websocket_message(0x8, payload))
                        except OSError:
                            pass
                        break
                    if opcode == 0x9:
                        try:
                            conn.sendall(_websocket_message(0xA, payload))
                        except OSError:
                            break
                if latest is None:
                    time.sleep(0.003)
        except (BrokenPipeError, ConnectionResetError, OSError, socket.timeout):
            pass


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--active-file", type=Path, required=True)
    parser.add_argument("--imx-topic", required=True)
    parser.add_argument("--d435-topic", required=True)
    parser.add_argument("--d435-rgb-topic", required=True)
    parser.add_argument("--usb-topic", required=True)
    args = parser.parse_args()

    rclpy.init()
    latest = LatestJpeg()
    node = JpegSubscriber(
        latest,
        {
            "imx219": args.imx_topic,
            "d435i": args.d435_topic,
            "d435i_rgb": args.d435_rgb_topic,
            "usb_camera": args.usb_topic,
        },
    )
    ros_thread = threading.Thread(target=rclpy.spin, args=(node,), name="jpeg-ros-subscriber", daemon=True)
    ros_thread.start()
    server = JpegWebSocketServer((args.host, args.port), latest, args.active_file)
    server_thread = threading.Thread(target=server.serve_forever, name="jpeg-websocket-server", daemon=True)
    server_thread.start()
    stopped = threading.Event()

    def request_stop(_signum, _frame):
        stopped.set()

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    print(f"JPEG WebSocket listening on {args.host}:{args.port}", flush=True)
    try:
        while not stopped.wait(0.5):
            pass
    finally:
        server.shutdown()
        server.server_close()
        node.destroy_node()
        rclpy.shutdown()
        ros_thread.join(timeout=1.0)


if __name__ == "__main__":
    main()
