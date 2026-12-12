"""High-speed, low-latency WebSocket MJPEG stream receiver."""

from __future__ import annotations

import socket
import threading
import time

from PySide6.QtCore import QThread, Signal
import websocket


class StreamReceiverThread(QThread):
    connected = Signal(bool, str)
    frame_ready = Signal()
    stats_updated = Signal(float, float, int)  # fps, mbps, drops

    def __init__(self, host: str, port: int = 8767, camera: str = "usb_camera"):
        super().__init__()
        self.host = host.strip()
        self.port = port
        self.camera = camera
        self._stop_event = threading.Event()
        self._ws: websocket.WebSocket | None = None
        self._ws_lock = threading.Lock()

        # Latest frame atomic slot
        self._frame_lock = threading.Lock()
        self._latest_jpeg: bytes | None = None
        self._latest_timestamp: float = 0.0

        # Performance stats
        self._frames_count = 0
        self._bytes_count = 0
        self._dropped_count = 0
        self._last_stats_time = time.monotonic()

    def update_endpoint(self, host: str, port: int = 8767) -> None:
        self.host = host.strip()
        self.port = port

    def get_latest_frame(self) -> tuple[bytes, float] | None:
        with self._frame_lock:
            if self._latest_jpeg is None:
                return None
            frame = (self._latest_jpeg, self._latest_timestamp)
            self._latest_jpeg = None
            return frame

    def peek_latest_frame(self) -> tuple[bytes, float] | None:
        with self._frame_lock:
            if self._latest_jpeg is None:
                return None
            return (self._latest_jpeg, self._latest_timestamp)

    def stop(self) -> None:
        self._stop_event.set()
        with self._ws_lock:
            if self._ws is not None:
                try:
                    self._ws.close()
                except Exception:
                    pass
        self.wait(2000)

    def run(self) -> None:
        self._stop_event.clear()
        ws_url = f"ws://{self.host}:{self.port}/ws/{self.camera}"
        backoff_seconds = (1.0, 2.0, 4.0)
        attempt = 0

        while not self._stop_event.is_set():
            try:
                self.connected.emit(False, f"正在连接视频流 ({self.host})...")
                ws = websocket.WebSocket(enable_multithread=True, skip_utf8_validation=True)
                ws.connect(
                    ws_url,
                    timeout=4.0,
                    sockopt=[(socket.SOL_SOCKET, socket.SO_RCVBUF, 512 * 1024)],
                    http_proxy_host=None,
                )
                ws.settimeout(1.0)
                with self._ws_lock:
                    self._ws = ws

                self.connected.emit(True, "视频流已连接")
                attempt = 0
                self._last_stats_time = time.monotonic()
                self._frames_count = 0
                self._bytes_count = 0
                self._dropped_count = 0

                while not self._stop_event.is_set():
                    try:
                        msg = ws.recv()
                    except websocket.WebSocketTimeoutException:
                        continue

                    if not msg:
                        raise RuntimeError("WebSocket 流已被服务端关闭")

                    now = time.monotonic()
                    if isinstance(msg, bytes) and msg.startswith(b"\xff\xd8"):
                        with self._frame_lock:
                            if self._latest_jpeg is not None:
                                self._dropped_count += 1
                            self._latest_jpeg = msg
                            self._latest_timestamp = now
                            self._frames_count += 1
                            self._bytes_count += len(msg)

                        self.frame_ready.emit()

                    # Periodic statistics emission
                    elapsed = now - self._last_stats_time
                    if elapsed >= 1.0:
                        fps = self._frames_count / elapsed
                        mbps = (self._bytes_count * 8.0) / (elapsed * 1_000_000.0)
                        self.stats_updated.emit(fps, mbps, self._dropped_count)
                        self._last_stats_time = now
                        self._frames_count = 0
                        self._bytes_count = 0
                        self._dropped_count = 0

            except Exception as exc:
                with self._ws_lock:
                    if self._ws is not None:
                        try:
                            self._ws.close()
                        except Exception:
                            pass
                        self._ws = None

                if not self._stop_event.is_set():
                    wait_time = backoff_seconds[min(attempt, len(backoff_seconds) - 1)]
                    self.connected.emit(False, f"视频流断开，{wait_time:.0f}s 后重试 ({exc})")
                    self._stop_event.wait(wait_time)
                    attempt += 1

        self.connected.emit(False, "视频流已停止")
