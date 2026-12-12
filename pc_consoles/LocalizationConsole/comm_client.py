"""Thread-safe Communication Client for RDK TCP Gateway or Direct Serial Port."""

from __future__ import annotations

import socket
import select
import threading
import time
from collections import deque
from typing import Any

from PySide6.QtCore import QObject, Signal

from protocol_v02 import FrameParser, build_frame


class CommClient(QObject):
    """Handles communication with RDK Gateway (TCP) or Direct STM32 (Serial)."""

    # Signals for UI
    connected = Signal(bool, str)  # is_connected, message
    odom_received = Signal(dict)   # parsed ODOM dict
    motion_state_received = Signal(dict)  # parsed MOTION_STATE dict
    action_state_received = Signal(dict)  # parsed ACTION_STATE dict
    servo_state_received = Signal(dict)   # parsed SERVO_STATE dict
    relocalize_result_received = Signal(dict)  # parsed RELOCALIZE_RESULT dict
    raw_packet_logged = Signal(str, str)  # direction ("TX" or "RX"), hex_str
    motion_command_sent = Signal(int, int)  # frame type, command sequence; emitted for every sent motion frame
    stats_updated = Signal(float, float, float)  # odom_hz, rx_fps, tx_fps

    def __init__(self):
        super().__init__()
        self.is_connected = False
        self._mode = "TCP"  # "TCP" or "SERIAL"
        self._host = "192.168.1.100"
        self._port = 8768
        self._serial_port = "COM8"
        self._baud_rate = 115200

        self._sock: socket.socket | None = None
        self._serial_conn: Any = None
        self._running = False
        self._session_stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._tx_thread: threading.Thread | None = None
        self._tx_condition = threading.Condition()
        self._tx_queue = deque()
        self._tx_queue_limit = 256
        self._tx_stale_dropped = 0
        self._parser = FrameParser()

        # Stats
        self._rx_frames = 0
        self._tx_frames = 0
        self._odom_frames_in_window = 0
        self._rx_window = 0
        self._tx_window = 0
        self._last_rx_log = {}
        self._last_tx_velocity = None
        self._last_tx_velocity_log_time = 0.0
        self._last_stats_time = time.monotonic()
        self._current_odom_hz = 0.0

        # SEQ counter
        self._seq = 0
        self._relocalize_seq = time.monotonic_ns() & 0x7F
        self.remote_control_owner = False

    def set_remote_control_owner(self, enabled: bool) -> None:
        """Prevent PC motion frames from competing with RDK-local State 8."""
        self.remote_control_owner = bool(enabled)

    def get_next_seq(self) -> int:
        seq = self._seq
        self._seq = (self._seq + 1) & 0xFF
        return seq

    def get_next_relocalize_seq(self) -> int:
        # STM32 separately caches 0x18 by SEQ for one minute. Motion can wrap
        # every few seconds, so it must not consume identifiers in this stream.
        seq = self._relocalize_seq
        self._relocalize_seq = (seq + 1) & 0x7F
        return seq

    @property
    def connection_requested(self) -> bool:
        """True while connected, connecting, or automatically retrying."""
        return self._running

    def connect_tcp(self, host: str, port: int = 8768) -> None:
        self.disconnect_comm()
        self._mode = "TCP"
        self._host = host.strip()
        self._port = int(port)
        self._start_session(self._tcp_worker, self._host, self._port)

    def connect_serial(self, port_name: str, baud_rate: int = 115200) -> None:
        self.disconnect_comm()
        self._mode = "SERIAL"
        self._serial_port = port_name.strip()
        self._baud_rate = int(baud_rate)
        self._start_session(self._serial_worker, self._serial_port, self._baud_rate)

    def _start_session(self, worker, *args) -> None:
        with self._tx_condition:
            self._session_stop = threading.Event()
            self._running = True
            self._thread = threading.Thread(target=worker, args=(self._session_stop, *args), daemon=True)
            self._thread.start()
            self.connected.emit(False, "正在连接")

    def disconnect_comm(self) -> None:
        with self._tx_condition:
            was_requested = self._running or self.is_connected
            self._session_stop.set()
            self._running = self.is_connected = False
            sock, serial_conn = self._sock, self._serial_conn
            self._sock = self._serial_conn = None
            workers = (self._thread, self._tx_thread)
            self._thread = self._tx_thread = None
            self._tx_queue.clear()
            self._tx_condition.notify_all()
            if was_requested:
                self.connected.emit(False, "已断开连接")

        if sock is not None:
            self._close_tcp_socket(sock)
        if serial_conn is not None:
            try:
                serial_conn.close()
            except OSError:
                pass
        current = threading.current_thread()
        for worker in workers:
            if worker and worker.is_alive() and worker is not current:
                worker.join(timeout=0.5)

    @staticmethod
    def _close_tcp_socket(sock: socket.socket) -> None:
        try:
            sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        sock.close()

    def send_frame(self, data: bytes) -> bool:
        if not self.is_connected:
            return False

        try:
            data = bytes(data)
            if (self.remote_control_owner and len(data) >= 3
                    and data[2] in (0x10, 0x11, 0x13, 0x14, 0x16, 0x17, 0x18, 0x19)):
                self.raw_packet_logged.emit("BLOCKED", data.hex().upper())
                return False
            if self._mode == "TCP" and self._sock:
                if len(data) < 5 or data[:2] != b"\xaa\x55":
                    return False
                kind = data[2]
                now = time.monotonic()
                with self._tx_condition:
                    if not self._running or not self.is_connected or self._sock is None:
                        return False
                    if kind == 0x10:
                        # STOP overtakes any frame that has not reached RDK yet.
                        self._tx_queue.clear()
                    elif kind == 0x11:
                        # Velocity is a stream: only the newest unsent setpoint matters.
                        self._tx_queue = deque(
                            item for item in self._tx_queue if item[0][2] != 0x11
                        )
                    elif kind == 0x13:
                        # Servo targets are also latest-value commands per servo.
                        servo_id = data[4] if len(data) > 4 else None
                        self._tx_queue = deque(
                            item for item in self._tx_queue
                            if not (item[0][2] == 0x13 and len(item[0]) > 4
                                    and item[0][4] == servo_id)
                        )
                    if len(self._tx_queue) >= self._tx_queue_limit:
                        return False
                    self._tx_queue.append((data, now))
                    self._tx_condition.notify()
                return True
            elif self._mode == "SERIAL" and self._serial_conn:
                self._serial_conn.write(data)
                self._serial_conn.flush()
            else:
                return False
            self._record_sent_frame(data)
            return True
        except Exception as exc:
            self.disconnect_comm()
            self.connected.emit(False, f"发送失败: {exc}")
            return False

    def _record_sent_frame(self, data: bytes) -> None:
        self._tx_frames += 1
        self._tx_window += 1
        if data[2] in (0x10, 0x11, 0x13, 0x14, 0x16, 0x17, 0x18):
            self.motion_command_sent.emit(data[2], data[3])
        if data[2] == 0x11:
            payload = data[4:-1]
            now = time.monotonic()
            if payload != self._last_tx_velocity and now - self._last_tx_velocity_log_time >= 1.0:
                self.raw_packet_logged.emit("TX", data.hex().upper())
                self._last_tx_velocity = payload
                self._last_tx_velocity_log_time = now
        else:
            self._last_tx_velocity = None
            self.raw_packet_logged.emit("TX", data.hex().upper())

    def _drop_tcp_connection(self, stop: threading.Event, sock: socket.socket, message: str) -> None:
        with self._tx_condition:
            if stop.is_set() or self._sock is not sock:
                return
            self._sock = None
            self.is_connected = False
            self._tx_queue.clear()
            self._tx_condition.notify_all()
            self.connected.emit(False, message)
        self._close_tcp_socket(sock)

    def _tcp_send_worker(self, stop: threading.Event, sock: socket.socket) -> None:
        while not stop.is_set():
            with self._tx_condition:
                while not stop.is_set() and self._sock is sock and not self._tx_queue:
                    self._tx_condition.wait(timeout=0.5)
                if stop.is_set() or self._sock is not sock:
                    return
                data, queued_at = self._tx_queue.popleft()

            # One-shot ACTION/MOVE/RELOCALIZE frames do not expire in this queue.
            if data[2] in (0x11, 0x13) and time.monotonic() - queued_at > 0.1:
                self._tx_stale_dropped += 1
                continue
            try:
                view = memoryview(data)
                deadline = time.monotonic() + 1.0
                while view:
                    if stop.is_set() or self._sock is not sock:
                        return
                    if time.monotonic() >= deadline:
                        raise TimeoutError("TCP 写入超过 1 秒")
                    _, writable, exceptional = select.select([], [sock], [sock], 0.1)
                    if exceptional:
                        raise ConnectionError("TCP socket 写入异常")
                    if not writable:
                        continue
                    try:
                        sent = sock.send(view)
                    except (BlockingIOError, InterruptedError):
                        continue
                    if sent <= 0:
                        raise ConnectionResetError("TCP 写入连接已关闭")
                    view = view[sent:]
                with self._tx_condition:
                    if not stop.is_set() and self._sock is sock:
                        self._record_sent_frame(data)
            except (OSError, ValueError) as exc:
                self._drop_tcp_connection(stop, sock, f"发送失败，正在重连：{exc}")
                return

    def _tcp_worker(self, stop: threading.Event, host: str, port: int) -> None:
        while not stop.is_set():
            sock = None
            tx_worker = None
            try:
                sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                sock.settimeout(3.0)
                sock.connect((host, port))
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                sock.setblocking(False)
                with self._tx_condition:
                    if stop.is_set():
                        return
                    self._sock = sock
                    self._tx_queue.clear()
                    self._parser = FrameParser()
                    self.is_connected = True
                    tx_worker = threading.Thread(target=self._tcp_send_worker, args=(stop, sock), daemon=True)
                    self._tx_thread = tx_worker
                    tx_worker.start()
                    self.connected.emit(True, f"已连接至 RDK 网关 ({host}:{port})")
                while not stop.is_set() and self._sock is sock:
                    readable, _, exceptional = select.select([sock], [], [sock], 0.5)
                    if exceptional:
                        raise ConnectionError("TCP socket 读取异常")
                    if not readable:
                        with self._tx_condition:
                            if not stop.is_set() and self._sock is sock:
                                self._check_stats()
                        continue
                    try:
                        chunk = sock.recv(256)
                    except (BlockingIOError, InterruptedError):
                        continue
                    if not chunk:
                        raise ConnectionResetError("远端关闭了连接")
                    with self._tx_condition:
                        if not stop.is_set() and self._sock is sock:
                            self._handle_incoming_chunk(chunk)
            except (OSError, ValueError) as exc:
                if sock is not None and tx_worker is not None:
                    self._drop_tcp_connection(stop, sock, f"RDK 通信中断，正在重连：{exc}")
                else:
                    with self._tx_condition:
                        if not stop.is_set():
                            self.connected.emit(False, f"连接 RDK 失败，正在重连：{exc}")
            finally:
                if sock is not None:
                    self._close_tcp_socket(sock)
                if tx_worker is not None:
                    tx_worker.join(timeout=0.2)
                    with self._tx_condition:
                        if self._tx_thread is tx_worker:
                            self._tx_thread = None
            stop.wait(1.0)

    def _serial_worker(self, stop: threading.Event, port: str, baud_rate: int) -> None:
        conn = None
        try:
            import serial
            conn = serial.Serial(port, baud_rate, timeout=0.2)
            with self._tx_condition:
                if stop.is_set():
                    return
                self._serial_conn = conn
                self._parser = FrameParser()
                self.is_connected = True
                self.connected.emit(True, f"已打开串口 {port} ({baud_rate})")
            while not stop.is_set():
                chunk = conn.read(64)
                with self._tx_condition:
                    if stop.is_set():
                        break
                    if chunk:
                        self._handle_incoming_chunk(chunk)
                    else:
                        self._check_stats()
        except (ImportError, OSError) as exc:
            with self._tx_condition:
                if not stop.is_set():
                    self._running = self.is_connected = False
                    self.connected.emit(False, f"串口通讯异常：{exc}")
        finally:
            with self._tx_condition:
                if not stop.is_set():
                    stop.set()
                    self._serial_conn = None
                    self._running = self.is_connected = False
            if conn is not None:
                conn.close()

    def _handle_incoming_chunk(self, chunk: bytes) -> None:
        frames = self._parser.feed(chunk)
        for frame_dict in frames:
            self._rx_frames += 1
            self._rx_window += 1
            name = frame_dict.get("name")
            if name == 'MOTION_STATE':
                key, value = name, (frame_dict.get('state'), frame_dict.get('command_seq'), frame_dict.get('reason'))
            elif name == 'ACTION_STATE':
                key, value = name, (frame_dict.get('command_seq'), frame_dict.get('action_id'), frame_dict.get('step'), frame_dict.get('status'), frame_dict.get('reason'))
            elif name == 'SERVO_STATE':
                key = (name, frame_dict.get('servo_id'))
                value = (frame_dict.get('state'), frame_dict.get('command_seq'))
            elif name == 'RELOCALIZE_RESULT':
                key = (name, frame_dict.get('command_seq'))
                value = (frame_dict.get('status'), frame_dict.get('reason'), frame_dict.get('epoch'))
            else:
                key, value = None, None
            if key is not None and self._last_rx_log.get(key) != value:
                self._last_rx_log[key] = value
                self.raw_packet_logged.emit("RX", frame_dict.get("raw_hex", ""))
            if name == "ODOM":
                self._odom_frames_in_window += 1
                self.odom_received.emit(frame_dict)
            elif name == "MOTION_STATE":
                self.motion_state_received.emit(frame_dict)
            elif name == "ACTION_STATE":
                self.action_state_received.emit(frame_dict)
            elif name == "SERVO_STATE":
                self.servo_state_received.emit(frame_dict)
            elif name == "RELOCALIZE_RESULT":
                self.relocalize_result_received.emit(frame_dict)

        self._check_stats()

    def _check_stats(self) -> None:
        now = time.monotonic()
        elapsed = now - self._last_stats_time
        if elapsed >= 1.0:
            self._current_odom_hz = self._odom_frames_in_window / elapsed
            self._odom_frames_in_window = 0
            self._last_stats_time = now
            rx_fps, tx_fps = self._rx_window / elapsed, self._tx_window / elapsed
            self._rx_window = self._tx_window = 0
            self.stats_updated.emit(self._current_odom_hz, rx_fps, tx_fps)
