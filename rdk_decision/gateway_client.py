"""通过已有 TCP 网关收发电控帧；不自动连接、不启动线程、不自动驱动小车。"""

from __future__ import annotations

import socket
import threading
import time

try:
    from . import uart_protocol as protocol
except ImportError:
    import uart_protocol as protocol


class GatewayClient:
    """比赛程序显式连接后调用；速度命令需由上层周期续发。"""

    def __init__(self, host: str = "127.0.0.1", port: int = 8768, timeout: float = 0.2):
        self.host, self.port, self.timeout = host, port, timeout
        self._socket: socket.socket | None = None
        self._parser = protocol.FrameParser()
        self._seq = 0
        # 0x18 is cached by the STM32 for 60 s, independently of other frame types.
        # Give state 8 the upper 128 IDs; PC uses the lower half.
        self._relocalize_seq = time.monotonic_ns() & 0x7F
        self._send_lock = threading.Lock()

    def connect(self) -> None:
        if self._socket is not None:
            raise RuntimeError("网关已经连接")
        sock = socket.create_connection((self.host, self.port), timeout=self.timeout)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        sock.settimeout(self.timeout)
        self._parser = protocol.FrameParser()
        self._socket = sock

    def close(self) -> None:
        sock, self._socket = self._socket, None
        if sock is not None:
            sock.close()

    def _send(self, builder, *args: int) -> int:
        with self._send_lock:
            if self._socket is None:
                raise ConnectionError("网关未连接")
            relocalizing = builder is protocol.relocalize_frame
            seq = 0x80 | self._relocalize_seq if relocalizing else self._seq
            frame = builder(seq, *args)
            try:
                self._socket.sendall(frame)
            except OSError:
                self.close()
                raise
            if relocalizing:
                self._relocalize_seq = (self._relocalize_seq + 1) & 0x7F
            else:
                self._seq = (seq + 1) % 256
            return seq

    def send_raw(self, frame: bytes) -> None:
        """Send a prebuilt frame without allowing concurrent stream interleaving."""
        with self._send_lock:
            if self._socket is None:
                raise ConnectionError("网关未连接")
            try:
                self._socket.sendall(frame)
            except OSError:
                self.close()
                raise

    def stop(self) -> int:
        return self._send(protocol.stop_frame)

    def set_velocity(self, vx_mm_s: int, vy_mm_s: int, wz_ddeg_s: int) -> int:
        return self._send(protocol.velocity_frame, vx_mm_s, vy_mm_s, wz_ddeg_s)

    def action(self, action_id: int, argument_mm: int = 0) -> int:
        return self._send(protocol.action_frame, action_id, argument_mm)

    def move_distance(self, distance_mm: int, direction_ddeg: int, speed_mm_s: int) -> int:
        return self._send(protocol.move_distance_frame, distance_mm, direction_ddeg, speed_mm_s)

    def relocalize(self, x_mm: int, y_mm: int, yaw_mdeg: int | None) -> int:
        return self._send(protocol.relocalize_frame, x_mm, y_mm, yaw_mdeg)

    def state8_control(self, operation: int) -> int:
        return self._send(protocol.state8_control_frame, operation)

    def set_camera(self, angle_ddeg: int) -> int:
        return self._send(protocol.servo_frame, 1, angle_ddeg)

    def set_camera_degrees(self, angle_degrees: int) -> int:
        """设置物理2号相机舵机角度（整数度），线协议自动换算。"""
        if isinstance(angle_degrees, bool) or not isinstance(angle_degrees, int) or not 0 <= angle_degrees <= 180:
            raise ValueError('相机角度应为 0～180 的整数度')
        return self.set_camera(angle_degrees * 10)

    def reset_odom(self) -> int:
        return self._send(protocol.reset_odom_frame)

    def receive(self) -> list[dict]:
        """读取已有反馈；超时返回空列表，断开抛出 ConnectionError。"""
        if self._socket is None:
            raise ConnectionError("网关未连接")
        try:
            data = self._socket.recv(4096)
        except socket.timeout:
            return []
        except OSError:
            self.close()
            raise
        if not data:
            self.close()
            raise ConnectionError("网关连接已关闭")
        return self._parser.feed(data)
