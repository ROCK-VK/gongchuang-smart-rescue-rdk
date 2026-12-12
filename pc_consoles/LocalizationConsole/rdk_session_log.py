"""One Markdown communication log per Linux boot, with ten-boot retention."""

from __future__ import annotations

import datetime as _dt
import os
import queue
import socket
import struct
import sys
import threading
import time
from pathlib import Path


FRAME_LENGTHS = {
    0x10: 5, 0x11: 11, 0x13: 8, 0x14: 5, 0x16: 10, 0x17: 11, 0x18: 18, 0x19: 6,
    0x80: 18, 0x81: 8, 0x82: 10, 0x84: 8, 0x85: 12,
    0x86: 7, 0x87: 9,
}
ACTION_NAMES = {
    1: "CLEAR", 2: "AVOID_MATERIAL", 3: "AVOID_CASUALTY", 4: "GRAB",
    5: "PUSH_BLOCK", 6: "RETURN_HOME", 7: "OPEN_CLAW", 8: "CLOSE_CLAW",
    9: "MOVE_DISTANCE", 10: "DEPART_1", 11: "DEPART_2", 12: "DEPART_3", 13: "DEPART_4",
}
MOTION_STATES = {0: "IDLE", 1: "VELOCITY", 2: "ACTION", 3: "ACTION_COMPLETED", 4: "STOPPED", 5: "FAILED"}
ACTION_STATES = {0: "IDLE", 1: "RUNNING", 2: "COMPLETED", 3: "CANCELLED", 4: "FAILED", 5: "QUEUED_LATEST"}
STATE8_OPERATIONS = {0: "DISABLE", 1: "ARM", 2: "STOP_ONCE"}
STATE8_RESULTS = {0: "REJECTED", 1: "ARMED", 2: "STOP_ACCEPTED", 3: "DISABLED"}
REASONS = {
    0: "NORMAL", 1: "STOP", 2: "VELOCITY_TIMEOUT", 3: "ACTION_TIMEOUT", 4: "SENSOR_ERROR",
    5: "BUSY_MUTEX", 6: "PARAM_OUT_OF_RANGE", 7: "EXECUTION_REJECTED", 8: "UART_FAULT",
    9: "SERVO_UNCALIBRATED", 10: "NO_ODOM_STOP", 255: "UNKNOWN",
}
RELOCALIZE_REASONS = {
    0: "OK",
    4: "SENSOR_OR_POSE_INVALID",
    5: "BUSY_OR_NOT_STATIONARY_OR_CONTROL_DISABLED",
    6: "INVALID_PAYLOAD_OR_SEQUENCE_COLLISION",
    7: "FEATURE_DISABLED_OR_STALE_FRAME_OR_CACHE_REVISION_CHANGED",
}


def _now() -> str:
    return _dt.datetime.now().astimezone().isoformat(timespec="milliseconds")


def _boot_identity() -> tuple[str, _dt.datetime]:
    """Return a stable Linux boot ID and its start time, with a portable fallback."""
    try:
        boot_id = Path("/proc/sys/kernel/random/boot_id").read_text(encoding="ascii").strip()
        btime = None
        with Path("/proc/stat").open("r", encoding="ascii") as stat_file:
            for line in stat_file:
                if line.startswith("btime "):
                    btime = int(line.split()[1])
                    break
        if boot_id and btime:
            return boot_id, _dt.datetime.fromtimestamp(btime).astimezone()
    except (OSError, ValueError, IndexError):
        pass
    started = _dt.datetime.now().astimezone()
    return f"nonlinux-{os.getpid()}-{started.strftime('%Y%m%d%H%M%S')}", started


def _frame_summary(frame: bytes) -> str:
    kind, seq = frame[2], frame[3]
    p = frame[4:-1]
    try:
        if kind == 0x10:
            return f"0x10 STOP seq={seq}"
        if kind == 0x11:
            vx, vy, wz = struct.unpack("<hhh", p)
            return f"0x11 VELOCITY seq={seq} vx={vx} vy={vy} wz={wz}"
        if kind == 0x13:
            servo_id, angle = struct.unpack("<Bh", p)
            return f"0x13 SERVO seq={seq} id={servo_id} angle_ddeg={angle}"
        if kind == 0x14:
            return f"0x14 RESET_ODOM seq={seq}"
        if kind == 0x16:
            action, arg = struct.unpack("<Bi", p)
            return f"0x16 ACTION seq={seq} id={action}:{ACTION_NAMES.get(action, 'UNKNOWN')} arg_mm={arg}"
        if kind == 0x17:
            distance, direction, speed = struct.unpack("<HhH", p)
            return f"0x17 MOVE_DISTANCE seq={seq} distance_mm={distance} direction_ddeg={direction} speed_mm_s={speed}"
        if kind == 0x18:
            has_yaw, x, y, yaw = struct.unpack("<Biii", p)
            return f"0x18 RELOCALIZE seq={seq} x_mm={x} y_mm={y} yaw_mdeg={yaw if has_yaw else 'unset'}"
        if kind == 0x19:
            operation, = struct.unpack("<B", p)
            return f"0x19 STATE8_CONTROL seq={seq} operation={operation}:{STATE8_OPERATIONS.get(operation, 'UNKNOWN')}"
        if kind == 0x80:
            x, y, yaw, flags = struct.unpack("<iiiB", p)
            return f"0x80 ODOM seq={seq} x_mm={x} y_mm={y} yaw_mdeg={yaw} valid={bool(flags & 1)}"
        if kind == 0x81:
            state, command_seq, reason = struct.unpack("<BBB", p)
            return (f"0x81 MOTION_STATE seq={seq} state={state}:{MOTION_STATES.get(state, 'UNKNOWN')} "
                    f"command_seq={command_seq} reason={reason}:{REASONS.get(reason, 'UNKNOWN')}")
        if kind == 0x82:
            command_seq, action, step, status, reason = struct.unpack("<BBBBB", p)
            return (f"0x82 ACTION_STATE seq={seq} command_seq={command_seq} action={action}:"
                    f"{ACTION_NAMES.get(action, 'UNKNOWN')} step={step} status={status}:"
                    f"{ACTION_STATES.get(status, 'UNKNOWN')} reason={reason}:{REASONS.get(reason, 'UNKNOWN')}")
        if kind == 0x84:
            servo_id, state, command_seq = struct.unpack("<BBB", p)
            return f"0x84 SERVO_STATE seq={seq} id={servo_id} state={state} command_seq={command_seq}"
        if kind == 0x85:
            command_seq, status, reason, epoch = struct.unpack("<BBBI", p)
            return (f"0x85 RELOCALIZE_RESULT seq={seq} command_seq={command_seq} "
                    f"status={status}:{'OK' if status == 0 else 'REJECTED'} "
                    f"reason={reason}:{RELOCALIZE_REASONS.get(reason, 'UNKNOWN')} epoch={epoch}")
        if kind == 0x86:
            button_id, event = struct.unpack("<BB", p)
            return f"0x86 BUTTON_EVENT seq={seq} button_id={button_id} event={event}"
        if kind == 0x87:
            command_seq, operation, status, reason = struct.unpack("<BBBB", p)
            return (f"0x87 STATE8_CONTROL_RESULT seq={seq} command_seq={command_seq} "
                    f"operation={operation}:{STATE8_OPERATIONS.get(operation, 'UNKNOWN')} "
                    f"status={status}:{STATE8_RESULTS.get(status, 'UNKNOWN')} reason={reason}")
    except (struct.error, ValueError):
        return f"0x{kind:02X} seq={seq} malformed"
    return f"0x{kind:02X} seq={seq}"


class BootSessionLogger:
    """Asynchronous compact Markdown logger; restarts in one OS boot share a file."""

    def __init__(self, log_dir: str = "/userdata/rdk_uart5_gateway/logs", max_sessions: int = 10):
        self.log_dir = Path(log_dir)
        self.max_sessions = min(10, max(1, int(max_sessions)))
        self.boot_id, self.boot_started = _boot_identity()
        boot_stamp = self.boot_started.strftime("%Y%m%d_%H%M%S")
        safe_boot_id = "".join(ch for ch in self.boot_id if ch.isalnum() or ch in "-_")[:36]
        self.path = self.log_dir / f"boot_{boot_stamp}_{safe_boot_id}.md"
        self._queue: queue.Queue[str | None] = queue.Queue()
        self._parse_lock = threading.Lock()
        self._buffers: dict[str, bytearray] = {}
        self._closed = False
        self._disabled = False
        try:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            first_for_boot = not self.path.exists()
            with self.path.open("a", encoding="utf-8", newline="\n") as out:
                if first_for_boot:
                    out.write(
                        "# RDK X5 上电通信与执行日志\n\n"
                        f"- 系统启动时间：{self.boot_started.isoformat(timespec='seconds')}\n"
                        f"- Boot ID：`{self.boot_id}`\n"
                        f"- 主机：`{socket.gethostname()}`\n"
                        f"- 日志策略：每次 Linux 上电一个文件，同次启动中的服务重启继续追加；最多保留 {self.max_sessions} 次启动\n"
                        f"- 日志进程首次启动：{_now()}\n\n"
                        "| 时间 | 方向 | 事件/帧 | 详细信息 | 原始 HEX |\n"
                        "|---|---|---|---|---|\n"
                    )
                else:
                    out.write(f"\n## 网关进程重新启动｜{_now()}\n\n")
            self._prune_old_sessions()
        except OSError as exc:
            self._disabled = True
            print(f"[session-log] cannot create {self.path}: {exc}", file=sys.stderr, flush=True)
        self._writer = threading.Thread(target=self._write_loop, name="rdk-session-log", daemon=True)
        self._writer.start()
        self.log_event("LOGGER_READY", f"path={self.path}; retained_sessions={self.max_sessions}")

    def _prune_old_sessions(self) -> None:
        files = []
        for path in self.log_dir.glob("boot_*.md"):
            try:
                if path.is_file() and not path.is_symlink():
                    files.append((path.stat().st_mtime_ns, path.name, path))
            except OSError:
                continue
        files.sort()
        for _, _, path in files[:-self.max_sessions]:
            try:
                path.unlink()
            except OSError as exc:
                print(f"[session-log] cannot remove old log {path}: {exc}", file=sys.stderr, flush=True)

    def _write_loop(self) -> None:
        stream = None
        while True:
            line = self._queue.get()
            try:
                if line is None:
                    break
                if self._disabled:
                    continue
                if stream is None:
                    try:
                        stream = self.path.open("a", encoding="utf-8", buffering=1, newline="\n")
                    except OSError as exc:
                        self._disabled = True
                        print(f"[session-log] write disabled: {exc}", file=sys.stderr, flush=True)
                        continue
                stream.write(line + "\n")
                stream.flush()
            except OSError as exc:
                self._disabled = True
                print(f"[session-log] write failed: {exc}", file=sys.stderr, flush=True)
                if stream is not None:
                    try:
                        stream.close()
                    except OSError:
                        pass
                    stream = None
            finally:
                self._queue.task_done()
        if stream is not None:
            try:
                stream.flush()
                os.fsync(stream.fileno())
                stream.close()
            except OSError:
                pass

    def log_event(self, event: str, detail: str = "", direction: str = "SYSTEM", raw_hex: str = "") -> None:
        if self._closed:
            return
        safe_detail = str(detail).replace("|", "\\|").replace("\r", " ").replace("\n", " ")
        self._queue.put(f"| {_now()} | {direction} | {event} | {safe_detail} | {raw_hex} |")

    def log_transfer(self, direction: str, data: bytes, peer: str = "", stream_key: str = "") -> None:
        if not data or self._closed:
            return
        frames = self._decode_stream(stream_key or direction, data)
        detail = f"peer={peer or '-'} bytes={len(data)}"
        if frames:
            detail += "; " + "; ".join(frames)
        self.log_event("DATA", detail, direction, data.hex(" ").upper())

    def _decode_stream(self, key: str, chunk: bytes) -> list[str]:
        decoded: list[str] = []
        with self._parse_lock:
            buf = self._buffers.setdefault(key, bytearray())
            buf.extend(chunk)
            while True:
                start = buf.find(b"\xaa\x55")
                if start < 0:
                    keep = b"\xaa" if buf.endswith(b"\xaa") else b""
                    buf.clear()
                    buf.extend(keep)
                    break
                if start:
                    del buf[:start]
                if len(buf) < 4:
                    break
                length = FRAME_LENGTHS.get(buf[2])
                if length is None:
                    del buf[:2]
                    continue
                if len(buf) < length:
                    break
                frame = bytes(buf[:length])
                if frame[-1] != 0x0D:
                    del buf[0]
                    continue
                decoded.append(_frame_summary(frame))
                del buf[:length]
            if len(buf) > 4096:
                del buf[:-4096]
        return decoded

    def forget_stream(self, key: str) -> None:
        with self._parse_lock:
            self._buffers.pop(key, None)

    def close(self) -> None:
        if self._closed:
            return
        self.log_event("LOGGER_STOP", "gateway process closing")
        self._closed = True
        self._queue.put(None)
        self._writer.join(timeout=5.0)

