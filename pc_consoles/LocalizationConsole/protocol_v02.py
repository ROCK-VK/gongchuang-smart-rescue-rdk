"""RDK X5 <-> STM32 v0.9.3 binary protocol codec.

Frame structure:
    AA 55 | TYPE | SEQ | DATA (fixed length per TYPE) | 0D

Motion signs follow v0.9.2; v0.9.3 adds State 8 control/button frames:
vx forward+, vy right+, 0x11 wz clockwise+;
field coordinates are +X right, +Y up, with 0 degrees at +X and clockwise+.

The module name is retained for compatibility with existing imports.
"""

from __future__ import annotations

import struct
from typing import Any

# Fixed frame lengths
LENGTHS = {
    # Host -> STM32
    0x10: 5,   # STOP
    0x11: 11,  # SET_VELOCITY (vx:i16, vy:i16, wz:i16)
    0x13: 8,   # SET_SERVO (id:u8, angle:i16)
    0x14: 5,   # RESET_ODOM
    0x16: 10,  # ACTION (action_id:u8, argument_mm:i32)
    0x17: 11,  # MOVE_DISTANCE (distance:u16, direction:i16, speed:u16)
    0x18: 18,  # RELOCALIZE_POSE (v0.9.1 field-pose semantics)
    0x19: 6,   # STATE8_CONTROL (operation:u8)
    # STM32 -> Host
    0x80: 18,  # ODOM (x:i32, y:i32, yaw:i32, flags:u8)
    0x81: 8,   # MOTION_STATE (state:u8, command_seq:u8, reason:u8)
    0x82: 10,  # ACTION_STATE (command_seq:u8, action_id:u8, step:u8, status:u8, reason:u8)
    0x84: 8,   # SERVO_STATE (servo_id:u8, state:u8, command_seq:u8)
    0x85: 12,  # RELOCALIZE_RESULT
    0x86: 7,   # BUTTON_EVENT (button_id:u8, event:u8)
    0x87: 9,   # STATE8_CONTROL_RESULT (command_seq, operation, status, reason)
}

MOTION_STATE_NAMES = {
    0: "IDLE (空闲)",
    1: "VELOCITY (速度行驶中)",
    2: "ACTION (动作执行中)",
    3: "ACTION_COMPLETED (动作完成)",
    4: "STOPPED (已停止)",
    5: "FAILED (运动失败)",
}

SERVO_STATE_NAMES = {
    0: "IDLE (空闲)",
    1: "RUNNING (转动中)",
    2: "COMPLETED (定时估计完成)",
    3: "FAILED (失败/未标定)",
}

MOTION_REASON_NAMES = {
    0: "正常",
    1: "收到 STOP 命令",
    2: "速度流超时断流",
    3: "动作超时",
    4: "传感器异常/无效",
    5: "控制方互斥忙",
    6: "参数超出范围",
    7: "底层执行拒绝",
    8: "串口故障",
    9: "舵机待标定",
    10: "无编码器位移停止",
    255: "其他未知原因",
}

ACTION_NAMES = {
    0: "无动作", 1: "清障", 2: "物资区避障", 3: "伤员区避障",
    4: "抓捕", 5: "推物块", 6: "回原点", 7: "大张爪/释放", 8: "爪子合拢", 9: "定距平移",
    10: "出发区1", 11: "出发区2", 12: "出发区3", 13: "出发区4",
    14: "小张爪",
}

ACTION_GRIPPER_OPEN_BIG = 7
ACTION_GRIPPER_OPEN_SMALL = 14
ACTION_STATUS_NAMES = {
    0: "空闲", 1: "执行中", 2: "完成", 3: "已取消", 4: "失败",
    5: "等待执行（最新命令优先）",
}


def build_frame(kind: int, seq: int, payload: bytes = b"") -> bytes:
    if not (0 <= seq <= 255):
        raise ValueError(f"SEQ 必须在 0~255 范围内，当前值: {seq}")
    if kind not in LENGTHS:
        raise ValueError(f"未知的消息类型: 0x{kind:02X}")
    expected_len = LENGTHS[kind]
    if len(payload) + 5 != expected_len:
        raise ValueError(f"类型 0x{kind:02X} 的负载长度不匹配: 期望 {expected_len-5} 字节，实际 {len(payload)} 字节")
    return b"\xaa\x55" + bytes((kind, seq)) + payload + b"\x0d"


def stop_frame(seq: int) -> bytes:
    """0x10: 急停/刹车."""
    return build_frame(0x10, seq)


def velocity_frame(seq: int, vx: int, vy: int, wz: int) -> bytes:
    """0x11: 车体三向速度 (vx: mm/s, vy: mm/s, wz: 0.1 deg/s)."""
    vx, vy, wz = int(vx), int(vy), int(wz)
    if not all(-32768 <= value <= 32767 for value in (vx, vy, wz)):
        raise ValueError("速度超出 int16 编码范围（-32768～32767）")
    return build_frame(0x11, seq, struct.pack("<hhh", vx, vy, wz))


def servo_frame(seq: int, servo_id: int, angle_ddeg: int) -> bytes:
    """0x13: 舵机控制 (id=1 摄像头俯仰, id=2 推料机构; angle: 0.1 deg)."""
    if servo_id != 1:
        raise ValueError("当前仅支持相机舵机 ID 1，推料机构尚未标定")
    angle_ddeg = int(angle_ddeg)
    if not 0 <= angle_ddeg <= 1800:
        raise ValueError("相机角度应为 0～180°")
    return build_frame(0x13, seq, struct.pack("<Bh", servo_id, angle_ddeg))


def reset_odom_frame(seq: int) -> bytes:
    """0x14: 里程计归零."""
    return build_frame(0x14, seq)

def relocalize_frame(seq: int, x_mm: int, y_mm: int, yaw_mdeg: int | None = None) -> bytes:
    """0x18: absolute field pose; yaw is optional and encoded in millidegrees."""
    if any(isinstance(v, bool) or not isinstance(v, int) or not 0 <= v <= 3000 for v in (x_mm, y_mm)):
        raise ValueError('场地坐标必须为 0～3000 mm 的整数')
    if yaw_mdeg is not None and (isinstance(yaw_mdeg, bool) or not isinstance(yaw_mdeg, int) or not 0 <= yaw_mdeg < 360000):
        raise ValueError('场地航向必须为 0～359999 毫度的整数')
    return build_frame(0x18, seq, struct.pack('<Biii', int(yaw_mdeg is not None), x_mm, y_mm, yaw_mdeg if yaw_mdeg is not None else 0))


STATE8_CONTROL_DISABLE = 0
STATE8_CONTROL_ARM = 1
STATE8_CONTROL_STOP = 2


def state8_control_frame(seq: int, operation: int) -> bytes:
    """0x19: enable/rearm, disable, or request a single State 8 stop."""
    if isinstance(operation, bool) or not isinstance(operation, int) or operation not in (0, 1, 2):
        raise ValueError("State 8 操作必须为 0=DISABLE、1=ARM/REARM、2=STOP_ONCE")
    return build_frame(0x19, seq, bytes((operation,)))


def move_distance_frame(seq: int, distance_mm: int, direction_ddeg: int, speed_mm_s: int) -> bytes:
    """一次性定距平移；方向是相对车头的 0.1 度，顺时针为正。"""
    values = (distance_mm, direction_ddeg, speed_mm_s)
    if any(isinstance(value, bool) or not isinstance(value, int) for value in values):
        raise ValueError('距离、方向和速度必须为整数')
    if not 1 <= distance_mm <= 10000:
        raise ValueError('距离必须为 1～10000 mm')
    if not -1800 <= direction_ddeg <= 1800:
        raise ValueError('平移方向必须为 -180～180°')
    if not 1 <= speed_mm_s <= 65535:
        raise ValueError('速度必须为 1～65535 mm/s')
    return build_frame(0x17, seq, struct.pack('<HhH', distance_mm, direction_ddeg, speed_mm_s))


def action_frame(seq: int, action_id: int, arg_mm: int = 0) -> bytes:
    """构造 v0.9.2 异步动作；定距平移使用独立的 0x17。"""
    if not isinstance(action_id, int) or isinstance(action_id, bool) or action_id not in (*range(1, 9), 10, 11, 12, 13, ACTION_GRIPPER_OPEN_SMALL):
        raise ValueError("动作编号必须为 1～8、10～14")
    if not isinstance(arg_mm, int) or isinstance(arg_mm, bool) or not -(2**31) <= arg_mm < 2**31:
        raise ValueError("动作参数必须为 int32 整数毫米")
    if action_id == 1 and not 0 <= arg_mm <= 2000:
        raise ValueError("清障距离必须为 0～2000 mm")
    if action_id in (2, 3, 6, 7, 8, 10, 11, 12, 13, ACTION_GRIPPER_OPEN_SMALL) and arg_mm != 0:
        raise ValueError("该动作的参数必须为 0")
    if action_id in (4, 5) and not 20 <= arg_mm <= 2000:
        raise ValueError("抓捕和推物块的距离必须为 20～2000 mm")
    return build_frame(0x16, seq, struct.pack('<Bi', action_id, arg_mm))


def decode_frame(raw: bytes) -> dict[str, Any]:
    if len(raw) < 5 or raw[:2] != b"\xaa\x55" or raw[-1] != 0x0D:
        raise ValueError("非法帧头或帧尾")
    kind = raw[2]
    seq = raw[3]
    if LENGTHS.get(kind) != len(raw):
        raise ValueError(f"类型 0x{kind:02X} 帧长度错误: 期望 {LENGTHS.get(kind)}, 实际 {len(raw)}")
    payload = raw[4:-1]
    if kind == 0x85:
        command_seq, status, reason, epoch = struct.unpack('<BBBI', payload)
        return {'type': kind, 'seq': seq, 'raw_hex': raw.hex().upper(), 'name': 'RELOCALIZE_RESULT', 'command_seq': command_seq,
                'status': status, 'reason': reason, 'epoch': epoch}

    if kind == 0x86:
        button_id, event = struct.unpack('<BB', payload)
        button_names = {1: 'START_RESTART', 2: 'STOP'}
        event_names = {1: 'PRESSED', 2: 'RELEASED'}
        return {'type': kind, 'seq': seq, 'raw_hex': raw.hex().upper(), 'name': 'BUTTON_EVENT',
                'button_id': button_id, 'button_name': button_names.get(button_id, f'UNKNOWN_{button_id}'),
                'event': event, 'event_name': event_names.get(event, f'UNKNOWN_{event}')}

    if kind == 0x87:
        command_seq, operation, status, reason = struct.unpack('<BBBB', payload)
        operation_names = {0: 'DISABLE', 1: 'ARM', 2: 'STOP_ONCE'}
        status_names = {0: 'REJECTED', 1: 'ARMED', 2: 'STOP_ACCEPTED', 3: 'DISABLED'}
        return {'type': kind, 'seq': seq, 'raw_hex': raw.hex().upper(), 'name': 'STATE8_CONTROL_RESULT',
                'command_seq': command_seq, 'operation': operation,
                'operation_name': operation_names.get(operation, f'UNKNOWN_{operation}'),
                'status': status, 'status_name': status_names.get(status, f'UNKNOWN_{status}'),
                'reason': reason}

    out: dict[str, Any] = {"type": kind, "seq": seq, "raw_hex": raw.hex().upper()}

    if kind == 0x17:
        distance, direction, speed = struct.unpack('<HhH', payload)
        out.update({'name': 'MOVE_DISTANCE', 'distance_mm': distance,
                    'direction_ddeg': direction, 'speed_mm_s': speed})
    elif kind == 0x80:
        x, y, yaw, flags = struct.unpack("<iiiB", payload)
        valid = bool(flags & 1)
        out.update({
            "name": "ODOM",
            "x_mm": x,
            "y_mm": y,
            "yaw_mdeg": yaw,
            "yaw_deg": yaw / 1000.0,
            "valid": valid,
            "flags": flags,
            "coordinate_frame_supported": bool(flags & 0x02),
            "field_global": bool(flags & 0x04),
        })
    elif kind == 0x81:
        state, cmd_seq, reason = struct.unpack("<BBB", payload)
        out.update({
            "name": "MOTION_STATE",
            "state": state,
            "state_text": MOTION_STATE_NAMES.get(state, f"未知({state})"),
            "command_seq": cmd_seq,
            "reason": reason,
            "reason_text": MOTION_REASON_NAMES.get(reason, f"代码({reason})"),
        })
    elif kind == 0x82:
        cmd_seq, action_id, step, status, reason = struct.unpack('<BBBBB', payload)
        out.update({
            'name': 'ACTION_STATE', 'command_seq': cmd_seq, 'action_id': action_id,
            'action_text': ACTION_NAMES.get(action_id, f'未知({action_id})'),
            'step': step, 'status': status,
            'status_text': ACTION_STATUS_NAMES.get(status, f'未知({status})'),
            'reason': reason, 'reason_text': MOTION_REASON_NAMES.get(reason, f'代码({reason})'),
        })
    elif kind == 0x84:
        servo_id, state, cmd_seq = struct.unpack("<BBB", payload)
        servo_name = "摄像头俯仰" if servo_id == 1 else ("推料机构" if servo_id == 2 else f"舵机{servo_id}")
        out.update({
            "name": "SERVO_STATE",
            "servo_id": servo_id,
            "servo_name": servo_name,
            "state": state,
            "state_text": SERVO_STATE_NAMES.get(state, f"未知({state})"),
            "command_seq": cmd_seq,
        })
    else:
        out.update({"name": f"UNKNOWN_0x{kind:02X}", "payload_hex": payload.hex()})

    return out


class FrameParser:
    """流式字节解析器，处理拆包、粘包和垃圾字节过滤."""

    def __init__(self):
        self.buffer = bytearray()
        self.error_count = 0

    def feed(self, chunk: bytes) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        for byte in chunk:
            self.buffer.append(byte)
            while self.buffer:
                if self.buffer[0] != 0xAA:
                    del self.buffer[0]
                    continue
                if len(self.buffer) < 2:
                    break
                if self.buffer[1] != 0x55:
                    del self.buffer[0]
                    continue
                if len(self.buffer) < 3:
                    break
                kind = self.buffer[2]
                expected_len = LENGTHS.get(kind)
                if expected_len is None:
                    self.error_count += 1
                    del self.buffer[0]
                    continue
                if len(self.buffer) < expected_len:
                    break
                # 检查帧尾 0x0D
                if self.buffer[expected_len - 1] != 0x0D:
                    self.error_count += 1
                    del self.buffer[0]
                    continue

                raw_frame = bytes(self.buffer[:expected_len])
                del self.buffer[:expected_len]
                try:
                    parsed = decode_frame(raw_frame)
                    results.append(parsed)
                except Exception:
                    self.error_count += 1

        return results
