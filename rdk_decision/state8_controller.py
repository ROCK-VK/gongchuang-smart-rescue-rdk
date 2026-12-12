"""RDK-local State 8 controller for the State 7 competition loop.

No chassis command is sent until STM32 acknowledges the State 8 ARM command
with a matching 0x87 response. The PC-facing API is an observer/configuration
surface; all motion decisions run in this process.
"""

from __future__ import annotations

import json
import math
import threading
import time
from collections import Counter, deque
from datetime import datetime
from pathlib import Path
from typing import Callable

try:
    from .gateway_client import GatewayClient
    from . import uart_protocol as protocol
    from .motion_geometry import DEFAULT_DIAGONAL_SPEED_MM_S
    from .center_return_flow import CenterReturnFlow, CenterReturnObservation
    from .dense_objects import (DepartureSprint, DepartureSweep, DEPARTURE_SPRINT_STOP_LABELS,
                                capture_group_profile, dense_neighbor, departure_targets)
    from .green_flow import (GreenFlow, GreenObservation, SearchLap, DEPARTURE_ALIGNMENT_PX, GROUP_ALIGNMENT_PX,
                             block_target_classes, block_target_label,
                             competition_search_mode, competition_search_after_lap,
                             HEADING_ALIGNMENT_DEADBAND_DEG, ORANGE_TURN_TOLERANCE_DEG,
                             OrangeCaptureTurn, SearchEscapeTurn, VisualPID, alignment_wz, fine_alignment_speed)
    from .green_target_lock import GreenTargetLock, _distance as target_distance, _iou as target_iou
    from .roi_check import (roi_counts, roi_detection_summary, vote_any_block_timed, vote_single_green_timed,
                            inspection_detections, inspection_violation, INSPECTION_CONFIDENCE)
    from .safe_delivery_flow import (DeliveryPIDTuning, SafeDeliveryFlow, heading_filtered_detections, safe_zone_for_heading,
                                     SQUARE_RELOCALIZE_POSES, SQUARE_RELOCALIZE_CONFIRM_S,
                                     square_relocalization_pose, square_relocalized_odom)
    from .target_safety import (filter_safe_zone_targets, safe_boxes, target_in_safe_zone,
                                valid_box, detection_capture_monotonic, orange_search_detections)
except ImportError:
    from gateway_client import GatewayClient
    import uart_protocol as protocol
    from motion_geometry import DEFAULT_DIAGONAL_SPEED_MM_S
    from center_return_flow import CenterReturnFlow, CenterReturnObservation
    from dense_objects import (DepartureSprint, DepartureSweep, DEPARTURE_SPRINT_STOP_LABELS,
                               capture_group_profile, dense_neighbor, departure_targets)
    from green_flow import (GreenFlow, GreenObservation, SearchLap, DEPARTURE_ALIGNMENT_PX, GROUP_ALIGNMENT_PX,
                            block_target_classes, block_target_label,
                             competition_search_mode, competition_search_after_lap,
                            HEADING_ALIGNMENT_DEADBAND_DEG, ORANGE_TURN_TOLERANCE_DEG,
                            OrangeCaptureTurn, SearchEscapeTurn, VisualPID, alignment_wz, fine_alignment_speed)
    from green_target_lock import GreenTargetLock, _distance as target_distance, _iou as target_iou
    from roi_check import (roi_counts, roi_detection_summary, vote_any_block_timed, vote_single_green_timed,
                           inspection_detections, inspection_violation, INSPECTION_CONFIDENCE)
    from safe_delivery_flow import (DeliveryPIDTuning, SafeDeliveryFlow, heading_filtered_detections, safe_zone_for_heading,
                                    SQUARE_RELOCALIZE_POSES, SQUARE_RELOCALIZE_CONFIRM_S,
                                    square_relocalization_pose, square_relocalized_odom)
    from target_safety import (filter_safe_zone_targets, safe_boxes, target_in_safe_zone,
                               valid_box, detection_capture_monotonic, orange_search_detections)


DEPARTURE_RELOCALIZE_POSITIONS_MM = {
    1: (1200, 1800), 2: (1800, 1800), 3: (1200, 1200), 4: (1800, 1200),
}
SCATTER_DIAGONAL_YAW = {1: 315.0, 2: 225.0, 3: 45.0, 4: 135.0}
# Midpoint from field center Y=1500 to our field baseline Y=3000 / 0.
OWN_HALF_CENTER_MM = {"SAFE_RED": (1500.0, 2250.0), "SAFE_BLUE": (1500.0, 750.0)}
DELIVERY_PUSH_RELOCALIZE_POSES = {
    ("SAFE_RED", "MATERIAL"): (1335, 2510, 90_000),
    ("SAFE_RED", "CASUALTY"): (1665, 2510, 90_000),
    ("SAFE_BLUE", "CASUALTY"): (1335, 490, 270_000),
    ("SAFE_BLUE", "MATERIAL"): (1665, 490, 270_000),
}
VISION_MAX_AGE_S = 1.0
ODOM_MAX_AGE_S = 0.5
CONTROL_ACK_TIMEOUT_S = 2.0
CONTROL_IDLE_TIMEOUT_S = 5.0
GRAB_DISTANCE_MULTIPLIER = 1.1
ORANGE_GRAB_DISTANCE_MULTIPLIER = 1.6
DENSE_SCATTER_DISTANCE_MULTIPLIER = 1.3
GRAB_RECOVERY_REVERSE_MM = 200
DEPARTURE_CAMERA_DDEG = 1800
BOOT_CAMERA_DDEG = 1800
BOOT_CAMERA_RETRY_S = 0.50
BOOT_CAMERA_MAX_ATTEMPTS = 6
DEPARTURE_CAMERA_SETTLE_S = .30
VISION_LOSS_HOLD_S = .5
CAMERA_UP_SETTLE_S = .25
DELIVERY_RELEASE_STOP_MIN_S = .050
RELOCALIZE_ACK_RETRY_MAX = 5


class State8Controller:
    """Headless, 20 Hz State 7 orchestration using local YOLO and 8768 gateway."""

    def __init__(self, detections_provider: Callable[[], dict],
                 gateway_host: str = "127.0.0.1", gateway_port: int = 8768,
                 logs_dir: str | Path = "/userdata/rescue_app/logs",
                 configure_delivery_lab: Callable[[dict], float] | None = None):
        self._detections_provider = detections_provider
        self._configure_delivery_lab = configure_delivery_lab
        self._gateway = GatewayClient(gateway_host, gateway_port, timeout=0.05)
        self._logs_dir = Path(logs_dir)
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._io_thread: threading.Thread | None = None
        self._control_thread: threading.Thread | None = None
        self._connected = False
        self._next_connect = 0.0
        self._config: dict | None = None
        self._state = "DISABLED"
        self._stage = "等待配置和STM32协议确认"
        self._message = "仅观察模式；状态8尚未启用"
        self._sub_state_id = 0
        self._seq = 0
        self._odom: dict | None = None
        self._odom_at = 0.0
        self._motion: dict | None = None
        self._motion_at = 0.0
        self._reset_candidate_at: float | None = None
        self._last_action: dict | None = None
        self._last_relocalize: dict | None = None
        self._last_control: dict | None = None
        self._pending: dict | None = None
        self._completion: tuple[bool, str, dict] | None = None
        self._protocol_armed_confirmed = False
        # Only hold the PC motion lock while an ARM handshake is pending or a
        # matching ARM ACK has granted RDK ownership. A timed-out legacy
        # STOP must not permanently disable the PC controls.
        self._local_control_claimed = False
        self._camera_angle_ddeg: int | None = None
        self._camera_last_sent = 0.0
        self._boot_camera_pending = True
        self._boot_camera_seq = None
        self._boot_camera_attempts = 0
        self._boot_camera_next_at = 0.0
        self._departure_camera_ready_at = 0.0
        self._departure_needs_start_anchor = False
        self._last_stop_sent = True
        self._recent_velocity_seqs = deque(maxlen=8)
        self._flow: GreenFlow | None = None
        self._tracker = GreenTargetLock()
        self._target_mode = "GREEN"
        self._search_started = False
        self._completed_deliveries = 0
        self._target_class: str | None = None
        self._target_box: list[float] | None = None
        self._green_samples: list[float] = []
        self._green_sample_seq = None
        self._green_model_key = None
        self._scatter_hold_until = 0.0
        self._dense_votes: list[tuple[bool, int, tuple]] = []
        self._grab_distance: int | None = None
        self._scatter_distance: int | None = None
        self._capture_was_dense = False
        self._retry_scatter_class: str | None = None
        self._open_action = protocol.ACTION_GRIPPER_OPEN_SMALL
        self._held_item_class: str | None = None
        self._held_green_count = 0
        self._inspection_frames: list[tuple[int, int, int, int]] = []
        self._inspection_last_seq = None
        self._inspection_vote_start = 0.0
        self._inspection_result = None
        self._camera_seq = None
        self._camera_feedback = None
        self._deadline = 0.0
        self._stage_started = 0.0
        self._group_candidate = None
        self._group_last_seq = None
        self._group_miss_count = 0
        self._group_member_count = 0
        self._group_aim_pid = VisualPID(1.5, 0.25, 0.09)
        self._departure_sweep = DepartureSweep()
        self._departure_sprint = None
        self._group_missing_since = None
        self._group_box = None
        self._search_lap = SearchLap()
        self._resume_mode: str | None = None
        self._center_flow: CenterReturnFlow | None = None
        self._center_relocalize_stop_sent = False
        self._delivery_flow: SafeDeliveryFlow | None = None
        self._last_fault: dict | None = None
        self._delivery_stop_at = 0.0
        self._delivery_release_stop_at = None
        self._delivery_square_log_at = 0.0
        self._delivery_push_pose = None
        self._packed_request = None
        self._packed_wait_for_motion_after = 0.0
        self._packed_retry_at = 0.0
        self._packed_busy_retries = 0
        self._stop_seq = None
        self._last_detection: dict = {}
        self._last_detection_seq = None
        self._last_vision_at = 0.0
        self._vision_target = None
        self._last_tick_state = None
        self._button_edges: dict[int, float] = {}
        self._last_control_timeout_check = 0.0

    def start(self) -> None:
        if self._io_thread and self._io_thread.is_alive():
            return
        self._stop.clear()
        self._io_thread = threading.Thread(target=self._io_loop, name="state8-gateway", daemon=True)
        self._control_thread = threading.Thread(target=self._control_loop, name="state8-control", daemon=True)
        self._io_thread.start()
        self._control_thread.start()
        self._log("service_start", gateway=f"{self._gateway.host}:{self._gateway.port}")

    def close(self) -> None:
        self._stop.set()
        self._gateway.close()
        for thread in (self._io_thread, self._control_thread):
            if thread and thread.is_alive() and thread is not threading.current_thread():
                thread.join(timeout=0.5)

    def configure(self, data: dict) -> dict:
        config = self._validate_config(data)
        with self._lock:
            if getattr(self, '_model_selection_reserved', False):
                raise ValueError('模型正在切换，完成后再同步参数')
            if self._state in ("ARMING", "RUNNING", "STOPPING"):
                raise ValueError("State 8 正在启动或运行，停车后才能更新配置")
            if self._configure_delivery_lab is not None:
                self._configure_delivery_lab(config["lab_ranges"])
            self._clear_flow_locked()
            self._config = config
            self._departure_needs_start_anchor = False
            self._target_mode = "GREEN"
            self._search_started = False
            self._completed_deliveries = 0
            self._state = "CONFIGURED"
            self._stage = "配置已同步；趟次已清零"
            self._message = "下次启动将从出发和撞散开始"
            self._log("configure", zone=config["start_zone"],
                      pose=config["start_pose"], models=len(config["distance_models"]),
                      delivery=config["delivery"], inspection=config["inspection"],
                      allow_black_blocks=config["allow_black_blocks"],
                      material_only_after_first=config["material_only_after_first"])
            return self._status_locked()

    @staticmethod
    def _validate_config(data: dict) -> dict:
        if not isinstance(data, dict):
            raise ValueError("配置必须是 JSON 对象")
        zone = int(data.get("start_zone", 0))
        if zone not in (1, 2, 3, 4):
            raise ValueError("出发区必须是1～4")
        pose = data.get("start_pose")
        if not isinstance(pose, dict):
            raise ValueError("缺少已由0x85确认的起点位姿")
        x, y = int(pose.get("x_mm", -1)), int(pose.get("y_mm", -1))
        yaw = float(pose.get("yaw_deg", -1)) % 360.0
        if not (0 <= x <= 3000 and 0 <= y <= 3000 and math.isfinite(yaw)):
            raise ValueError("起点位姿超出场地范围")
        speeds = data.get("speeds", {})
        forward = int(speeds.get("forward_mm_s", 0))
        lateral = int(speeds.get("lateral_mm_s", 0))
        diagonal = int(speeds.get("diagonal_mm_s", DEFAULT_DIAGONAL_SPEED_MM_S))
        angular = int(speeds.get("angular_ddeg_s", 0))
        if min(forward, lateral, diagonal, angular) <= 0:
            raise ValueError("前后、平移、斜移和旋转速度都必须大于0")
        if diagonal > 32767:
            raise ValueError("斜移速度超出允许范围")
        push_speed = speeds.get("push_speed_mm_s", SafeDeliveryFlow.PUSH_SPEED_MM_S)
        if type(push_speed) is not int or not 1 <= push_speed <= SafeDeliveryFlow.MAX_PUSH_SPEED_MM_S:
            raise ValueError("最终推进速度必须为允许范围内的正整数（mm/s）")
        models = data.get("distance_models", {})
        if not isinstance(models, dict):
            raise ValueError("测距标定配置格式错误")
        delivery = data.get("delivery", {})
        target_zone = delivery.get("target_zone")
        if target_zone is None:
            target_zone = "SAFE_RED" if zone in (1, 2) else "SAFE_BLUE"
        if target_zone not in ("SAFE_RED", "SAFE_BLUE"):
            raise ValueError("送区目标必须为SAFE_RED或SAFE_BLUE")
        alignment_mode = delivery.get("alignment_mode", "FUSED")
        if alignment_mode not in ("PURPLE_EDGE", "MIDDLE_BLACK", "FUSED"):
            alignment_mode = "FUSED"
        clean_models = {}
        for key, raw_points in models.items():
            if not isinstance(key, str) or not isinstance(raw_points, list):
                continue
            points = []
            for point in raw_points:
                if isinstance(point, (list, tuple)) and len(point) == 2:
                    try:
                        bottom, distance = float(point[0]), float(point[1])
                    except (TypeError, ValueError):
                        continue
                    if math.isfinite(bottom) and math.isfinite(distance) and distance > 0:
                        points.append((bottom, distance))
            points.sort()
            if len(points) >= 3 and all(a[1] > b[1] for a, b in zip(points, points[1:])):
                clean_models[key] = points
        return {
            "start_zone": zone, "start_pose": {"x_mm": x, "y_mm": y, "yaw_deg": yaw},
            "speeds": {"forward_mm_s": forward, "lateral_mm_s": lateral,
                       "diagonal_mm_s": diagonal, "angular_ddeg_s": angular,
                       "push_speed_mm_s": push_speed},
            "camera": {
                "block_ddeg": int(data.get("camera", {}).get("block_ddeg", 1500)),
                "down_ddeg": int(data.get("camera", {}).get("down_ddeg", 1580)),
                "up_ddeg": int(data.get("camera", {}).get("up_ddeg", 1120)),
            },
            "inspection": {
                "settle_s": max(0.0, min(5.0, float(data.get("inspection", {}).get("settle_s", .2)))),
                "vote_s": max(.05, min(5.0, float(data.get("inspection", {}).get("vote_s", .2)))),
            },
            "delivery": {
                "target_zone": target_zone,
                "alignment_mode": alignment_mode,
                "correction_enabled": bool(delivery.get("correction_enabled", True)),
                "parallel_square": delivery.get("parallel_square") is True,
                "lateral_shift_mm": dict(SafeDeliveryFlow.LATERAL_SHIFT_MM),
            },
            "lab_ranges": State8Controller._normalize_lab_ranges(data.get("lab_ranges", {})),
            "distance_models": clean_models,
            "allow_black_blocks": data.get("allow_black_blocks") is True,
            "material_only_after_first": data.get("material_only_after_first") is True,
            "vision_pid_enabled": data.get("vision_pid_enabled") is True,
        }

    @staticmethod
    def _normalize_lab_ranges(value: dict) -> dict:
        defaults = {
            "purple": {"l": [20, 250], "a": [138, 225], "b": [95, 205]},
            "black": {"l": [0, 92], "a": [88, 178], "b": [72, 188]},
        }
        result = {}
        for color, channels in defaults.items():
            source = value.get(color, {}) if isinstance(value, dict) else {}
            normalized = {}
            for channel, fallback in channels.items():
                pair = source.get(channel, fallback) if isinstance(source, dict) else fallback
                try:
                    low, high = int(pair[0]), int(pair[1])
                except (TypeError, ValueError, IndexError):
                    low, high = fallback
                low = max(0, min(255, low))
                high = max(low, min(255, high))
                normalized[channel] = [low, high]
            result[color] = normalized
        return result

    def request_start(self, source: str = "pc") -> dict:
        with self._lock:
            if getattr(self, '_model_selection_reserved', False) or not getattr(self, '_model_ready_provider', lambda: True)():
                raise ValueError('当前模型不支持当前抓块流程或正在切换，请先选择支持抓块的比赛模型')
            if self._config is None:
                raise ValueError("先在PC同步出发点和航向，等待匹配的0x85成功回执")
            if not self._connected:
                raise ValueError("RDK尚未连接8768 STM32网关")
            if self._state in ("RUNNING", "ARMING", "STOPPING"):
                raise ValueError(f"状态8当前为 {self._state}，不能重复启动")
            now = time.monotonic()
            self._request_arm_locked(now, now + CONTROL_IDLE_TIMEOUT_S)
            self._log("arm_requested", source=source, seq=self._pending["seq"])
            return self._status_locked()

    def request_stop(self, source: str = "pc") -> dict:
        with self._lock:
            if not self._connected:
                self._state = "STOPPED"
                self._stage = "网关断开；STM32端实体急停仍可独立停车"
                self._message = "未连接网关，无法确认停车请求"
                self._clear_flow_locked()
                return self._status_locked()
            self._request_stop_locked("stop", source)
            return self._status_locked()

    def request_disable(self) -> dict:
        with self._lock:
            if not self._connected:
                raise ValueError("RDK尚未连接网关")
            if self._state in ("RUNNING", "ARMING", "STOPPING", "ERROR") and self._local_control_claimed:
                self._request_stop_locked("disable", "PC退出本地接管")
            else:
                self._clear_flow_locked()
                now = time.monotonic()
                self._wait_control_idle_locked("disable", now, now + CONTROL_IDLE_TIMEOUT_S)
            return self._status_locked()

    def _send_control_locked(self, operation: int, purpose: str, now: float, deadline: float) -> int:
        seq = self._gateway.state8_control(operation)
        self._pending = {"kind": "control", "operation": operation, "purpose": purpose,
                         "seq": seq, "started": now, "deadline": deadline}
        return seq

    def _request_arm_locked(self, now: float, deadline: float) -> int:
        if getattr(self, '_model_selection_reserved', False) or not getattr(self, '_model_ready_provider', lambda: True)():
            raise ValueError('当前模型不支持当前抓块流程或正在切换，请先选择支持抓块的比赛模型')
        material_only = self._config.get("material_only_after_first", False)
        required_models = ("GREEN:横放",)
        if not material_only:
            required_models += ("ORANGE:横放", "ORANGE:竖放")
        if self._config.get("allow_black_blocks", False) or material_only:
            required_models += ("BLACK:横放",)
        missing_models = [key for key in required_models if key not in self._config["distance_models"]]
        if missing_models:
            raise ValueError("缺少单目距离标定：" + "、".join(missing_models))
        if self._configure_delivery_lab is not None:
            try:
                configured_at = self._configure_delivery_lab(self._config["lab_ranges"])
            except OSError as exc:
                raise OSError(f"启动前恢复送区 LAB 配置失败：{exc}") from exc
            self._log("delivery_lab_enabled_for_arm", configured_at=configured_at)
        seq = self._send_control_locked(protocol.STATE8_CONTROL_ARM, "start", now, deadline)
        self._state = "ARMING"
        self._local_control_claimed = True
        self._stage = "等待匹配的0x87 ARMED回执"
        self._message = "收到ARM确认后启动RDK流程"
        return seq

    def _request_stop_locked(self, next_step: str, source: str) -> None:
        self._clear_flow_locked()
        now = time.monotonic()
        try:
            seq = self._send_control_locked(protocol.STATE8_CONTROL_STOP, next_step, now,
                                            now + CONTROL_IDLE_TIMEOUT_S)
        except (OSError, ConnectionError, RuntimeError) as exc:
            self._try_legacy_stop_locked()
            self._control_failed_locked(f"停车帧发送失败：{exc}")
            return
        self._state = "STOPPING"
        self._stage = "已请求单次停车；等待0x87 STOP_ACCEPTED"
        self._message = f"停车请求来自{source}"
        self._log("stop_requested", source=source, seq=seq, next_step=next_step)

    def _wait_control_idle_locked(self, purpose: str, after: float, deadline: float,
                                  retry_at: float = 0.0) -> None:
        self._pending = {"kind": "control_idle", "purpose": purpose, "after": after,
                         "deadline": deadline, "retry_at": retry_at}
        self._state = "ARMING" if purpose == "start" else "STOPPING"
        self._stage = "等待新鲜0x81空闲反馈"
        self._message = {"start": "底盘空闲后发ARM", "disable": "底盘空闲后发DISABLE",
                         "stop": "确认底盘空闲后结束停车步骤"}[purpose]

    def _try_legacy_stop_locked(self) -> None:
        if self._connected:
            try:
                self._gateway.stop()
            except (OSError, ConnectionError, RuntimeError) as exc:
                self._log("fallback_stop_failed", error=str(exc))

    def _control_failed_locked(self, message: str, state: str = "ERROR") -> None:
        self._clear_flow_locked()
        self._local_control_claimed = self._protocol_armed_confirmed
        self._state = state
        self._stage = "状态8控制未完成"
        self._message = message
        self._record_fault_locked(message, "已停止")

    def status(self) -> dict:
        with self._lock:
            return self._status_locked()

    def vision_preview_detections(self, data: dict) -> dict:
        if data.get("status") != "running":
            return data
        with self._lock:
            odom = self._fresh_odom(time.monotonic())
            if odom is None or not odom.get("flags", 0) & 4:
                return data
            zone = safe_zone_for_heading(float(odom["yaw_deg"]))
        return dict(data, detections=heading_filtered_detections(data, zone), safe_heading_zone=zone,
                    delivery_safe_detections=[item for item in data.get("delivery_safe_detections", [])
                                              if isinstance(item, dict) and item.get("class_name") == zone])

    def _status_locked(self) -> dict:
        now = time.monotonic()
        odom_age = (max(0.0, now - self._odom_at) if self._odom else None)
        vision_target = None
        if (self._state == "RUNNING" and self._vision_target is not None
                and self._vision_fresh(now, self._last_detection)):
            age_ms = (now - float(self._last_detection["updated_monotonic"])) * 1000.0
            vision_target = dict(self._vision_target, age_ms=round(age_ms, 1))
        return {
            "state": self._state, "stage": self._stage, "message": self._message,
            "last_fault": self._last_fault,
            "state_id": 8 if self._state not in ("DISABLED", "CONFIGURED") else 0,
            "sub_state_id": self._sub_state_id,
            "connected": self._connected, "configured": self._config is not None,
            "protocol_confirmed": self._protocol_armed_confirmed,
            "local_control_active": self._local_control_claimed,
            "start_zone": self._config.get("start_zone") if self._config else None,
            "allow_black_blocks": self._config.get("allow_black_blocks", False) if self._config else None,
            "material_only_after_first": self._config.get("material_only_after_first", False) if self._config else None,
            "speeds": dict(self._config["speeds"]) if self._config else None,
            "push_speed_mm_s": (self._config["speeds"]["push_speed_mm_s"]
                                if self._config else None),
            "delivery_zone": self._configured_delivery_zone_locked() if self._config else None,
            "completed_deliveries": self._completed_deliveries if self._config else 0,
            "resume_search_mode": self._target_mode if self._config and self._search_started else None,
            "odom": dict(self._odom) if self._odom else None,
            "odom_age_ms": None if odom_age is None else round(odom_age * 1000.0, 1),
            "heading_deg": None if self._odom is None else self._odom.get("yaw_deg"),
            "vision_sequence": self._last_detection_seq,
            "vision_age_ms": (round((now - self._last_vision_at) * 1000.0, 1)
                              if self._last_vision_at else None),
            "vision_target": vision_target,
            "delivery_alignment_mode": self._config["delivery"]["alignment_mode"] if self._config else None,
            "vision_pid_enabled": bool(self._config and self._config.get("vision_pid_enabled")),
            "parallel_square": bool(self._config and self._config["delivery"].get("parallel_square")),
            "updated_monotonic": now,
        }

    def _set_vision_target_locked(self, data: dict, class_name: str, box) -> None:
        sequence = data.get("inference_sequence")
        if sequence is None or not class_name or not isinstance(box, (list, tuple)) or len(box) != 4:
            return
        width, height = self._dimensions(data)
        try:
            values = [float(value) / size for value, size in zip(box, (width, height, width, height))]
        except (TypeError, ValueError, OverflowError):
            return
        if not all(math.isfinite(value) for value in values):
            return
        x1, y1, x2, y2 = [max(0.0, min(value, 1.0)) for value in values]
        if x1 < x2 and y1 < y2:
            self._vision_target = {
                "class_name": class_name, "box": [x1, y1, x2, y2], "sequence": sequence,
            }

    def _log(self, event: str, **fields) -> None:
        try:
            self._logs_dir.mkdir(parents=True, exist_ok=True)
            path = self._logs_dir / f"state8_{datetime.now().strftime('%Y%m%d')}.jsonl"
            record = {"time": datetime.now().astimezone().isoformat(timespec="milliseconds"),
                      "event": event, **fields}
            with path.open("a", encoding="utf-8") as file:
                file.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
        except OSError:
            pass

    def _io_loop(self) -> None:
        while not self._stop.is_set():
            if not self._connected:
                now = time.monotonic()
                if now < self._next_connect:
                    self._stop.wait(min(.2, self._next_connect - now))
                    continue
                try:
                    self._gateway.connect()
                    with self._lock:
                        self._connected = True
                        self._message = "已连接STM32网关；等待按钮事件或PC配置"
                    self._log("gateway_connected")
                except (OSError, ConnectionError, RuntimeError) as exc:
                    with self._lock:
                        self._connected = False
                        self._message = f"等待STM32网关：{exc}"
                    self._next_connect = now + 1.0
                    continue
            try:
                for frame in self._gateway.receive():
                    self._handle_frame(frame)
            except (OSError, ConnectionError, RuntimeError) as exc:
                self._gateway.close()
                with self._lock:
                    self._connected = False
                    self._motion_at = self._odom_at = 0.0
                    if self._state == "RUNNING":
                        self._fail_locked(f"STM32网关连接断开：{exc}")
                    elif self._state == "ARMING":
                        self._control_failed_locked(f"启动时STM32网关连接断开：{exc}")
                self._next_connect = time.monotonic() + 1.0
                self._log("gateway_disconnected", error=str(exc))

    def _control_loop(self) -> None:
        next_tick = time.monotonic()
        while not self._stop.is_set():
            now = time.monotonic()
            if now < next_tick:
                self._stop.wait(next_tick - now)
                continue
            next_tick = now + .05
            try:
                self._tick(now)
            except Exception as exc:
                with self._lock:
                    if self._state == "RUNNING":
                        self._fail_locked(f"本地控制异常：{type(exc).__name__}: {exc}")
                self._log("controller_exception", error=repr(exc))

    def _handle_frame(self, frame: dict) -> None:
        kind = frame.get("type")
        if kind == 0x80:
            with self._lock:
                old_flags = (self._odom or {}).get("flags", 0)
                flags = frame.get("flags", 0)
                if old_flags & 4 and flags & 2 and not flags & 4:
                    self._reset_candidate_at = time.monotonic()
                self._odom = frame
                self._odom_at = time.monotonic()
            return
        if kind == 0x81:
            with self._lock:
                self._motion = frame
                self._motion_at = time.monotonic()
                if (self._state == "RUNNING" and frame.get("reason") == 1 and frame.get("state") == 4
                        and frame.get("command_seq") != getattr(self, "_last_planned_stop_seq", None)):
                    self._clear_flow_locked()
                    self._state, self._stage = "STOPPED", "外部停车"
                    self._message = "检测到底盘外部停车，自动流程已退出"
                    return
                if (self._state == "RUNNING" and frame.get("state") == 5
                        and frame.get("reason") not in (2, 5)
                        and frame.get("command_seq") in self._recent_velocity_seqs):
                    reason = frame.get("reason_text", frame.get("reason"))
                    self._log("velocity_failed", stage=self._stage,
                              delivery_phase=self._delivery_flow.phase if self._delivery_flow else None,
                              feedback=frame, odom=self._odom, detection_sequence=self._last_detection_seq)
                    message = f"底盘报告速度动作失败：{reason}"
                    if frame.get("reason") in (3, 10):
                        if (self._retry_held_delivery_locked(self._motion_at, message)
                                or self._retry_search_locked(self._motion_at, message)):
                            return
                    self._fail_locked(message)
            return
        if kind == 0x82:
            with self._lock:
                now = time.monotonic()
                if self._reset_candidate_at is not None:
                    motion = self._motion or {}
                    if (now - self._reset_candidate_at <= .35
                            and self._motion_at >= self._reset_candidate_at
                            and all(motion.get(key) == 0 for key in ("state", "command_seq", "reason"))
                            and all(frame.get(key) == 0 for key in ("command_seq", "action_id", "status", "reason"))):
                        self._reset_candidate_at = None
                        self._handle_mcu_restart_locked(now)
                        return
                    if now - self._reset_candidate_at > .35:
                        self._reset_candidate_at = None
                expected = self._pending
                if expected and expected.get("kind") in ("action", "move") and \
                        frame.get("command_seq") == expected.get("seq") and \
                        frame.get("action_id") == expected.get("action_id"):
                    status = int(frame.get("status", -1))
                    if status == 4 and frame.get("step") == 0 and frame.get("reason") == 5:
                        self._pending = None
                        if expected["next_stage"] == "BLOCK_DENSE_MOVE_DONE":
                            self._stage = "BLOCK_MEASURE"
                            self._green_samples.clear()
                            self._green_sample_seq = self._last_detection_seq
                            self._dense_votes.clear()
                            self._scatter_hold_until = 0.0
                            self._message = "打散暂忙未执行，等待新帧重新测距和判密"
                        else:
                            self._packed_request = expected
                        self._packed_wait_for_motion_after = now
                        self._packed_busy_retries += 1
                        self._packed_retry_at = self._packed_wait_for_motion_after + min(1.0, .25 * self._packed_busy_retries)
                        self._log("command_busy", command_seq=expected["seq"], action_id=expected["action_id"])
                    elif status == 2:
                        self._packed_busy_retries = 0
                        self._completion = (True, expected["next_stage"], frame)
                        self._pending = None
                    elif status in (3, 4):
                        self._completion = (False, expected["next_stage"], frame)
                        self._pending = None
            return
        if kind == 0x84:
            with self._lock:
                if frame.get("servo_id") == 1:
                    if frame.get("command_seq") == self._camera_seq:
                        self._camera_feedback = frame.get("state")
                    if (self._boot_camera_pending and self._boot_camera_seq is not None
                            and frame.get("command_seq") == self._boot_camera_seq
                            and frame.get("state") in (1, 2)):
                        self._boot_camera_pending = False
                        self._log("boot_camera_acknowledged", angle_ddeg=BOOT_CAMERA_DDEG,
                                  seq=self._boot_camera_seq, state=frame.get("state"))
            return
        if kind == 0x85:
            with self._lock:
                expected = self._pending
                if expected and expected.get("kind") == "relocalize" and \
                        frame.get("command_seq") == expected.get("seq"):
                    if int(frame.get("status", 1)) == 0:
                        self._completion = (True, expected["next_stage"], frame)
                    else:
                        self._completion = (False, expected["next_stage"], frame)
                    self._pending = None
                self._last_relocalize = frame
            return
        if kind == 0x87:
            with self._lock:
                self._handle_control_ack_locked(frame)
            return
        if kind == 0x86 and int(frame.get("event", 0)) == 1:
            button = int(frame.get("button_id", 0))
            now = time.monotonic()
            with self._lock:
                previous = self._button_edges.get(button, 0.0)
                if now - previous < .25:
                    return
                self._button_edges[button] = now
                self._log("button_pressed", button=button, seq=frame.get("seq"))
                if button == 1:
                    self._physical_start_restart_locked()
                elif button == 2 and (self._local_control_claimed or self._state == "CONFIGURED"):
                    # Key 2 has already initiated braking and claw retract on STM32.
                    if self._local_control_claimed:
                        self._clear_flow_locked()
                        self._wait_control_idle_locked("stop", now, now + CONTROL_IDLE_TIMEOUT_S)
                    self._set_camera_locked(DEPARTURE_CAMERA_DDEG, now)
                    self._log("camera_reset", source="STM32实体键2", angle_ddeg=DEPARTURE_CAMERA_DDEG)

    def _handle_mcu_restart_locked(self, now: float) -> None:
        if not self._local_control_claimed and self._config is None:
            return
        self._clear_flow_locked()
        self._departure_needs_start_anchor = self._config is not None
        self._protocol_armed_confirmed = False
        self._local_control_claimed = False
        self._state = "DISABLED"
        self._stage = "检测到STM32重启"
        self._message = (
            "场地定位已清除；把车放回已同步的出发区和航向，再点一键启动或按实体启动键"
            if self._departure_needs_start_anchor else "场地定位已清除；请重新同步车端位姿"
        )
        self._set_camera_locked(DEPARTURE_CAMERA_DDEG, now)
        self._log("mcu_restart_detected", angle_ddeg=DEPARTURE_CAMERA_DDEG,
                  need_start_anchor=self._departure_needs_start_anchor)

    def _handle_control_ack_locked(self, frame: dict) -> None:
        expected = self._pending
        if (not expected or expected["kind"] != "control"
                or frame.get("command_seq") != expected["seq"]
                or frame.get("operation") != expected["operation"]):
            return
        self._pending = None
        operation, purpose = expected["operation"], expected["purpose"]
        status = frame.get("status")
        now = time.monotonic()
        if operation == protocol.STATE8_CONTROL_STOP and status == 2:
            # STOP_ONCE does not put its command sequence in 0x81. Wait for an
            # IDLE report newer than this matching acknowledgement instead.
            self._wait_control_idle_locked(purpose, now, expected["deadline"])
            self._log("stop_accepted", seq=expected["seq"], next_step=purpose)
        elif operation == protocol.STATE8_CONTROL_ARM and status == 1:
            self._protocol_armed_confirmed = True
            self._local_control_claimed = True
            self._state = "RUNNING"
            self._begin_flow_locked()
            self._log("armed", seq=expected["seq"])
        elif operation == protocol.STATE8_CONTROL_DISABLE and status == 3:
            self._protocol_armed_confirmed = False
            self._local_control_claimed = False
            self._state = "DISABLED"
            self._stage = "本地接管已关闭"
            self._message = "已收到匹配的0x87 DISABLED回执，PC控制可恢复"
            self._log("disabled", seq=expected["seq"])
        elif operation != protocol.STATE8_CONTROL_STOP and status == 0 and frame.get("reason") == 1:
            self._wait_control_idle_locked(purpose, now, expected["deadline"], retry_at=now + .15)
            self._log("control_busy", response=frame)
        else:
            if operation == protocol.STATE8_CONTROL_STOP:
                self._try_legacy_stop_locked()
            self._control_failed_locked(f"STM32未接受状态8控制：0x87 status={status} reason={frame.get('reason')}")
            self._log("control_rejected", response=frame)

    def _physical_start_restart_locked(self) -> None:
        try:
            if self._state in ("RUNNING", "ARMING", "STOPPING") and self._local_control_claimed:
                self._request_stop_locked("start", "STM32实体键3")
            else:
                self.request_start("STM32实体键3")
        except (ValueError, OSError, ConnectionError, RuntimeError) as exc:
            self._message = f"实体START未启动：{exc}"
            self._log("button_start_unavailable", error=str(exc))

    def _tick_control_locked(self, now: float) -> None:
        pending = self._pending
        if not pending:
            return
        if pending["kind"] == "control":
            if now < min(pending["started"] + CONTROL_ACK_TIMEOUT_S, pending["deadline"]):
                return
            operation = pending["operation"]
            if operation == protocol.STATE8_CONTROL_STOP:
                self._try_legacy_stop_locked()
            state = "ERROR" if self._protocol_armed_confirmed else "UNSUPPORTED"
            self._control_failed_locked(f"未收到匹配的0x87回执（操作 {operation}）", state)
            self._log("control_ack_timeout", operation=operation, seq=pending["seq"])
        elif pending["kind"] == "control_idle":
            if now >= pending["deadline"]:
                self._control_failed_locked("等待底盘空闲超时，请检查STM32的0x81状态")
                self._log("control_idle_timeout", purpose=pending["purpose"])
                return
            if (not self._connected or self._motion is None or self._motion_at <= pending["after"]
                    or now - self._motion_at > .5 or self._motion.get("state") not in (0, 3)
                    or now < pending["retry_at"]):
                return
            purpose = pending["purpose"]
            try:
                if purpose == "start":
                    seq = self._request_arm_locked(now, pending["deadline"])
                    self._log("arm_requested_after_idle", seq=seq)
                elif purpose == "disable":
                    seq = self._send_control_locked(protocol.STATE8_CONTROL_DISABLE, "disable", now, pending["deadline"])
                    self._stage = "等待匹配的0x87 DISABLED回执"
                    self._log("disable_requested_after_idle", seq=seq)
                else:
                    self._pending = None
                    self._state = "STOPPED"
                    self._stage = "底盘已确认空闲"
                    self._message = "流程已停止，可重新启动或退出本地接管"
                    self._log("stop_confirmed_idle")
            except (ValueError, OSError, ConnectionError, RuntimeError) as exc:
                self._control_failed_locked(f"状态8控制帧发送失败：{exc}")
                self._log("control_send_failed", purpose=purpose, error=str(exc))

    def _tick(self, now: float) -> None:
        try:
            detections = self._detections_provider() or {}
        except Exception:
            detections = {}
        if not isinstance(detections, dict):
            detections = {}
        with self._lock:
            self._last_detection = detections
            self._vision_target = None
            sequence = detections.get("inference_sequence")
            if sequence is not None and sequence != self._last_detection_seq:
                self._last_detection_seq = sequence
                self._last_vision_at = now
            self._tick_control_locked(now)
            if self._state != "RUNNING":
                self._tick_boot_camera_locked(now)
                return
            if getattr(self, "_fault_checkpoint", None) is not None:
                self._tick_checkpoint_return_locked(now)
                return
            if self._pending is not None:
                pending = self._pending
                if pending["kind"] in ("move", "action") and now - pending["started"] >= 15.0:
                    self._fail_locked("未收到匹配的底盘动作完成回执", interrupted=pending["next_stage"])
                    return
                if pending["kind"] == "relocalize" and "frame" in pending:
                    next_stage = pending["next_stage"]
                    timeout = 2.0 if next_stage.startswith("S1_") else 1.5
                    if now - pending["started"] >= timeout:
                        if pending["attempts"] < RELOCALIZE_ACK_RETRY_MAX:
                            self._gateway.send_raw(pending["frame"])
                            pending["started"] = now
                            pending["attempts"] += 1
                            self._log("relocalize_retry", seq=pending["seq"], attempt=pending["attempts"])
                        elif next_stage == "DELIVERY_SQUARE_RELOCALIZED":
                            # Stop was already confirmed before sending 0x18. A fresh
                            # anchored 0x80 (old or new field coordinates) can navigate back.
                            self._pending = None
                            self._square_fault_locked(now, "方正后重定位未收到匹配回执")
                            return
                        else:
                            self._fail_locked("未收到匹配的重定位回执", interrupted=next_stage)
                            return
                flow = self._delivery_flow
                if (flow is not None and flow.phase in ("RELEASE", "RELEASE_AFTER_PUSH")
                        and self._vision_fresh(now, detections)):
                    self._delivery_observation_locked(now, detections)
                if self._camera_angle_ddeg is not None and now - self._camera_last_sent >= .2:
                    self._send_camera_locked(now)
                return
            if self._completion is not None:
                success, next_stage, feedback = self._completion
                self._completion = None
                if not success:
                    if next_stage in ("S1_DEPARTURE_SEND", "S1_RESUME_SEARCH"):
                        self._log("departure_relocalize_rejected", next_stage=next_stage, feedback=feedback)
                        label = "起点" if next_stage == "S1_DEPARTURE_SEND" else "离场"
                        self._fail_locked(f"STM32拒绝{label}重定位，停车等待重新启动，趟次已保留")
                        return
                    if next_stage == "DELIVERY_SQUARE_RELOCALIZED":
                        self._log("delivery_square_relocalize_rejected", feedback=feedback)
                        self._square_fault_locked(now, f"STM32 拒绝方正后重定位：原因 {feedback.get('reason')}")
                        return
                    if next_stage == "DELIVERY_AFTER_RELOCALIZE":
                        self._stage = next_stage
                        self._log("delivery_relocalize_rejected", feedback=feedback)
                        self._fail_locked(f"STM32拒绝推送停车点重定位：原因 {feedback.get('reason')}")
                        return
                    if next_stage == "S1_CLOSE_SEND":
                        self._stage = next_stage
                        self._log("departure_relocalize_rejected", feedback=feedback)
                        self._message = "STM32拒绝离场重定位，保留原场地位姿"
                        return
                    if next_stage != "CENTER_RELOCALIZED":
                        self._log("command_failed", feedback=feedback)
                        self._fail_locked(f"STM32 动作失败：{feedback.get('reason_text', feedback.get('reason'))}",
                                          interrupted=next_stage, recover=feedback.get("reason") != 1)
                        return
                self._stage = next_stage
                self._stage_started = now
                if next_stage == "S1_DEPARTURE_SEND":
                    self._departure_needs_start_anchor = False
                elif next_stage == "S1_RELOCALIZE_SEND":
                    self._set_camera_locked(self._config["camera"]["up_ddeg"], now)
                    self._departure_camera_ready_at = now + DEPARTURE_CAMERA_SETTLE_S
                self._log("command_completed" if success else "center_relocalize_rejected",
                          stage=next_stage, feedback=feedback)
            if self._camera_angle_ddeg is not None and now - self._camera_last_sent >= .2:
                self._send_camera_locked(now)
            if self._packed_request is not None:
                self._submit_packed_locked(now)
                return
            if self._stage.startswith("S1_"):
                self._tick_departure_locked(now, detections)
            elif self._stage.startswith("BLOCK_"):
                self._tick_block_locked(now, detections)
            elif self._stage.startswith("DELIVERY_"):
                self._tick_delivery_locked(now, detections)
            elif self._stage.startswith("CENTER_"):
                self._tick_center_recovery_locked(now, detections)

    def _begin_flow_locked(self) -> None:
        now = time.monotonic()
        self._clear_flow_locked()
        self._sub_state_id = 1
        self._stage = "S1_START_ANCHOR_SEND" if self._departure_needs_start_anchor else "S1_DEPARTURE_SEND"
        search_label = block_target_label(self._target_mode, self._config.get("allow_black_blocks", False))
        plan = (f"离场并重定位后恢复第{self._completed_deliveries + 1}趟找{search_label}"
                if self._search_started else "从出发开始，离场重定位后撞散物块")
        self._message = plan
        self._stage_started = now
        self._set_camera_locked(DEPARTURE_CAMERA_DDEG, now)
        self._departure_camera_ready_at = now + DEPARTURE_CAMERA_SETTLE_S
        self._log("flow_started", zone=self._config["start_zone"], start_pose=self._config["start_pose"],
                  completed_deliveries=self._completed_deliveries,
                  resume_search_mode=self._target_mode if self._search_started else None)

    def _clear_flow_locked(self) -> None:
        self._fault_checkpoint = None
        self._departure_sweep = DepartureSweep()
        self._departure_sprint = None
        self._pending = None
        self._completion = None
        self._packed_request = None
        self._packed_wait_for_motion_after = 0.0
        self._packed_retry_at = 0.0
        self._packed_busy_retries = 0
        self._stop_seq = None
        self._flow = None
        self._tracker.reset()
        self._center_flow = None
        self._center_relocalize_stop_sent = False
        self._delivery_flow = None
        self._group_candidate = self._group_box = None
        self._group_last_seq = None
        self._search_lap.reset()
        self._green_samples = []
        self._dense_votes = []
        self._inspection_frames = []
        self._inspection_box_frames = []
        self._held_item_class = None
        self._held_green_count = 0
        self._grab_distance = None
        self._scatter_distance = None
        self._capture_was_dense = False
        self._retry_scatter_class = None
        self._last_stop_sent = False
        self._recent_velocity_seqs.clear()

    def _speed(self):
        s = self._config["speeds"]
        return s["forward_mm_s"], s["lateral_mm_s"], s["angular_ddeg_s"]

    def _diagonal_speed(self) -> int:
        return self._config["speeds"]["diagonal_mm_s"]

    def _tick_boot_camera_locked(self, now: float) -> None:
        if (not self._boot_camera_pending or not self._connected or self._state != "DISABLED"
                or self._local_control_claimed or self._pending is not None
                or now < self._boot_camera_next_at):
            return
        motion = self._motion or {}
        if (not 0 <= now - self._motion_at <= .5 or motion.get("state") not in (0, 3)
                or motion.get("reason") != 0):
            return
        if self._boot_camera_attempts >= BOOT_CAMERA_MAX_ATTEMPTS:
            self._boot_camera_pending = False
            self._log("boot_camera_not_confirmed", angle_ddeg=BOOT_CAMERA_DDEG)
            return
        self._boot_camera_next_at = now + BOOT_CAMERA_RETRY_S
        self._boot_camera_attempts += 1
        try:
            self._boot_camera_seq = self._gateway.set_camera(BOOT_CAMERA_DDEG)
        except (OSError, ConnectionError, RuntimeError) as exc:
            self._log("boot_camera_send_failed", error=str(exc))

    def _set_camera_locked(self, angle_ddeg: int, now: float) -> None:
        self._boot_camera_pending = False
        self._camera_angle_ddeg = max(0, min(1800, int(angle_ddeg)))
        self._camera_seq = self._camera_feedback = None
        self._send_camera_locked(now)

    def _send_camera_locked(self, now: float) -> None:
        if self._connected and self._camera_angle_ddeg is not None:
            try:
                seq = self._gateway.set_camera(self._camera_angle_ddeg)
                if self._camera_seq is None or self._camera_feedback not in (1, 2):
                    self._camera_seq = seq
                self._camera_last_sent = now
            except (OSError, ConnectionError, RuntimeError) as exc:
                self._message = f"相机舵机帧发送失败：{exc}"

    def _send_stop_locked(self, *, force: bool = False) -> None:
        if not self._connected or (self._last_stop_sent and not force):
            return
        self._stop_seq = self._gateway.stop()
        self._last_planned_stop_seq = self._stop_seq
        self._recent_velocity_seqs.clear()
        self._packed_wait_for_motion_after = self._motion_at
        self._last_stop_sent = True

    def _stop_acknowledged_locked(self, now: float) -> bool:
        return (self._stop_seq is not None and self._motion is not None
                and self._motion_at > self._packed_wait_for_motion_after
                and now - self._motion_at <= .5 and self._motion.get("state") == 0
                and self._motion.get("command_seq") == self._stop_seq)

    def _send_velocity_locked(self, vx: int, vy: int, wz: int) -> None:
        if not self._connected:
            return
        seq = self._gateway.set_velocity(int(vx), int(vy), int(wz))
        if vx or vy or wz:
            self._recent_velocity_seqs.append(seq)
        self._last_stop_sent = False
        self._stop_seq = None

    def _issue_action_locked(self, action_id: int, arg_mm: int, next_stage: str, now: float) -> None:
        self._packed_request = {"kind": "action", "action_id": action_id,
                                "args": (action_id, arg_mm), "next_stage": next_stage}
        self._submit_packed_locked(now)

    def _issue_move_locked(self, distance: int, direction_ddeg: int, speed: int,
                           next_stage: str, now: float) -> None:
        self._packed_request = {"kind": "move", "action_id": 9,
                                "args": (distance, direction_ddeg, speed), "next_stage": next_stage}
        self._submit_packed_locked(now)

    def _submit_packed_locked(self, now: float) -> None:
        request = self._packed_request
        if (self._motion is None or now - self._motion_at > .5
                or self._motion_at <= self._packed_wait_for_motion_after
                or self._motion.get("state") not in (0, 3)
                or (self._stop_seq is not None and (self._motion.get("state") != 0
                    or self._motion.get("command_seq") != self._stop_seq))
                or now < self._packed_retry_at):
            self._message = "等待底盘空闲反馈（0x81）后发送当前动作"
            return
        kind = request["kind"]
        action_id = request["action_id"]
        send = self._gateway.action if kind == "action" else self._gateway.move_distance
        seq = send(*request["args"])
        self._recent_velocity_seqs.clear()
        self._pending = dict(request, seq=seq, started=now)
        self._packed_request = None
        self._packed_retry_at = 0.0
        self._stop_seq = None
        self._stage = f"WAIT_{kind.upper()}_{action_id}"
        self._message = f"已发送动作{action_id}，等待匹配0x82完成回执"
        self._log(f"{kind}_sent", action_id=action_id, args=request["args"], seq=seq,
                  next=request["next_stage"])

    def _issue_relocalize_locked(self, x: int, y: int, yaw_mdeg: int,
                                 next_stage: str, now: float) -> None:
        seq = self._gateway.relocalize(x, y, yaw_mdeg)
        self._pending = {"kind": "relocalize", "seq": seq, "next_stage": next_stage,
                         "started": now, "attempts": 1,
                         "frame": protocol.relocalize_frame(seq, x, y, yaw_mdeg)}
        self._stage = "WAIT_RELOCALIZE"
        self._message = f"已发送场地重定位 ({x},{y}) / {yaw_mdeg / 1000:.1f}°，等待0x85"
        self._log("relocalize_sent", x_mm=x, y_mm=y, yaw_mdeg=yaw_mdeg, seq=seq)

    def _tick_departure_locked(self, now: float, data: dict) -> None:
        stage = self._stage
        zone = self._config["start_zone"]
        if stage == "S1_START_ANCHOR_SEND":
            odom = self._fresh_odom(now)
            idle = (self._motion and self._motion_at > self._stage_started and now - self._motion_at <= .5
                    and self._motion.get("state") in (0, 3))
            if odom is None or self._odom_at <= self._stage_started or not idle:
                self._message = "等待重启后的新鲜里程计和空闲反馈，再恢复起点定位"
                return
            pose = self._config["start_pose"]
            yaw = round(pose["yaw_deg"] * 1000) % 360000
            self._issue_relocalize_locked(pose["x_mm"], pose["y_mm"], yaw, "S1_DEPARTURE_SEND", now)
            return
        if stage == "S1_DEPARTURE_SEND":
            self._sub_state_id = 1
            if now < self._departure_camera_ready_at:
                return
            self._issue_action_locked(9 + zone, 0, "S1_RELOCALIZE_SEND", now)
            return
        if stage == "S1_RELOCALIZE_SEND":
            odom = self._fresh_odom(now)
            idle = self._motion and self._motion_at > self._stage_started and now - self._motion_at <= .5
            if (odom is None or self._odom_at <= self._stage_started or not odom.get("flags", 0) & 4
                    or not idle or self._motion.get("state") not in (0, 3)):
                self._message = "离场完成，等待新鲜场地航向后重定位"
                return
            x, y = DEPARTURE_RELOCALIZE_POSITIONS_MM[zone]
            yaw = round(float(odom["yaw_deg"]) * 1000) % 360000
            next_stage = "S1_RESUME_SEARCH" if self._search_started else "S1_CLOSE_SEND"
            self._issue_relocalize_locked(x, y, yaw, next_stage, now)
            return
        if stage == "S1_RESUME_SEARCH":
            camera = self._config["camera"]["up_ddeg"]
            self._log("block_search_resumed_after_departure", mode=self._target_mode,
                      round=self._completed_deliveries + 1, camera_ddeg=camera)
            self._begin_block_flow_locked(self._target_mode, now, camera_ddeg=camera)
            return
        if stage == "S1_CLOSE_SEND":
            self._issue_action_locked(8, 0, "S1_HEADING", now)
            self._search_lap.reset()
            return
        forward, _lateral, angular = self._speed()
        if stage == "S1_HEADING":
            odom = self._fresh_odom(now)
            if odom is None or not odom.get("flags", 0) & 4:
                self._send_stop_locked()
                self._message = "等待新鲜场地航向后按地图方向转向物块群"
                return
            target = SCATTER_DIAGONAL_YAW[zone]
            error = self._wrap(target - float(odom["yaw_deg"]))
            if self._departure_sweep.heading_reached(error, HEADING_ALIGNMENT_DEADBAND_DEG):
                self._send_stop_locked(force=True)
                self._stage = "S1_HEADING_SETTLE"
                self._stage_started = now
                self._message = "已到场地中心航向，等待停车和相机抬头"
                self._log("departure_heading_aligned", yaw=odom["yaw_deg"], target=target)
                return
            rate = angular if abs(error) > 30.0 else fine_alignment_speed(angular * .75, angular)
            self._send_velocity_locked(0, 0, self._departure_sweep.velocity(rate))
            self._message = f"状态1按里程计航向转向物块群：误差 {error:+.1f}°"
            return
        if stage == "S1_HEADING_SETTLE":
            if now < self._departure_camera_ready_at or not self._stop_acknowledged_locked(now):
                if now - self._stage_started > CONTROL_IDLE_TIMEOUT_S:
                    self._fail_locked("离场转向后未确认底盘停车")
                return
            self._stage = "S1_SEARCH_GROUP"
            self._stage_started = now
            self._group_candidate = self._group_box = None
            self._group_last_seq = None
            self._group_miss_count = 0
            self._group_missing_since = None
            self._search_lap.reset()
            return
        if stage in ("S1_SEARCH_GROUP", "S1_FOUND_HOLD", "S1_ALIGN_GROUP"):
            self._tick_departure_group_locked(now, data, angular, forward)
            return
        if stage == "S1_SPRINT":
            self._tick_departure_sprint_locked(now, data, forward)
            return
        if stage == "S1_COMPLETE":
            if self._stop_seq is None:
                self._send_stop_locked(force=True)
                return
            if not self._stop_acknowledged_locked(now):
                return
            self._begin_block_flow_locked(
                "GREEN", now, camera_ddeg=self._config["camera"]["block_ddeg"])

    def _tick_departure_group_locked(self, now: float, data: dict, angular: int, forward: int) -> None:
        seq = data.get("inference_sequence")
        healthy = (seq is not None and self._vision_fresh(now, data)
                   and detection_capture_monotonic(data) >= self._departure_camera_ready_at)
        fresh = healthy and seq != self._group_last_seq
        if fresh:
            self._group_last_seq = seq
            self._update_departure_group_locked(data)
        stage = self._stage
        visible = healthy and self._group_box is not None and self._group_miss_count == 0
        if stage != "S1_ALIGN_GROUP" or not visible:
            self._group_aim_pid.reset()
        recovering = self._group_missing_since is not None
        if not healthy or (stage != "S1_SEARCH_GROUP" and not visible):
            if not recovering:
                self._group_missing_since = now
                if not self._stop_acknowledged_locked(now):
                    self._send_stop_locked(force=True)
                if stage != "S1_SEARCH_GROUP":
                    self._stage = stage = "S1_FOUND_HOLD"
                    self._stage_started = now
                self._log("departure_group_lost", phase=stage, sequence=seq, vision_ok=healthy)
            if not healthy:
                self._message = "物块群视觉不可用，停车等新画面"
                return
            if (now - self._group_missing_since < DepartureSweep.GROUP_LOSS_S
                    or not self._stop_acknowledged_locked(now)):
                self._message = "物块群暂时丢失，原地等待最多1秒"
                return
            self._group_box = self._group_candidate = None
            self._stage = "S1_SEARCH_GROUP"
            self._stage_started = now
            self._group_missing_since = None
            self._log("departure_group_search_resumed", sequence=seq)
            return
        if recovering:
            if not self._stop_acknowledged_locked(now):
                return
            self._group_missing_since = None
            if visible:
                self._log("departure_group_reacquired", sequence=seq)
        if (stage == "S1_SEARCH_GROUP" and self._stop_acknowledged_locked(now)
                and detection_capture_monotonic(data) < self._stage_started):
            return
        if not visible:
            self._send_velocity_locked(0, 0, self._departure_sweep.velocity(angular))
            colors = "绿、黑、橙、蓝" if self._config.get("allow_black_blocks", False) else "绿、橙、蓝"
            self._message = f"旋转寻找物块（{colors}）"
            return
        self._set_vision_target_locked(data, "GROUP", self._group_box)
        error = (self._group_box[0] + self._group_box[2]) * .5 - 640.0
        centered = abs(error) <= DEPARTURE_ALIGNMENT_PX
        captured = detection_capture_monotonic(data)
        if stage == "S1_SEARCH_GROUP":
            self._log("departure_group_acquired", sequence=seq, members=self._group_member_count,
                      error_px=error, frame_age_ms=round((now - captured) * 1000, 1))
            if not centered and not self._stop_acknowledged_locked(now):
                self._send_stop_locked(force=True)
                self._stage = "S1_FOUND_HOLD"
                self._stage_started = now
                self._message = "发现偏离中心的物块群，停车后开始短转对准"
                return
            if not fresh or captured < self._stage_started:
                return
            self._stage = "S1_ALIGN_GROUP"
        elif stage == "S1_FOUND_HOLD":
            if (not fresh or captured < self._stage_started or not self._stop_acknowledged_locked(now)):
                return
            self._stage = "S1_ALIGN_GROUP"
        if not centered:
            limit = min(angular, DepartureSweep.ALIGN_MAX_TURN_DDEG_S)
            if self._config.get("vision_pid_enabled", False):
                correction = self._group_aim_pid.step(captured, seq, error, DEPARTURE_ALIGNMENT_PX, limit,
                                                      minimum=DepartureSweep.ALIGN_MIN_TURN_DDEG_S)
            else:
                correction = alignment_wz(error, limit, DEPARTURE_ALIGNMENT_PX)
            self._send_velocity_locked(0, 0, DepartureSweep.alignment_velocity(correction, error, limit))
            self._message = f"对准物块群，偏差 {error:+.0f}px"
            return
        if forward <= 0 or now - captured > DepartureSprint.FRAME_MAX_AGE_S:
            self._message = "等待新鲜冲刺目标及有效前进速度"
            return
        width, height = self._dimensions(data)
        sprint = DepartureSprint(now, self._group_box,
            self._search_detections_locked(data, width, height), width, height,
            allow_black=self._config.get("allow_black_blocks", False))
        if not sprint.remaining:
            self._message = "等待新画面确认冲刺目标"
            return
        self._group_aim_pid.reset()
        self._departure_sprint = sprint
        self._stage = "S1_SPRINT"
        self._send_velocity_locked(forward, 0, 0)
        self._message = f"已对准并开始视觉冲刺，锁定 {len(sprint.remaining)} 块"
        self._log("departure_sprint_started", members=len(sprint.remaining), speed_mm_s=forward,
                  sequence=seq, error_px=error, frame_age_ms=round((now - captured) * 1000, 1))

    def _tick_departure_sprint_locked(self, now: float, data: dict, forward: int) -> None:
        sprint = self._departure_sprint
        healthy = self._vision_fresh(now, data)
        sequence = data.get("inference_sequence") if healthy else None
        captured = detection_capture_monotonic(data) if healthy else None
        raw = self._search_detections_locked(data, *self._dimensions(data)) if healthy else []
        reason = sprint.step(now, sequence, captured, raw)
        if reason is None:
            self._send_velocity_locked(forward, 0, 0)
            self._message = f"视觉冲刺中，剩余 {len(sprint.remaining)} 块"
            return
        self._send_stop_locked(force=True)
        self._departure_sprint = None
        self._stage = "S1_COMPLETE"
        self._message = DEPARTURE_SPRINT_STOP_LABELS[reason] + "，等待底盘确认停车"
        self._log("departure_sprint_stopped", reason=reason, elapsed_s=round(now - sprint.started, 3),
                  remaining=len(sprint.remaining), sequence=sequence)

    def _update_departure_group_locked(self, data: dict) -> None:
        width, height = self._dimensions(data)
        targets = departure_targets(self._search_detections_locked(data, width, height), width, height,
                                    allow_black=self._config.get("allow_black_blocks", False))

        def distance(box, reference):
            return math.hypot((box[0] + box[2] - reference[0] - reference[2]) * 320.0 / width,
                              (box[1] + box[3] - reference[1] - reference[3]) * 180.0 / height)
        def matches(box, reference):
            delta = distance(box, reference)
            if delta <= 90.0:
                return True
            overlap = max(0, min(box[2], reference[2]) - max(box[0], reference[0])) * max(
                0, min(box[3], reference[3]) - max(box[1], reference[1]))
            total = ((box[2] - box[0]) * (box[3] - box[1]) +
                     (reference[2] - reference[0]) * (reference[3] - reference[1]) - overlap)
            return delta <= 240.0 and total > 0 and overlap / total >= .03
        def filtered(box, reference):
            return tuple(.45 * a + .55 * b for a, b in zip(box, reference))

        candidates = [target for target in targets
                      if self._group_box is not None and matches(target[3], self._group_box)]
        if candidates:
            target = min(candidates, key=lambda item: distance(item[3], self._group_box))
            self._group_box = filtered(target[3], self._group_box)
        elif targets and self._group_box is None:
            target = targets[0]
            self._group_box = target[3]
        else:
            target = None

        if target is not None:
            self._group_member_count = target[2]
            self._group_candidate = None
            self._group_miss_count = 0
            return

        self._group_miss_count += 1
        if targets:
            target = targets[0]
            if self._group_candidate is not None and matches(target[3], self._group_candidate):
                self._group_aim_pid.reset()
                self._group_box = filtered(target[3], self._group_candidate)
                self._group_member_count = target[2]
                self._group_candidate = None
                self._group_miss_count = 0
                return
            self._group_candidate = target[3]
        else:
            self._group_candidate = None
        if self._group_miss_count > 2:
            self._group_box = None

    def _begin_block_flow_locked(self, mode: str, now: float,
                                 camera_ddeg: int | None = None) -> None:
        self._target_mode = mode
        self._search_started = True
        self._target_class = None
        self._flow = self._new_block_flow(now)
        self._tracker.reset()
        self._green_samples.clear()
        self._dense_votes.clear()
        self._capture_was_dense = False
        self._retry_scatter_class = None
        self._green_model_key = None
        self._scatter_hold_until = 0.0
        self._deadline = 0.0
        self._sub_state_id = 2 if mode == "GREEN" else 3
        self._stage = "BLOCK_CLOSE_SEND"
        self._stage_started = now
        self._set_camera_locked(camera_ddeg if camera_ddeg is not None
                                else self._config["camera"]["up_ddeg"], now)
        self._search_lap.reset()
        search_label = block_target_label(mode, self._config.get("allow_black_blocks", False))
        self._message = f"第{self._completed_deliveries + 1}趟：找{search_label}"
        self._log("block_search_started", mode=mode, round=self._completed_deliveries + 1)

    def _tick_block_locked(self, now: float, data: dict) -> None:
        if self._stage.startswith("BLOCK_FAULT_"):
            self._tick_search_fault_return_locked(now)
            return
        if self._stage in ("BLOCK_SEARCH_CAMERA_STOP", "BLOCK_SEARCH_CAMERA_SEND", "BLOCK_SEARCH_CAMERA_WAIT"):
            self._tick_search_camera_locked(now, data)
            return
        if self._stage == "BLOCK_CLOSE_SEND":
            self._issue_action_locked(8, 0, "BLOCK_CAMERA_WAIT", now)
            return
        if self._stage == "BLOCK_CAMERA_WAIT":
            self._deadline = max(self._deadline, self._stage_started + .25)
            if now < self._deadline:
                self._message = "合爪完成，等待摄像头当前预设稳定250ms"
                return
            self._stage = "BLOCK_TRACK"
            self._flow = self._new_block_flow(now)
            self._tracker.reset()
            return
        if self._stage == "BLOCK_DENSE_MOVE_SEND":
            forward, _lateral, _angular = self._speed()
            self._issue_move_locked(self._scatter_distance, 0, max(1, round(forward * .60)),
                                    "BLOCK_DENSE_MOVE_DONE", now)
            return
        if self._stage == "BLOCK_DENSE_MOVE_DONE":
            self._retry_scatter_class = None
            self._flow = self._new_block_flow(now)
            self._stage = "BLOCK_TRACK"
            self._tracker.current_observation = False
            self._scatter_hold_until = now + .75
            self._green_samples.clear()
            self._green_sample_seq = None
            self._dense_votes.clear()
            self._message = "密集前冲完成，不倒车；保留当前目标并重新居中"
            return
        if self._stage == "BLOCK_OPEN_SEND":
            self._issue_action_locked(self._open_action, 0, "BLOCK_CAPTURE_SEND", now)
            return
        if self._stage == "BLOCK_CAPTURE_SEND":
            forward, _, _ = self._speed()
            if forward <= 0:
                self._message = "抓取直行速度为 0；调整前后速度后继续"
                return
            next_stage = ("BLOCK_ORANGE_SMALL_OPEN_SEND" if self._target_class == "ORANGE"
                          else "BLOCK_CAPTURE_CLOSE_SEND")
            self._issue_move_locked(int(self._grab_distance), 0, forward, next_stage, now)
            return
        if self._stage == "BLOCK_ORANGE_SMALL_OPEN_SEND":
            self._message = "橙块定距冲刺完成，先小张爪，再左摆30°"
            self._issue_action_locked(protocol.ACTION_GRIPPER_OPEN_SMALL, 0, "BLOCK_CAPTURE_TURN_START", now)
            return
        if self._stage in ("BLOCK_CAPTURE_TURN_START", "BLOCK_CAPTURE_TURN", "BLOCK_CAPTURE_TURN_IDLE",
                           "BLOCK_SEARCH_ESCAPE_START", "BLOCK_SEARCH_ESCAPE", "BLOCK_SEARCH_ESCAPE_IDLE"):
            self._tick_capture_turn_locked(now)
            return
        if self._stage == "BLOCK_CAPTURE_CLOSE_SEND":
            self._issue_action_locked(8, 0, "BLOCK_INSPECT_SEND", now)
            return
        if self._stage == "BLOCK_INSPECT_SEND":
            self._set_camera_locked(self._config["camera"]["down_ddeg"], now)
            settle = self._config["inspection"]["settle_s"]
            self._deadline = now + settle
            self._stage = "BLOCK_INSPECT_WAIT"
            self._inspection_frames = []
            self._inspection_box_frames = []
            self._inspection_last_seq = None
            self._message = f"抓捕完成，低头稳定 {settle:.2f}s 后开始三帧以上检视"
            return
        if self._stage == "BLOCK_INSPECT_WAIT":
            if self._camera_feedback == 3 or now - self._deadline > 3.0:
                self._fail_locked("相机低头失败或未收到舵机回执")
                return
            if now >= self._deadline and self._camera_feedback in (1, 2):
                self._stage = "BLOCK_INSPECT_VOTE"
                self._inspection_vote_start = self._deadline
                self._deadline = self._inspection_vote_start + self._config["inspection"]["vote_s"]
                self._inspection_last_seq = data.get("inference_sequence")
            else:
                self._message = "等待相机低头反馈和稳定时间"
                return
        if self._stage == "BLOCK_INSPECT_VOTE":
            if self._camera_feedback == 3:
                self._fail_locked("相机舵机报告失败")
                return
            if (self._vision_fresh(now, data) and self._inspection_vote_start <=
                    detection_capture_monotonic(data) <= self._deadline
                    and now - detection_capture_monotonic(data) <= .75):
                seq = data.get("inference_sequence")
                if seq != self._inspection_last_seq:
                    self._inspection_last_seq = seq
                    width, height = self._dimensions(data)
                    counts, boxes = roi_detection_summary(inspection_detections(data), width, height)
                    self._inspection_frames.append(counts)
                    self._inspection_box_frames.append({'sequence': seq, 'boxes': boxes})
            violation = inspection_violation(self._inspection_frames, single_green=self._target_mode == "GREEN",
                                             single_orange=self._target_mode == "ORANGE",
                                             allow_black=self._config.get("allow_black_blocks", False),
                                             material_only=self._target_mode == "MATERIAL")
            if violation is None and now < self._deadline:
                self._message = f"低头检视投票：{len(self._inspection_frames)}帧"
                return
            if violation is None and len(self._inspection_frames) < 3:
                self._message = f"低头检视尚未采满3帧（{len(self._inspection_frames)}/3），继续取新帧"
                self._deadline = now + .15
                return
            result, counts = violation if violation is not None else (vote_single_green_timed(self._inspection_frames)
                              if self._target_mode == "GREEN"
                              else vote_any_block_timed(self._inspection_frames,
                                                        allow_black=self._config.get("allow_black_blocks", False),
                                                        material_only=self._target_mode == "MATERIAL"))
            self._message = f"低头检视：{result}；绿/黑/蓝/橙={counts}"
            self._log("capture_inspection", result=result, counts=counts, dense=self._capture_was_dense,
                      mode=self._target_mode, frames=list(self._inspection_frames), box_frames=list(self._inspection_box_frames),
                      histogram=[{"counts": signature, "votes": votes} for signature, votes in
                                 Counter(self._inspection_frames).most_common()],
                      settle_s=self._config["inspection"]["settle_s"],
                      vote_s=self._config["inspection"]["vote_s"],
                      confidence=INSPECTION_CONFIDENCE, single_frame_veto=violation is not None)
            self._inspection_result = (result, counts)
            self._set_camera_locked(self._config["camera"]["up_ddeg"], now)
            self._deadline = now + CAMERA_UP_SETTLE_S
            self._stage = "BLOCK_INSPECT_UP_WAIT"
            return
        if self._stage == "BLOCK_INSPECT_UP_WAIT":
            if now < self._deadline or self._camera_feedback not in (1, 2):
                self._message = "等待相机抬头反馈和稳定时间"
                return
            result, counts = self._inspection_result
            eligible = result == ("单绿块" if self._target_mode == "GREEN" else "合格物块")
            if eligible:
                self._held_item_class = self._dominant_item(counts)
                self._held_green_count = counts[0]
                self._start_delivery_locked(now, first=self._target_mode == "GREEN")
            elif result == "空":
                self._retry_scatter_class = None
                self._held_item_class = None
                self._held_green_count = 0
                self._resume_block_search_locked(now)
                self._message = "抓空，抬头继续找物块"
            else:
                self._retry_scatter_class = self._target_class if self._capture_was_dense else None
                self._stage = "BLOCK_RECOVERY_OPEN_SEND"
            return
        if self._stage == "BLOCK_RECOVERY_OPEN_SEND":
            self._issue_action_locked(self._open_action, 0, "BLOCK_RECOVERY_MOVE_SEND", now)
            return
        if self._stage == "BLOCK_RECOVERY_MOVE_SEND":
            forward, _lateral, _angular = self._speed()
            self._issue_move_locked(GRAB_RECOVERY_REVERSE_MM, 1800, forward, "BLOCK_RECOVERY_CLOSE_SEND", now)
            return
        if self._stage == "BLOCK_RECOVERY_CLOSE_SEND":
            self._issue_action_locked(8, 0, "BLOCK_RECOVERY_RESUME", now)
            return
        if self._stage == "BLOCK_RECOVERY_RESUME":
            self._set_camera_locked(self._config["camera"]["block_ddeg"], now)
            self._resume_block_search_locked(now)
            return
        if self._stage == "BLOCK_MEASURE":
            self._tick_measure_locked(now, data)
            return
        if self._stage != "BLOCK_TRACK" or self._flow is None:
            return
        if self._flow.phase == "WAIT_FINAL_ALIGN" and self._stop_seq is not None:
            if not self._stop_acknowledged_locked(now):
                self._message = "等待停车确认后开始物块二次对准"
                return
            self._stop_seq = None
        now_fresh = self._vision_fresh(now, data)
        width, height = self._dimensions(data)
        raw = self._search_detections_locked(data, width, height) if now_fresh else []
        allowed = block_target_classes(self._target_mode, self._config.get("allow_black_blocks", False))
        seq = data.get("inference_sequence") if now_fresh else None
        hold_lock = now < self._scatter_hold_until
        detections = self._block_detections_locked(raw, width, height, allowed, hold_lock)
        old_lock = self._tracker.locked
        chosen = self._tracker.update(detections, width, height, seq, allowed, hold_lock=hold_lock)
        current = bool(chosen and self._tracker.current_observation)
        if self._tracker.changed and old_lock is not None and self._flow.phase != "SEARCH":
            self._flow.phase = "SEARCH"
            self._flow.aligned = self._flow.near = self._flow.error_frames = 0
            self._flow.correcting = False
            self._green_samples.clear()
            self._dense_votes.clear()
        if self._tracker.changed and not hold_lock:
            self._scatter_hold_until = 0.0
        filtered = self._tracker.filter_detection(chosen, width, height, seq) if current else None
        self._target_class = chosen.get("class_name") if chosen else None
        box = filtered.get("box") if filtered else None
        self._set_vision_target_locked(data, self._target_class, box)
        profile = (capture_group_profile(box, detections, width, height, self._target_class,
                                         allow_black=(self._config.get("allow_black_blocks", False)
                                                      or self._target_mode == "MATERIAL"))
                   if box and self._target_mode != "GREEN" else None)
        group = bool(profile and profile["eligible"])
        center_x = profile["center_x"] if group else (box[0] + box[2]) * .5 if box else width * .5
        error_x = (center_x - width * .5) * 1280.0 / max(width, 1)
        bottom_fraction = (profile["bottom_fraction"] if group
                           else float(box[3]) / max(height, 1) if box else 0.0)
        zones = safe_boxes(raw)
        blocked = any(isinstance(d, dict) and d.get("class_name") in allowed
                      and target_in_safe_zone(d, zones) for d in raw)
        obs = GreenObservation(healthy=now_fresh, visible=current,
                               sequence=seq, error_x=error_x, y_fraction=bottom_fraction, group=group,
                               safe_filtered=blocked)
        forward, lateral, angular = self._speed()
        before = self._flow.phase
        kind, vx, vy, wz, text = self._flow.step(now, obs, forward, lateral, angular)
        if before == "APPROACH" and (now >= getattr(self, "_block_approach_log_at", 0.) or before != self._flow.phase):
            self._block_approach_log_at = now + .25
            self._log("block_approach", sequence=seq, error_px=obs.error_x, bottom=obs.y_fraction,
                      group=group, target=self._target_class, target_confidence=chosen.get("confidence") if current else None,
                      visible=obs.healthy and obs.visible,
                      correcting=self._flow.correcting, pid=self._flow.approach_pid is not None,
                      vx=vx, wz=wz, decision=kind)
        self._message = text
        if kind == "escape":
            self._send_stop_locked(force=True)
            self._stage = "BLOCK_SEARCH_ESCAPE_START"
            self._stage_started = now
            self._log("search_oscillation_escape", sequence=seq, direction="CW", angle_deg=90)
            return
        if self._track_search_yaw_locked(now, kind == "velocity" and not (vx or vy) and bool(wz)):
            return
        if kind == "velocity":
            self._send_velocity_locked(vx, vy, wz)
        elif kind == "stop":
            if (self._flow.phase == "WAIT_FINAL_ALIGN"
                    and self._camera_angle_ddeg != self._config["camera"]["block_ddeg"]):
                self._begin_search_camera_locked(now, "block_ddeg", resume_final_align=True)
                return
            self._send_stop_locked()
        elif kind == "measure":
            self._send_stop_locked()
            self._stage = "BLOCK_MEASURE"
            self._stage_started = now
            self._green_samples.clear()
            self._dense_votes.clear()
            self._green_sample_seq = seq
        elif kind == "fault":
            if not self._retry_search_locked(now, text):
                self._fail_locked(text)

    def _tick_capture_turn_locked(self, now: float) -> None:
        escape = self._stage.startswith("BLOCK_SEARCH_ESCAPE")
        start_stage, turn_stage, idle_stage = (("BLOCK_SEARCH_ESCAPE_START", "BLOCK_SEARCH_ESCAPE", "BLOCK_SEARCH_ESCAPE_IDLE")
                                             if escape else ("BLOCK_CAPTURE_TURN_START", "BLOCK_CAPTURE_TURN", "BLOCK_CAPTURE_TURN_IDLE"))
        label = "找块脱困顺时针90°" if escape else "橙块左转30°"
        odom = self._fresh_odom(now)
        yaw = odom["yaw_deg"] if odom is not None and self._odom_at > self._stage_started else None
        if self._stage == start_stage:
            idle = (self._motion is not None and now - self._motion_at <= .5
                    and self._motion.get("state") in (0, 3))
            if yaw is not None and idle and (not escape or self._stop_acknowledged_locked(now)):
                angular = self._speed()[2]
                if angular <= 0:
                    self._message = "橙块左转速度为 0；调整旋转速度后继续"
                    return
                self._capture_turn = (SearchEscapeTurn if escape else OrangeCaptureTurn)(now, yaw, angular)
                self._stage = turn_stage
                self._log("search_escape_started" if escape else "capture_turn_started",
                          yaw=yaw, target_yaw=self._capture_turn.target_yaw)
                return
            if now - self._stage_started <= 5.0:
                return
            message = "橙块左转等待有效里程计或底盘空闲超时"
        elif self._stage == turn_stage:
            if yaw is not None and now <= self._capture_turn.deadline:
                wz = self._capture_turn.velocity(yaw)
                if wz:
                    self._send_velocity_locked(0, 0, wz)
                    self._message = f"{label}，剩余 {self._capture_turn.error(yaw):+.1f}°"
                    return
                self._send_stop_locked(force=True)
                self._stage_started = now
                self._stage = idle_stage
                self._message = "橙块左转结束，等待底盘确认停车"
                return
            message = "橙块左转超时或里程计失效"
        else:
            if yaw is not None and self._stop_acknowledged_locked(now):
                error = self._capture_turn.error(yaw)
                if self._capture_turn.idle_confirmed_at is None:
                    self._capture_turn.idle_confirmed_at = now
                    return
                if now < self._capture_turn.idle_confirmed_at + .12 or self._odom_at <= self._capture_turn.idle_confirmed_at:
                    return
                if abs(error) <= ORANGE_TURN_TOLERANCE_DEG:
                    if escape:
                        self._begin_search_camera_locked(now, "up_ddeg")
                    else:
                        self._stage = "BLOCK_CAPTURE_CLOSE_SEND"
                    self._log("search_escape_completed" if escape else "capture_turn_completed",
                              yaw=yaw, error_deg=error)
                    return
                if self._capture_turn.correct_after_stop(now, yaw):
                    self._stage = turn_stage
                    self._message = f"{label}停车误差 {error:+.2f}°，自动补正"
                    self._log("turn_correction", purpose=label, error_deg=error, attempt=self._capture_turn.corrections)
                    return
                message = f"橙块转向停车后的航向误差 {error:+.1f}° 超限"
            elif now - self._stage_started <= 5.0:
                return
            else:
                message = "橙块左转停车确认超时"
        message = label + "：" + message
        if not self._retry_search_locked(now, message):
            self._fail_locked(message + "，流程已停止")

    def _new_block_flow(self, now: float) -> GreenFlow:
        return GreenFlow(now, vision_pid=(self._config or {}).get("vision_pid_enabled", False),
                         target_mode=self._target_mode,
                         allow_black=self._config.get("allow_black_blocks", False))

    def _resume_block_search_locked(self, now: float) -> None:
        self._search_lap.reset()
        self._stage = "BLOCK_TRACK"
        self._flow = self._new_block_flow(now)
        self._flow.phase = "WAIT_SEARCH"
        self._flow.deadline = now + CAMERA_UP_SETTLE_S
        self._tracker.reset()
        self._target_class = None
        self._green_samples.clear()
        self._dense_votes.clear()
        self._green_model_key = None
        self._scatter_hold_until = 0.0

    def _search_detections_locked(self, data, width, height):
        camera = self._config["camera"]
        return orange_search_detections(
            data.get("detections", []), width, height, angle=self._camera_angle_ddeg,
            up=camera["up_ddeg"], block=camera["block_ddeg"], down=camera["down_ddeg"])

    def _block_detections_locked(self, raw, width, height, allowed, hold_lock):
        detections = filter_safe_zone_targets(raw)
        old = self._tracker.locked
        if hold_lock or old is None:
            return detections
        zones = safe_boxes(raw)
        blocked = [item for item in raw if target_in_safe_zone(item, zones) and item.get("class_name") in allowed]
        for candidate in self._tracker._candidates(blocked, width, height, allowed):
            delta = target_distance(old[0], candidate[0])
            if delta <= 140 and (target_iou(old[0], candidate[0]) >= .05 or delta <= 55):
                self._tracker.reset()
                break
        else:
            if (target_in_safe_zone(old[2], zones) or
                    (blocked and not any(isinstance(item, dict) and item.get("class_name") in allowed for item in detections))):
                self._tracker.reset()
        return detections

    def _tick_measure_locked(self, now: float, data: dict) -> None:
        if not self._vision_fresh(now, data):
            self._message = "测距阶段等待新鲜视觉帧，车辆保持停止"
            return
        seq = data.get("inference_sequence")
        if seq is None or seq == self._green_sample_seq:
            return
        self._green_sample_seq = seq
        width, height = self._dimensions(data)
        allowed = block_target_classes(self._target_mode, self._config.get("allow_black_blocks", False))
        hold_lock = now < self._scatter_hold_until
        raw = self._search_detections_locked(data, width, height)
        detections = self._block_detections_locked(raw, width, height, allowed, hold_lock)
        chosen = self._tracker.update(detections, width, height, seq, allowed, hold_lock=hold_lock)
        if (chosen is None or not self._tracker.current_observation or self._tracker.changed
                or chosen.get("class_name") != self._target_class):
            self._stage = "BLOCK_TRACK"
            self._flow = self._new_block_flow(now)
            self._flow.parked_for_capture = True
            self._message = "锁定目标丢失，回到视觉搜索"
            return
        filtered = self._tracker.filter_detection(chosen, width, height, seq)
        target_box = filtered.get("box") if filtered else chosen.get("box")
        if not target_box:
            return
        self._set_vision_target_locked(data, self._target_class, target_box)
        profile = (capture_group_profile(target_box, detections, width, height, self._target_class,
                                         allow_black=(self._config.get("allow_black_blocks", False)
                                                      or self._target_mode == "MATERIAL"))
                   if self._target_mode != "GREEN" else None)
        group = bool(profile and profile["eligible"])
        center_x = profile["center_x"] if group else (target_box[0] + target_box[2]) * .5
        error_x = (center_x - width * .5) * 1280.0 / width
        if abs(error_x) > (GROUP_ALIGNMENT_PX if group else GreenFlow.ALIGN_PX):
            self._green_samples.clear()
            self._dense_votes.clear()
            self._stage = "BLOCK_TRACK"
            self._flow = self._new_block_flow(now)
            self._flow.parked_for_capture = True
            self._flow.phase = "FINAL_ALIGN"
            self._message = "测距目标偏离中心，先重新对准"
            return
        bottom = profile["bottom_fraction"] if group else float(target_box[3]) / max(height, 1)
        orientation = "竖放" if self._target_class == "ORANGE" and \
            (target_box[3] - target_box[1]) > (target_box[2] - target_box[0]) else "横放"
        model_key = f"{self._target_class}:{orientation}"
        if model_key != self._green_model_key:
            self._green_samples.clear()
            self._dense_votes.clear()
            self._green_model_key = model_key
        try:
            dense = dense_neighbor(target_box, detections, width, height,
                                   target_class=self._target_class,
                                   allow_same_green=self._target_mode in ("ANY", "MATERIAL"))
            open_action = protocol.ACTION_GRIPPER_OPEN_SMALL
            if profile and profile["count"] > 1:
                dense = not group
                if group:
                    open_action = protocol.ACTION_GRIPPER_OPEN_BIG
        except (TypeError, ValueError):
            self._dense_votes.clear()
            self._message = "密集判断数据无效，等待下一帧重算"
            return
        vote = (dense, open_action, tuple(sorted(profile["classes"].items())) if group else ())
        if self._dense_votes and self._dense_votes[-1][2] != vote[2]:
            self._green_samples.clear()
        self._log("block_measure_sample", sequence=seq, target=self._target_class,
                  target_confidence=chosen.get("confidence"), bottom=bottom, group=group)
        self._green_samples.append(bottom * 100.0)
        self._dense_votes = (self._dense_votes + [vote])[-2:]
        if len(self._green_samples) < 5 or len(self._dense_votes) < 2 or self._dense_votes[-1] != self._dense_votes[-2]:
            self._message = f"停车测距/密集判定：测距 {len(self._green_samples)}/5，投票 {len(self._dense_votes)}/2"
            return
        points = self._config["distance_models"].get(model_key)
        if not points:
            self._message = f"单目测距标定不可用，保留测距步骤：{model_key}"
            return
        bottom = sorted(self._green_samples[-5:])[2]
        raw_distance = self._estimate_distance(points, bottom)
        orange = self._target_class == "ORANGE"
        multiplier = ORANGE_GRAB_DISTANCE_MULTIPLIER if orange else GRAB_DISTANCE_MULTIPLIER
        distance = round(raw_distance * multiplier)
        dense, open_action, _group_classes = self._dense_votes[-1]
        retry_target = (self._retry_scatter_class is not None
                        and self._retry_scatter_class == self._target_class)
        if dense and retry_target:
            self._scatter_distance = round(raw_distance * DENSE_SCATTER_DISTANCE_MULTIPLIER)
            if not 20 <= self._scatter_distance <= 2000:
                self._message = "打散预测距离超出STM32允许范围，等待新测距数据"
                return
            self._stage = "BLOCK_DENSE_MOVE_SEND"
            self._message = f"上次抓错且复判仍密集：前进 {self._scatter_distance} mm 打散一次，再重新对准抓取"
        else:
            if not 20 <= distance <= 2000:
                self._message = f"测距行程 {distance}mm 超出STM32允许范围，等待新测距数据"
                return
            self._retry_scatter_class = None
            self._capture_was_dense = dense
            self._grab_distance = distance
            if orange:
                open_action = protocol.ACTION_GRIPPER_OPEN_BIG
            elif dense:
                open_action = protocol.ACTION_GRIPPER_OPEN_SMALL
            self._open_action = open_action
            self._stage = "BLOCK_OPEN_SEND"
            opening = "大张爪" if self._open_action == protocol.ACTION_GRIPPER_OPEN_BIG else "小张爪"
            note = "目标密集，先直接抓；" if dense else "复判不密集，直接抓取；" if retry_target else ""
            self._message = f"{note}{opening}后抓取 {distance} mm（预测×{multiplier:g}）"
        self._log("capture_plan", sequence=seq, target=self._target_class,
                  target_confidence=chosen.get("confidence"), dense=dense,
                  retry_target=retry_target, decision="scatter" if dense and retry_target else "grab",
                  predicted_mm=raw_distance, grab_mm=distance, distance_multiplier=multiplier)

    @staticmethod
    def _estimate_distance(points: list[tuple[float, float]], bottom: float) -> float:
        if bottom <= points[0][0]:
            return points[0][1]
        if bottom >= points[-1][0]:
            return points[-1][1]
        for (x1, d1), (x2, d2) in zip(points, points[1:]):
            if x1 <= bottom <= x2:
                return d1 + (d2 - d1) * (bottom - x1) / (x2 - x1)
        return points[-1][1]

    def _configured_delivery_zone_locked(self) -> str:
        selected = self._config["delivery"].get("target_zone")
        return selected if selected in ("SAFE_RED", "SAFE_BLUE") else (
            "SAFE_RED" if self._config["start_zone"] in (1, 2) else "SAFE_BLUE")

    def _start_delivery_locked(self, now: float, first: bool) -> None:
        zone = self._configured_delivery_zone_locked()
        target_type = "CASUALTY" if self._held_item_class == "ORANGE" else "MATERIAL"
        center = OWN_HALF_CENTER_MM[zone]
        delivery = self._config["delivery"]
        vision_pid = self._config.get("vision_pid_enabled", False)
        pid_tuning, profile_error = DeliveryPIDTuning.read(Path(__file__).with_name("safe_delivery_pid.json"), zone=zone)
        self._log("delivery_pid_profile", zone=zone, error=profile_error,
                  pid_enabled=vision_pid, **vars(pid_tuning))
        self._delivery_flow = SafeDeliveryFlow(
            zone, now, target_type=target_type, center_target=center,
            center_tolerance_mm=35.0, lateral_shift_mm=delivery["lateral_shift_mm"][target_type],
            vision_alignment_mode=delivery["alignment_mode"],
            vision_correction_enabled=delivery["correction_enabled"],
            vision_pid=vision_pid, pid_tuning=pid_tuning,
            start_with_heading=True, parallel_square=delivery.get("parallel_square", False),
            held_green_count=self._held_green_count,
            push_speed_mm_s=self._config["speeds"]["push_speed_mm_s"],
            recheck_first_green=first and self._completed_deliveries == 0 and self._held_green_count == 1,
        )
        self._delivery_flow.fault_recovery_enabled = self._held_item_class in ("GREEN", "BLACK", "ORANGE")
        self._delivery_release_stop_at = None
        self._delivery_square_log_at = 0.0
        self._sub_state_id = 6
        self._stage = "DELIVERY_RUN"
        self._set_camera_locked(self._config["camera"]["up_ddeg"], now)
        self._message = f"状态6：准备前往己方半场中心 ({center[0]:.0f}, {center[1]:.0f}) mm 并对准 {zone}"
        self._log("delivery_started", zone=zone, target_type=target_type, first=first,
                  held_green_count=self._held_green_count,
                  push_speed_mm_s=self._delivery_flow.push_speed_mm_s,
                  parallel_square=self._delivery_flow.parallel_square)

    def _delivery_observation_locked(self, now: float, data: dict):
        flow = self._delivery_flow
        odom = self._fresh_odom(now)
        try:
            result_age = now - float(data.get("updated_monotonic", 0.0))
        except (TypeError, ValueError, OverflowError):
            result_age = float("inf")
        inspection_frame = None
        if flow.phase == "GREEN_RECHECK" and self._vision_fresh(now, data):
            captured = detection_capture_monotonic(data)
            counts = roi_counts(inspection_detections(data), *self._dimensions(data))
            inspection_frame = (captured, data.get("inference_sequence"), counts)
        obs, box = flow.observe_vision(
            data, result_age, odom_ok=odom is not None,
            x=float(odom["x_mm"]) if odom else 0.0,
            y=float(odom["y_mm"]) if odom else 0.0,
            yaw_deg=float(odom["yaw_deg"]) if odom else 0.0,
            inspection_frame=inspection_frame,
            heading_anchored=bool(odom and odom.get("flags", 0) & 4),
            inspection_camera_state=(self._camera_feedback
                                     if flow.phase in ("GREEN_RECHECK", "GREEN_RECHECK_UP") else None),
        )
        if flow.phase.removeprefix("WAIT_") in (
                "CENTER", "CENTER_APPROACH", "FACE", "ZONE_ALIGN", "ALIGN", "SQUARE", "SHIFT", "APPROACH", "SAFE_REACQUIRE",
                "FINAL_ALIGN", "RELEASE", "RELEASE_AFTER_PUSH", "PUSH", "PUSH_LOSS_WAIT"):
            self._set_vision_target_locked(data, flow.zone, box)
        return obs

    def _tick_delivery_locked(self, now: float, data: dict) -> None:
        flow = self._delivery_flow
        if flow is None:
            return
        if self._stage == "DELIVERY_SQUARE_STOP":
            if self._stop_acknowledged_locked(now):
                self._issue_relocalize_locked(*SQUARE_RELOCALIZE_POSES[flow.zone],
                                              "DELIVERY_SQUARE_RELOCALIZED", now)
            elif now - self._stage_started >= SQUARE_RELOCALIZE_CONFIRM_S:
                self._square_fault_locked(now, "方正后重定位未收到匹配停车回执")
            return
        if self._stage == "DELIVERY_SQUARE_RELOCALIZED":
            pose = SQUARE_RELOCALIZE_POSES[flow.zone]
            if (self._odom_at > self._stage_started and now - self._odom_at <= .5
                    and square_relocalized_odom(self._odom, pose)):
                self._stop_seq = None
                self._stage = "DELIVERY_RUN"
                self._message = "方正后重定位已确认，继续送区"
                self._log("delivery_square_relocalized", pose=pose, next_phase=flow.phase)
            elif now - self._stage_started >= SQUARE_RELOCALIZE_CONFIRM_S:
                self._square_fault_locked(now, "方正后重定位回执成功，但里程计未确认新坐标")
            else:
                self._message = "方正重定位已收到回执，等待场地里程计更新"
            return
        if self._stage in ("DELIVERY_GREEN_REJECT_OPENED", "DELIVERY_GREEN_REJECT_BACKED"):
            flow.phase = ("GREEN_REJECT_BACKOFF" if self._stage == "DELIVERY_GREEN_REJECT_OPENED"
                          else "GREEN_REJECT_DONE")
            self._stage = "DELIVERY_RUN"
            return
        if self._stage == "DELIVERY_PUSH_RECOVERY_PACKED_DONE":
            flow.push_recovery_packed_completed()
            self._stage = "DELIVERY_RUN"
            return
        if self._stage == "DELIVERY_RELEASED":
            flow.phase = "PRE_PUSH_BACKOFF"
            self._stage = "DELIVERY_RUN"
            self._message = "大张爪完成，准备定距后退 5 cm"
            return
        if self._stage == "DELIVERY_PRE_PUSH_BACKOFF_DONE":
            flow.start_push_after_release(now)
            self._stage = "DELIVERY_RUN"
            self._message = "后退 5 cm 完成，等待新画面后推进"
            return
        if self._stage == "DELIVERY_RELEASED_AFTER_PUSH":
            flow.phase = "POST_STOP"
            self._stage = "DELIVERY_RUN"
            self._send_stop_locked(force=True)
            self._delivery_stop_at = now
            self._message = "物资已释放，确认底盘空闲后准备退出安全区"
            return
        if self._stage == "DELIVERY_AFTER_RELOCALIZE":
            # A successful 0x85 after the push-point snap must advance the
            # existing delivery FSM; otherwise POST_STOP would issue 0x18 again.
            self._resume_delivery_exit_locked("推送停车点重定位已确认，开始按状态6流程退出安全区")
            self._log("delivery_push_relocalized", pose=self._delivery_push_pose)
            return
        phase_before = flow.phase
        if phase_before == "FAULT_RETURN" or flow.fault_recovery_stop_at is not None:
            if not (self._connected and self._local_control_claimed and self._protocol_armed_confirmed):
                self._fail_locked("恢复时失去本地控制权限")
                return
        if flow.fault_recovery_stop_at is not None:
            if not self._stop_acknowledged_locked(now):
                if now - flow.fault_recovery_stop_at >= flow.FAULT_STOP_ACK_TIMEOUT_S:
                    self._fail_locked("故障恢复未收到匹配的空闲回执")
                else:
                    self._message = "故障恢复：等待底盘确认空闲"
                return
            flow.fault_recovery_stop_at = None
            self._stop_seq = None
            if phase_before == "WAIT_HEADING":
                self._finish_fault_return_locked()
        if (phase_before in ("FAULT_RETURN", "WAIT_CENTER", "WAIT_HEADING", "WAIT_CENTER_APPROACH", "WAIT_FACE", "WAIT_SQUARE",
                             "WAIT_FINAL_ALIGN", "SHIFT", "WAIT_APPROACH", "WAIT_PUSH", "DONE",
                            "GREEN_RECHECK", "GREEN_REJECT_OPEN", "SAFE_REACQUIRE",
                            "PUSH_RECOVERY_BACKOFF", "PUSH_RECOVERY_OPEN")
                or (phase_before == "CENTER_APPROACH" and flow.center_vision_still is not None)
                or (phase_before == "APPROACH" and flow.approach_loss_stopped)) and self._stop_seq is not None:
            if not self._stop_acknowledged_locked(now):
                self._message = "等待底盘确认空闲，再切换横移/逼近步骤"
                return
            self._stop_seq = None
        if phase_before == "POST_STOP":
            self._send_stop_locked()
            if self._delivery_stop_at == 0.0:
                self._delivery_stop_at = now
                self._message = "物块已推送到安全区；等待新鲜停车反馈后对停车点重定位"
                return
            if not self._stop_acknowledged_locked(now):
                return
            pose = DELIVERY_PUSH_RELOCALIZE_POSES.get((flow.zone, flow.target_type))
            if not pose:
                flow.phase = "REVERSE"
                self._delivery_stop_at = 0.0
                return
            self._delivery_push_pose = pose
            self._delivery_stop_at = 0.0
            self._issue_relocalize_locked(*pose, "DELIVERY_AFTER_RELOCALIZE", now)
            return
        obs = self._delivery_observation_locked(now, data)
        forward, lateral, angular = self._speed()
        guard_before = flow.square_osc_until
        push_frame_before = flow.push_last_sequence
        center_first_before = flow.center_first
        arrived_before = flow.safe_return_arrived
        approach_loss_before = (flow.approach_loss_status or {}).get('state')
        kind, vx, vy, wz, message = flow.step(
            now, obs, forward, lateral, angular, diagonal_speed=self._diagonal_speed())
        loss = flow.approach_loss_status
        if loss and loss['state'] != approach_loss_before:
            self._log("delivery_approach_loss", zone=flow.zone, target_type=flow.target_type,
                      before=phase_before, sequence=obs.sequence, vx=vx, decision=kind, **loss)
        if ("SAFE_REACQUIRE" in (phase_before, flow.phase)
                and (phase_before != flow.phase or arrived_before != flow.safe_return_arrived)):
            self._log("delivery_safe_reacquire", zone=flow.zone, before=phase_before, phase=flow.phase,
                      safe_candidates=obs.safe_box_candidates, visible=obs.visible, vision_ok=obs.vision_ok,
                      x_mm=obs.x, y_mm=obs.y, yaw_deg=obs.yaw_deg, heading_ok=obs.safe_heading_ok,
                      sequence=obs.sequence, wz=wz, decision=kind, detail=message)
        if center_first_before is None and flow.center_first is not None:
            self._log("delivery_order_selected", zone=flow.zone, center_first=flow.center_first,
                      x_mm=obs.x, y_mm=obs.y)
        if (phase_before in ("HOME_HEADING", "WAIT_CENTER", "CENTER", "WAIT_CENTER_APPROACH", "CENTER_APPROACH")
                and flow.phase in ("CENTER_APPROACH", "WAIT_CENTER", "WAIT_SQUARE", "WAIT_FACE")
                and (phase_before != flow.phase or kind == "stop")):
            self._log("delivery_vision_handoff", zone=flow.zone, phase_from=phase_before,
                      phase_to=flow.phase, x_mm=obs.x, y_mm=obs.y, yaw_deg=obs.yaw_deg,
                      safe_area_fraction=obs.safe_box_area_fraction, safe_top_fraction=obs.safe_top_fraction,
                      detection_sequence=obs.sequence, frame_age_ms=obs.detection_age_ms, detail=message)
        if phase_before == "SQUARE" and guard_before != flow.square_osc_until:
            self._log("delivery_square_guard", zone=flow.zone, target_type=flow.target_type,
                      active=flow.square_osc_until is not None, duration_s=flow.square_osc_duration,
                      decision=kind, wz=wz, detail=message)
        if phase_before in ("PUSH", "PUSH_LOSS_WAIT") and (
                phase_before != flow.phase or flow.push_last_sequence != push_frame_before):
            event = "delivery_push_decision" if phase_before != flow.phase else "delivery_push_observation"
            self._log(event, zone=flow.zone, target_type=flow.target_type,
                      before=phase_before, phase=flow.phase, sequence=obs.sequence,
                      decision=kind, detail=message, safe_top_fraction=obs.safe_top_fraction,
                      middle_top_fraction=obs.middle_top_fraction, detection_frame_age_ms=obs.detection_age_ms,
                      missing_frames=flow.push_missing_frames, **(flow.push_projection or {}))
        # Dispatch the shared PC decisions directly. An RDK-only reversal STOP
        # used to add a brake/wait cycle on every sign change, absent on PC.
        if phase_before in ("SQUARE", "WAIT_SQUARE") and (
                now >= self._delivery_square_log_at or flow.phase != "SQUARE"):
            self._delivery_square_log_at = now + .5
            self._log("delivery_square", mode=self._config["delivery"]["alignment_mode"],
                      source=flow.square_feature_source, sequence=obs.line_feature_sequence,
                      phase=flow.phase, vy=vy, wz=wz, decision=kind, detail=message,
                      frame_age_ms=obs.line_age_ms, detection_frame_age_ms=obs.detection_age_ms,
                      camera_sequence=obs.line_feature_sequence, detection_sequence=obs.sequence)
        pose = square_relocalization_pose(flow, phase_before, kind)
        if pose is not None and flow.square_relocalize_rejected:
            odom = self._fresh_odom(now)
            if (odom is None or not odom.get("flags", 0) & 4
                    or not (0 <= odom["x_mm"] <= 3000 and 0 <= odom["y_mm"] <= 3000)
                    or not math.isfinite(odom["yaw_deg"])):
                self._fail_locked("再次方正后缺少可信场地里程计")
                return
            self._log("delivery_square_relocalize_skipped", reason="rejected_this_delivery")
            self._send_stop_locked(force=True)
            flow.fault_recovery_stop_at = now
            return
        elif pose is not None:
            self._send_stop_locked(force=True)
            self._stage = "DELIVERY_SQUARE_STOP"
            self._stage_started = now
            self._message = "视觉方正完成；确认停车后按己方安全区中心重定位"
            self._log("delivery_square_relocalize_wait_stop", pose=pose, next_phase=flow.phase)
            return
        self._message = message
        if kind == "velocity":
            self._send_velocity_locked(vx, vy, wz)
        elif kind == "stop":
            if flow.phase in ("WAIT_RELEASE", "WAIT_RELEASE_AFTER_PUSH"):
                self._send_stop_locked(force=True)
                self._delivery_release_stop_at = now
            else:
                self._send_stop_locked(force=flow.phase in ("WAIT_CENTER", "WAIT_HEADING", "WAIT_FACE", "WAIT_SQUARE", "WAIT_PUSH", "POST_STOP", "DONE",
                                                           "GREEN_RECHECK", "GREEN_REJECT_OPEN", "SAFE_REACQUIRE",
                                                           "PUSH_RECOVERY_BACKOFF", "PUSH_RECOVERY_OPEN"))
            if flow.phase == "POST_STOP":
                self._delivery_stop_at = now
        elif kind == "release":
            if self._delivery_release_stop_at is None:
                self._send_stop_locked(force=True)
                self._delivery_release_stop_at = now
                return
            if (now - self._delivery_release_stop_at < DELIVERY_RELEASE_STOP_MIN_S
                    or not self._stop_acknowledged_locked(now)):
                self._message = "等待张爪前停车确认（0x81）和50毫秒间隔"
                return
            next_stage = "DELIVERY_RELEASED_AFTER_PUSH" if flow.phase == "RELEASE_AFTER_PUSH" else "DELIVERY_RELEASED"
            self._issue_action_locked(protocol.ACTION_GRIPPER_OPEN_BIG, 0, next_stage, now)
        elif kind in ("green_camera_down", "green_camera_up"):
            down = kind == "green_camera_down"
            self._set_camera_locked(self._config["camera"]["down_ddeg" if down else "up_ddeg"], now)
            if self._camera_seq is not None:
                inspection = self._config["inspection"]
                flow.green_recheck_camera_sent(now, down=down,
                    settle_s=inspection["settle_s"] if down else CAMERA_UP_SETTLE_S, vote_s=inspection["vote_s"])
                if not down:
                    result, counts = flow.green_recheck_result
                    self._log("delivery_green_recheck", result=result, counts=counts, frames=flow.green_recheck_frames)
        elif kind == "green_reject_open":
            self._issue_action_locked(protocol.ACTION_GRIPPER_OPEN_SMALL, 0, "DELIVERY_GREEN_REJECT_OPENED", now)
        elif kind == "pre_push_backoff":
            self._issue_move_locked(flow.PRE_PUSH_BACKOFF_MM, 1800, -vx,
                                    "DELIVERY_PRE_PUSH_BACKOFF_DONE", now)
        elif kind == "green_reject_backoff":
            self._issue_move_locked(flow.GREEN_REJECT_BACKOFF_MM, 1800, -vx, "DELIVERY_GREEN_REJECT_BACKED", now)
        elif kind == "push_recovery_action":
            action = protocol.ACTION_GRIPPER_OPEN_BIG if flow.phase == "PUSH_RECOVERY_OPEN" else 8
            self._issue_action_locked(action, 0, "DELIVERY_PUSH_RECOVERY_PACKED_DONE", now)
        elif kind == "push_recovery_move":
            self._issue_move_locked(flow.PUSH_RECOVERY_MOVES_MM[flow.phase], 1800, -vx,
                                    "DELIVERY_PUSH_RECOVERY_PACKED_DONE", now)
        elif kind == "retry_delivery_search":
            self._delivery_flow = None
            self._held_item_class = None
            self._held_green_count = 0
            self._log("delivery_push_retry", mode=self._target_mode, round=self._completed_deliveries + 1)
            self._begin_block_flow_locked(self._target_mode, now, camera_ddeg=self._config["camera"]["block_ddeg"])
        elif kind == "retry_green":
            self._delivery_flow = None
            self._held_item_class = None
            self._held_green_count = 0
            self._log("delivery_green_retry", round=self._completed_deliveries + 1)
            self._begin_block_flow_locked("GREEN", now, camera_ddeg=self._config["camera"]["block_ddeg"])
        elif kind == "post_wait":
            self._send_stop_locked()
        elif kind == "done":
            self._send_stop_locked()
            self._delivery_flow = None
            self._held_item_class = None
            self._held_green_count = 0
            self._completed_deliveries += 1
            mode = competition_search_mode(
                self._completed_deliveries, self._config["allow_black_blocks"],
                material_only=self._config.get("material_only_after_first", False))
            self._begin_block_flow_locked(mode, now)
        elif kind == "recover":
            if not self._retry_held_delivery_locked(now, message):
                self._fail_locked(message + "；未满足自动恢复条件")
        elif kind == "fault":
            if not self._retry_held_delivery_locked(now, message):
                self._fail_locked(message)
        # State6 phases use fresh odometry during center/heading/lateral/exit. Keep
        # observations current; the SafeDeliveryFlow owns the actual thresholds.

    def _resume_delivery_exit_locked(self, message: str) -> None:
        flow = self._delivery_flow
        flow.phase = "REVERSE"
        flow.reverse_started = None
        flow.turn_last_yaw = None
        flow.turn_clockwise = 0.0
        self._stage = "DELIVERY_RUN"
        self._delivery_stop_at = 0.0
        self._message = message

    def _tick_center_recovery_locked(self, now: float, data: dict) -> None:
        flow = self._center_flow
        if flow is None:
            return
        vision_ok = self._vision_fresh(now, data)
        width, height = self._dimensions(data)
        odom = self._fresh_odom(now)
        heading_zone = (safe_zone_for_heading(float(odom["yaw_deg"]))
                        if odom is not None and odom.get("flags", 0) & 4 else None)
        detections = heading_filtered_detections(data, heading_zone) if vision_ok else []
        center = None
        boxes = {}
        safe_centers = {}
        dividers = []
        for det in detections:
            if not isinstance(det, dict) or (box := valid_box(det)) is None:
                continue
            class_name = det.get("class_name")
            cx = (box[0] + box[2]) * .5 * 1280.0 / width
            if class_name == "Center":
                center = (cx, max(center[1] if center else 0.0, box[3] / height))
                boxes[class_name] = box
            elif class_name == heading_zone and heading_zone is not None:
                safe_centers[class_name] = cx
                boxes[class_name] = box
            elif class_name == "MIDDLE":
                dividers.append((cx, box))
        zone = flow.target_zone or min(safe_centers, default=None,
                                       key=lambda name: (abs(safe_centers[name] - 640), name != "SAFE_RED"))
        safe_box = boxes.get(zone)
        middle = None
        if safe_box is not None:
            x1, x2 = safe_box[0] * 1280 / width, safe_box[2] * 1280 / width
            associated = [(cx, box) for cx, box in dividers if x1 <= cx <= x2]
            if associated:
                middle, boxes["MIDDLE"] = min(associated, key=lambda entry: abs(entry[0] - 640))
        phase = flow.phase.removeprefix("WAIT_")
        obs = CenterReturnObservation(
            odom_ok=odom is not None,
            x=float(odom.get("x_mm", 1500)) if odom else 1500,
            y=float(odom.get("y_mm", 1500)) if odom else 1500,
            yaw_deg=float(odom.get("yaw_deg", 0)) if odom else 0,
            vision_ok=vision_ok, sequence=data.get("inference_sequence"),
            center_visible=center is not None, center_cx=center[0] if center else 640,
            center_bottom=center[1] if center else 0,
            safe_visible=flow.target_zone in safe_centers, safe_cx=safe_centers.get(flow.target_zone, 640),
            safe_red_visible="SAFE_RED" in safe_centers, safe_red_cx=safe_centers.get("SAFE_RED", 640),
            safe_blue_visible="SAFE_BLUE" in safe_centers, safe_blue_cx=safe_centers.get("SAFE_BLUE", 640),
            middle_visible=middle is not None, middle_cx=middle if middle is not None else 640,
            relocalize_result=self._last_relocalize,
        )
        forward, lateral, angular = self._speed()
        kind, vx, vy, wz, message = flow.step(
            now, obs, forward, lateral, angular, diagonal_speed=self._diagonal_speed())
        if phase in ("SPIN_SEARCH", "ODOM_CENTER", "CENTER_CONFIRM_ALIGN", "CENTER_CONFIRM_HOLD", "APPROACH_CENTER"):
            self._set_vision_target_locked(data, "Center", boxes.get("Center"))
        elif phase == "ALIGN_SAFE" and flow.target_zone:
            class_name = "MIDDLE" if middle is not None else flow.target_zone
            self._set_vision_target_locked(data, class_name, boxes.get(class_name))
        self._message = f"状态5恢复：{message}"
        if kind == "velocity":
            self._send_velocity_locked(vx, vy, wz)
        elif kind == "stop":
            self._send_stop_locked(force=flow.phase == "RELOCALIZE")
            if flow.phase == "RELOCALIZE":
                self._center_relocalize_stop_sent = True
        elif kind == "wait":
            pass
        elif kind == "relocalize":
            if not self._center_relocalize_stop_sent:
                self._send_stop_locked(force=True)
                self._center_relocalize_stop_sent = True
                return
            if not self._stop_acknowledged_locked(now):
                self._message = "回中心后等待新鲜空闲反馈再重定位"
                return
            target_yaw = 270.0 if flow.target_zone == "SAFE_BLUE" else 90.0
            self._issue_relocalize_locked(1500, 1500, int(target_yaw * 1000), "CENTER_RELOCALIZED", now)
            flow.mark_relocalize_sent(self._pending["seq"], now)
        elif kind in ("done", "relocalize_skipped"):
            mode = self._resume_mode or "GREEN"
            self._center_flow = None
            self._last_relocalize = None
            self._begin_block_flow_locked(mode, now)
            if kind == "relocalize_skipped":
                self._message = "STM32拒绝中心重定位，保留原场地位姿并恢复搜寻"
        elif kind == "fault":
            self._fail_locked(message)

    def _track_search_yaw_locked(self, now: float, turning: bool) -> bool:
        if self._flow is None or self._flow.phase in ("WAIT_FINAL_ALIGN", "MEASURE"):
            self._search_lap.reset()
            return False
        swept = self._search_lap.observe(now, self._odom_at, self._fresh_odom(now))
        if (turning and self._flow.phase in ("SEARCH", "ALIGN", "FINAL_ALIGN")
                and abs(swept) >= 360.0):
            self._log("search_camera_full_turn", mode=self._target_mode, swept_deg=swept, phase=self._flow.phase)
            camera = self._config["camera"]
            at_park = self._flow.parked_for_capture
            target = "up_ddeg" if at_park or self._camera_angle_ddeg == camera["block_ddeg"] else "block_ddeg"
            if at_park:
                self._log("block_park_search_exhausted", mode=self._target_mode)
            previous = self._target_mode
            next_mode = competition_search_after_lap(previous, self._completed_deliveries,
                                                     self._config["allow_black_blocks"])
            if next_mode != previous:
                self._target_mode = next_mode
                self._log("block_search_fallback", round=self._completed_deliveries + 1,
                          previous_mode=previous, mode=next_mode)
            self._begin_search_camera_locked(now, target)
            return True
        return False

    def _begin_search_camera_locked(self, now: float, target: str, *, resume_final_align=False) -> None:
        self._search_camera_target = target
        self._search_camera_resume_final_align = resume_final_align
        self._stage = "BLOCK_SEARCH_CAMERA_STOP"
        self._send_stop_locked(force=True)
        self._search_lap.reset()
        self._vision_target = None
        self._tracker.reset()
        self._message = "找块切换视角：等待停车确认"
        self._log("search_camera_switch", target=target)

    def _tick_search_camera_locked(self, now: float, data: dict) -> None:
        if self._stage == "BLOCK_SEARCH_CAMERA_STOP":
            if self._stop_seq is None:
                self._send_stop_locked(force=True)
                return
            if not self._stop_acknowledged_locked(now):
                return
            self._stage = "BLOCK_SEARCH_CAMERA_SEND"
        if self._stage == "BLOCK_SEARCH_CAMERA_SEND":
            self._set_camera_locked(self._config["camera"][self._search_camera_target], now)
            if self._camera_seq is None:
                return
            self._search_camera_ready_at = now + CAMERA_UP_SETTLE_S
            self._stage = "BLOCK_SEARCH_CAMERA_WAIT"
        ready = self._search_camera_ready_at
        if now < ready or not self._vision_fresh(now, data) or detection_capture_monotonic(data) <= ready:
            self._message = "找块切换视角：等待稳定250ms后的新画面"
            return
        self._resume_block_search_locked(now)
        if self._search_camera_resume_final_align:
            self._flow.parked_for_capture = True
            self._flow.phase = "FINAL_ALIGN"
            self._message = "停车后已切至物块视角，开始二次对准"
        else:
            self._flow.phase = "SEARCH"
            self._message = "已切换找块视角，继续旋转搜索"

    @staticmethod
    def _wrap(angle: float) -> float:
        return (float(angle) + 180.0) % 360.0 - 180.0

    @staticmethod
    def _dimensions(data):
        try:
            width, height = int(data.get("width", 1280)), int(data.get("height", 720))
            return (width, height) if width > 0 and height > 0 else (1280, 720)
        except (TypeError, ValueError):
            return 1280, 720

    def _vision_fresh(self, now: float, data: dict) -> bool:
        if str(data.get("status", "")) != "running":
            return False
        try:
            updated = float(data.get("updated_monotonic", 0.0))
            captured = detection_capture_monotonic(data)
            return (updated > 0 and captured > 0
                    and 0 <= now - updated <= VISION_MAX_AGE_S
                    and 0 <= now - captured <= VISION_MAX_AGE_S) and \
                self._dimensions(data) == (1280, 720)
        except (TypeError, ValueError):
            return False

    def _fresh_odom(self, now: float) -> dict | None:
        if self._odom is None or now - self._odom_at > ODOM_MAX_AGE_S or not self._odom.get("valid"):
            return None
        try:
            if not all(math.isfinite(float(self._odom.get(key))) for key in ("x_mm", "y_mm", "yaw_deg")):
                return None
        except (TypeError, ValueError):
            return None
        return self._odom

    @staticmethod
    def _dominant_item(counts):
        green, black, _blue, orange = counts
        if orange:
            return "ORANGE"
        if black:
            return "BLACK"
        if green:
            return "GREEN"
        return None

    def _record_fault_locked(self, message: str, result: str) -> None:
        self._last_fault = {"time": datetime.now().astimezone().isoformat(timespec="milliseconds"),
                            "message": str(message), "result": result}
        self._log("latest_fault", **{k: v for k, v in self._last_fault.items() if k != "time"})

    def _search_fault_pose_locked(self, now):
        odom = self._fresh_odom(now)
        if (self._state == "RUNNING" and self._connected and self._local_control_claimed
                and self._protocol_armed_confirmed and self._pending is None and self._packed_request is None
                and odom is not None and odom.get("flags", 0) & 4
                and 0 <= odom["x_mm"] <= 3000 and 0 <= odom["y_mm"] <= 3000):
            return odom

    def _retry_search_locked(self, now, message):
        # These steps precede verified capture; do not replay a packed grab or release.
        stage = self._stage
        if (self._held_item_class or self._flow is None
                or not (stage in ("BLOCK_TRACK", "BLOCK_MEASURE")
                        or stage.startswith(("BLOCK_SEARCH_", "BLOCK_CAPTURE_TURN")))
                or self._search_fault_pose_locked(now) is None):
            return False
        try:
            self._send_stop_locked(force=True)
        except (OSError, ConnectionError, RuntimeError):
            return False
        self._stage = "BLOCK_FAULT_STOP"
        self._stage_started = self._search_fault_started = now
        self._record_fault_locked(message, "正在回中心续跑")
        self._log("search_fault_retry", phase=stage, mode=self._target_mode, round=self._completed_deliveries + 1)
        return True

    def _tick_search_fault_return_locked(self, now):
        odom = self._search_fault_pose_locked(now)
        if odom is None:
            self._fail_locked("找块故障恢复缺少有效场地里程计或控制权限")
            return
        if self._stage in ("BLOCK_FAULT_STOP", "BLOCK_FAULT_ARRIVED"):
            if not self._stop_acknowledged_locked(now):
                if now - self._stage_started >= SafeDeliveryFlow.FAULT_STOP_ACK_TIMEOUT_S:
                    self._fail_locked("找块故障恢复未收到匹配的空闲回执")
                return
            if self._stage == "BLOCK_FAULT_ARRIVED":
                self._last_fault = dict(self._last_fault, result="已回中心，继续原趟找块")
                self._log("search_fault_resumed", mode=self._target_mode, round=self._completed_deliveries + 1)
                self._begin_block_flow_locked(self._target_mode, now)
                return
            self._stage = "BLOCK_FAULT_DRIVE"
        if now - self._search_fault_started >= SafeDeliveryFlow.FAULT_RECOVERY_TIMEOUT_S:
            self._fail_locked("找块故障后里程计回中心超时")
            return
        forward, lateral, _ = self._speed()
        remaining, vx, vy = SafeDeliveryFlow.odom_fault_return_velocity(
            self._configured_delivery_zone_locked(), odom["x_mm"], odom["y_mm"], odom["yaw_deg"],
            forward, lateral, self._diagonal_speed())
        if remaining <= SafeDeliveryFlow.CENTER_TOLERANCE_MM:
            self._send_stop_locked(force=True)
            self._stage = "BLOCK_FAULT_ARRIVED"
            self._stage_started = now
        elif vx or vy:
            self._send_velocity_locked(vx, vy, 0)
            self._message = f"找块故障后用里程计回己方中心，剩余 {remaining:.0f} mm"
        else:
            self._fail_locked("找块故障后回中心速度不可用")

    def _square_fault_locked(self, now, message):
        self._log("delivery_square_relocalize_unconfirmed", stage=self._stage, detail=message,
                  odom=self._odom, feedback=self._last_relocalize)
        if self._delivery_flow is not None:
            self._delivery_flow.square_relocalize_rejected = True
        self._fail_locked(message)

    def _retry_held_delivery_locked(self, now, message, *, square_rejected=False):
        flow = self._delivery_flow
        odom = self._fresh_odom(now)
        if (self._state != "RUNNING" or not self._connected or not self._local_control_claimed
                or not self._protocol_armed_confirmed or self._pending is not None or self._packed_request is not None
                or not self._held_item_class or flow is None or not flow.can_retry_held_delivery()
                or (not square_rejected and self._stage != "DELIVERY_RUN")
                or odom is None or not odom.get("flags", 0) & 4
                or not (0 <= odom["x_mm"] <= 3000 and 0 <= odom["y_mm"] <= 3000)
                or not math.isfinite(odom["yaw_deg"])):
            return False
        phase = flow.phase
        try:
            self._send_stop_locked(force=True)
        except (OSError, ConnectionError, RuntimeError):
            return False
        if square_rejected:
            flow.square_relocalize_rejected = True
            self._stage = "DELIVERY_RUN"
            self._stage_started = now
        flow.begin_fault_return(now)
        self._record_fault_locked(message, "正在回中心续跑")
        self._log("delivery_fault_retry", phase=phase, attempt=flow.fault_recovery_count,
                  item=self._held_item_class, round=self._completed_deliveries + 1,
                  x_mm=odom["x_mm"], y_mm=odom["y_mm"], yaw_deg=odom["yaw_deg"])
        return True

    def _finish_fault_return_locked(self) -> None:
        if self._last_fault and self._last_fault["result"] == "正在回中心续跑":
            self._last_fault = dict(self._last_fault, result="已回中心，继续原趟送区")
            self._log("delivery_fault_resumed", attempt=self._delivery_flow.fault_recovery_count,
                      item=self._held_item_class, round=self._completed_deliveries + 1)

    def _queue_fault_center_locked(self, now, message, interrupted):
        if self._state != "RUNNING" or not self._local_control_claimed or not self._protocol_armed_confirmed:
            return False
        previous = getattr(self, "_fault_checkpoint", None)
        if previous is None:
            stage = interrupted or self._stage
            flow = self._delivery_flow
            mode = (self._resume_mode if self._center_flow is not None else self._target_mode) or "GREEN"
            outcome = "delivery" if self._held_item_class else "search"
            if flow is not None:
                outcome = flow.fault_resume_checkpoint(bool(self._held_item_class), release_inflight=stage in (
                    "DELIVERY_RELEASED", "DELIVERY_RELEASED_AFTER_PUSH", "DELIVERY_GREEN_REJECT_OPENED"))
            elif not self._search_started and stage.startswith("S1_") and stage != "S1_COMPLETE":
                outcome = "scatter"
            self._fault_checkpoint = dict(outcome=outcome, mode=mode)
            self._record_fault_locked(message, "等待停车与有效里程计，之后回中心续跑")
            self._log("flow_fault_checkpoint", stage=stage, outcome=outcome, mode=mode,
                      item=self._held_item_class, round=self._completed_deliveries + 1)
        else:
            self._log("fault_center_retry", reason=str(message), outcome=previous["outcome"])
        self._pending = self._completion = self._packed_request = None
        self._packed_retry_at = 0.0
        self._packed_busy_retries = 0
        self._recent_velocity_seqs.clear()
        self._stop_seq = None
        self._stage, self._stage_started = "BLOCK_FAULT_STOP", now
        self._fault_backoff_until = now + (1.0 if previous is not None else 0.0)
        self._message = "故障恢复：等待匹配停车回执与有效场地里程计"
        if self._connected:
            try:
                self._send_stop_locked(force=True)
            except (OSError, ConnectionError, RuntimeError) as exc:
                self._log("fault_center_stop_send_failed", error=str(exc))
        return True

    def _tick_checkpoint_return_locked(self, now):
        r = self._fault_checkpoint
        if not self._local_control_claimed or not self._protocol_armed_confirmed:
            self._fail_locked("故障恢复时控制权已解除", recover=False)
            return
        if not self._connected:
            self._message = "故障恢复：等待 STM32 网关连接"
            return
        odom = self._search_fault_pose_locked(now)
        if self._stage == "BLOCK_FAULT_DRIVE" and odom is None:
            self._queue_fault_center_locked(now, "回中心途中里程计失效", None)
            return
        if self._stage != "BLOCK_FAULT_DRIVE":
            if not self._stop_acknowledged_locked(now):
                if self._stop_seq is None or now - self._stage_started >= SafeDeliveryFlow.FAULT_STOP_ACK_TIMEOUT_S:
                    self._send_stop_locked(force=True)
                    self._stage_started = now
                return
            if odom is None or now < self._fault_backoff_until:
                self._message = "故障恢复：底盘已停，等待可用的场地里程计"
                return
            if self._stage == "BLOCK_FAULT_ARRIVED":
                remaining, _, _ = SafeDeliveryFlow.odom_fault_return_velocity(
                    self._configured_delivery_zone_locked(), odom["x_mm"], odom["y_mm"], odom["yaw_deg"], 0, 0, 0)
                if remaining <= SafeDeliveryFlow.CENTER_TOLERANCE_MM:
                    self._resume_fault_checkpoint_locked(now, r)
                    return
            self._stage, self._search_fault_started = "BLOCK_FAULT_DRIVE", now
            self._last_fault = dict(self._last_fault, result="正在回中心续跑")
        if now - self._search_fault_started >= SafeDeliveryFlow.FAULT_RECOVERY_TIMEOUT_S:
            self._queue_fault_center_locked(now, "故障后里程计回中心超时，停车后重试", None)
            return
        forward, lateral, _ = self._speed()
        remaining, vx, vy = SafeDeliveryFlow.odom_fault_return_velocity(
            self._configured_delivery_zone_locked(), odom["x_mm"], odom["y_mm"], odom["yaw_deg"],
            forward, lateral, self._diagonal_speed())
        if remaining <= SafeDeliveryFlow.CENTER_TOLERANCE_MM:
            self._send_stop_locked(force=True)
            self._stage, self._stage_started = "BLOCK_FAULT_ARRIVED", now
        elif vx or vy:
            self._send_velocity_locked(vx, vy, 0)
            self._message = f"故障后用里程计回己方中心，剩余 {remaining:.0f} mm"
        else:
            self._queue_fault_center_locked(now, "故障后回中心速度不可用", None)

    def _resume_fault_checkpoint_locked(self, now, r):
        outcome, mode = r["outcome"], r["mode"]
        if outcome == "delivery":
            if self._delivery_flow is None:
                self._start_delivery_locked(now, first=True)
            self._delivery_flow.resume_delivery_at_fault_center(now)
            self._delivery_release_stop_at = None
            self._stage, self._stage_started = "DELIVERY_RUN", now
            result = "已回中心，继续原趟送区"
        elif outcome == "scatter":
            self._departure_sprint = None
            self._departure_sweep = DepartureSweep()
            self._group_box = self._group_candidate = None
            self._group_last_seq = self._group_missing_since = None
            self._group_miss_count = 0
            self._set_camera_locked(self._config["camera"]["up_ddeg"], now)
            self._departure_camera_ready_at = now + DEPARTURE_CAMERA_SETTLE_S
            self._stage, self._stage_started = "S1_HEADING_SETTLE", now
            result = "已回中心，继续找群撞散"
        else:
            self._delivery_flow = self._center_flow = None
            self._held_item_class = None
            self._held_green_count = 0
            if outcome == "next_round":
                if "next_mode" not in r:
                    self._completed_deliveries += 1
                    r["next_mode"] = competition_search_mode(self._completed_deliveries, self._allow_black_blocks(),
                        material_only=self._config.get("material_only_after_first", False))
                mode = r["next_mode"]
            self._begin_block_flow_locked(mode, now)
            result = "已回中心，开始下一趟" if outcome == "next_round" else "已回中心，继续原趟找块"
        self._fault_checkpoint = None
        self._last_fault = dict(self._last_fault, result=result)
        self._log("flow_fault_resumed", outcome=outcome, mode=mode, round=self._completed_deliveries + 1)

    def _fail_locked(self, message: str, *, interrupted=None, recover=True) -> None:
        if interrupted is None:
            interrupted = (self._pending or {}).get("next_stage")
            if interrupted is None and self._completion is not None:
                interrupted = self._completion[1]
        if recover and self._queue_fault_center_locked(time.monotonic(), message, interrupted):
            return
        self._record_fault_locked(message, "已停止")
        self._state = "ERROR"
        self._stage = "流程暂停，需人工查看日志"
        self._message = str(message)
        self._clear_flow_locked()
        if self._connected:
            try:
                self._gateway.stop()
                self._last_stop_sent = True
            except Exception:
                pass
        self._log("flow_error", message=str(message))


def read_json_file(path: str | Path) -> dict:
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError, TypeError):
        return {}

