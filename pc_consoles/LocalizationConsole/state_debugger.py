"""Competition State Machine Debugger (States 1 to 8) for LocalizationConsole.

Work in progress; placeholder actions are disabled. Reference geometry:
- Standard image coordinate system: CAMERA_WIDTH=1280, CAMERA_HEIGHT=720, CAMERA_CENTER_X=640.
- Horizontal error: error_x = target_x - 640 (right positive, left negative).
- Pixel-based visual alignment uses ±93.75 px for block targeting and ±140.625 px for safe-zone alignment.
- Spin duration is subject to STM32 firmware restrictions.
- Initial object parking uses a detection lower edge at 70% of image height.
- Full competition flow is not yet implemented or validated.
"""

from __future__ import annotations

import json
import math
import os
import threading
import time
import urllib.error
import urllib.request
from collections import Counter, deque
from datetime import datetime
from typing import Callable

from PySide6.QtCore import QPointF, QSettings, QTimer, Qt, Signal
from PySide6.QtGui import QColor, QFont
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QProgressBar,
    QPushButton,
    QSlider,
    QSizePolicy,
    QSpinBox,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from comm_client import CommClient
from motion_geometry import DEFAULT_DIAGONAL_SPEED_MM_S, DEFAULT_LATERAL_SPEED_MM_S
from green_flow import (GreenFlow, GreenObservation, SearchLap, DEPARTURE_ALIGNMENT_PX, GROUP_ALIGNMENT_PX,
                        block_target_classes, block_target_label,
                        BLOCK_TARGET_LABELS, competition_search_mode, competition_search_after_lap,
                        HEADING_ALIGNMENT_DEADBAND_DEG, ORANGE_TURN_TOLERANCE_DEG,
                        OrangeCaptureTurn, SearchEscapeTurn, VisualPID, alignment_wz, fine_alignment_speed)
from green_target_lock import GreenTargetLock, _distance as green_box_distance, _iou as green_box_iou
from target_safety import (filter_safe_zone_targets, safe_boxes, target_in_safe_zone,
                           detection_capture_age_ms, orange_search_detections)
from target_monitor import TargetMonitor, publish, publish_status
from distance_sampling import DistanceSampleDialog
from distance_model import DistanceModel, DistanceCalibrationError
from dense_objects import (departure_target_classes, DepartureSprint, DepartureSweep, DEPARTURE_SPRINT_STOP_LABELS,
                           capture_group_profile, dense_neighbor, departure_targets)
from roi_check import (roi_detection_summary, vote_single_green_timed, vote_any_block_timed, ROI_POLYGON,
                       inspection_detections, inspection_violation, INSPECTION_CONFIDENCE)
from safe_delivery_flow import (DeliveryPIDTuning, SafeDeliveryFlow, VISION_ALIGNMENT_MODES,
                               heading_filtered_detections, safe_zone_for_heading,
                               SQUARE_RELOCALIZE_CONFIRM_S, square_relocalization_pose, square_relocalized_odom)
from center_return_flow import CenterReturnFlow, CenterReturnObservation
from pathlib import Path
import statistics
from protocol_v02 import (
    ACTION_GRIPPER_OPEN_BIG,
    ACTION_GRIPPER_OPEN_SMALL,
    action_frame,
    move_distance_frame,
    relocalize_frame,
    servo_frame,
    stop_frame,
    velocity_frame,
)

# ==================== 老版 K230 核心几何与视觉标准参数 ====================

CAMERA_WIDTH = 1280
CAMERA_HEIGHT = 720
CAMERA_CENTER_X = CAMERA_WIDTH // 2  # 640 px (画面正中央基准线)
# Map convention is X right, Y up, and yaw CCW from +X. These headings point
# from each post-departure pose toward the field center (1500, 1500).
SCATTER_DIAGONAL_YAW = {1: 315.0, 2: 225.0, 3: 45.0, 4: 135.0}
SCATTER_ALIGN_DEADBAND_PX = DEPARTURE_ALIGNMENT_PX
FIELD_CENTER_MM = (1500.0, 1500.0)
SCATTER_GROUP_CONFIRM_FRAMES = 2
SCATTER_GROUP_MISS_FRAMES = 2
DEPARTURE_RELOCALIZE_POSITIONS_MM = {
    1: (1200, 1800),
    2: (1800, 1800),
    3: (1200, 1200),
    4: (1800, 1200),
}
VISION_REQUEST_WATCHDOG_S = 1.5
CAMERA_UP_SETTLE_S = 0.25  # 32端无摄像头舵机角度反馈，只保留短暂机械稳定估计
DEPARTURE_RELOCALIZE_ACK_TIMEOUT_S = 2.0
DELIVERY_PUSH_RELOCALIZE_ACK_TIMEOUT_S = 1.5
DELIVERY_RELEASE_STOP_MIN_S = 0.050
RELOCALIZE_ACK_RETRY_MAX = 5
VISION_MAX_AGE_MS = 1000.0  # 与 RDK /api/detections 的 stale 阈值一致
VISION_LOSS_HOLD_S = 0.5
DEPARTURE_CAMERA_DDEG = 1800
DEPARTURE_CAMERA_SETTLE_S = 0.30
# Poses use the centers of each half of the 660-mm outer safe-zone length
# (split at X=1500), 130 mm outward from the 360-mm outer edge.
DELIVERY_PUSH_RELOCALIZE_POSES = {
    ('SAFE_RED', 'MATERIAL'): (1335, 2510, 90_000),
    ('SAFE_RED', 'CASUALTY'): (1665, 2510, 90_000),
    ('SAFE_BLUE', 'CASUALTY'): (1335, 490, 270_000),
    ('SAFE_BLUE', 'MATERIAL'): (1665, 490, 270_000),
}
# Midpoint from field center Y=1500 to our field baseline Y=3000 / 0.
OWN_HALF_CENTER_MM = {'SAFE_RED': (1500.0, 2250.0), 'SAFE_BLUE': (1500.0, 750.0)}
OWN_HALF_CENTER_TOLERANCE_MM = 35.0

# 所有视觉对准统一使用 ±50px；状态1物块群常量保留独立入口，数值同步。
ALIGN_DEADBAND_PX = GreenFlow.ALIGN_PX
ALIGN_SETTLE_FRAMES = 2  # 连续 2 帧满足居中死区才判定对准完成

# 目标检测框下沿停车线，按用户截图估算，待实地校准。
TARGET_NEAR_CENTER_Y = round(CAMERA_HEIGHT * GreenFlow.PARK_FRACTION)  # 检测框下沿，图示估算初值
GRAB_DISTANCE_MULTIPLIER = 1.1
ORANGE_GRAB_DISTANCE_MULTIPLIER = 1.6
DENSE_SCATTER_DISTANCE_MULTIPLIER = 1.3
GRAB_RECOVERY_REVERSE_MM = 200
TARGET_NEAR_LINE_Y = (CAMERA_HEIGHT * 80) // 100  # 576 px (下沿 80% 极限停车位)

# 状态 5/8 安全区停车位 (老版标准)
SAFE_ZONE_NEAR_CENTER_Y = (CAMERA_HEIGHT * 37) // 100  # 266 px (安全区下 63%)
PUSH_SAFE_ZONE_NEAR_CENTER_Y = (CAMERA_HEIGHT * 45) // 100  # 324 px (推物块停车位下 55%)

# 状态 5/7 前方物块防推行 ROI (老版标准)
FRONT_BLOCK_ROI_X1 = 360
FRONT_BLOCK_ROI_Y1 = 552
FRONT_BLOCK_ROI_X2 = 1040
FRONT_BLOCK_ROI_Y2 = 620


# ==================== 视觉检测目标防抖锁定器 ====================


class TargetLock:
    """老版 K230 目标防抖锁定器：单帧锁定、多帧确认切目标、丢帧保护。"""

    def __init__(self, switch_confirm_frames: int = 2, reset_after_lost: int = 2):
        self.switch_confirm_frames = switch_confirm_frames
        self.reset_after_lost = reset_after_lost
        self.locked_box: tuple[float, float, float, float] | None = None
        self.locked_class: str | None = None
        self.pending_box: tuple[float, float, float, float] | None = None
        self.pending_frames = 0
        self.lost_frames = 0
        self.output_center_x: float | None = None
        self.output_center_y: float | None = None

    def reset(self) -> None:
        self.locked_box = None
        self.locked_class = None
        self.pending_box = None
        self.pending_frames = 0
        self.lost_frames = 0
        self.output_center_x = None
        self.output_center_y = None

    def update(self, candidates: list[dict]) -> dict | None:
        """更新并返回锁定的目标。"""
        if not candidates:
            self.lost_frames += 1
            if self.lost_frames >= self.reset_after_lost:
                self.reset()
            return None

        self.lost_frames = 0
        # 首次候选立即锁定
        if self.locked_box is None:
            c = candidates[0]
            self.locked_box = (c["x1"], c["y1"], c["x2"], c["y2"])
            self.locked_class = c.get("cls", "GREEN")
            self.output_center_x = (c["x1"] + c["x2"]) / 2.0
            self.output_center_y = (c["y1"] + c["y2"]) / 2.0
            return c

        # 在候选集中寻找最佳匹配
        best = None
        best_dist = 999999.0
        lx = (self.locked_box[0] + self.locked_box[2]) / 2.0
        ly = (self.locked_box[1] + self.locked_box[3]) / 2.0

        for c in candidates:
            cx = (c["x1"] + c["x2"]) / 2.0
            cy = (c["y1"] + c["y2"]) / 2.0
            d = math.hypot(cx - lx, cy - ly)
            if d < best_dist and d <= 140.0:  # step limit 140px
                best_dist = d
                best = c

        if best is not None:
            self.locked_box = (best["x1"], best["y1"], best["x2"], best["y2"])
            self.output_center_x = (best["x1"] + best["x2"]) / 2.0
            self.output_center_y = (best["y1"] + best["y2"]) / 2.0
            self.pending_frames = 0
            return best

        # 目标匹配丢失，进行新目标确认
        new_c = candidates[0]
        self.pending_frames += 1
        if self.pending_frames >= self.switch_confirm_frames:
            self.locked_box = (new_c["x1"], new_c["y1"], new_c["x2"], new_c["y2"])
            self.locked_class = new_c.get("cls", "GREEN")
            self.output_center_x = (new_c["x1"] + new_c["x2"]) / 2.0
            self.output_center_y = (new_c["y1"] + new_c["y2"]) / 2.0
            self.pending_frames = 0
            return new_c

        return None


# ==================== 状态机调试面板 ====================


class StateDebuggerWidget(QWidget):
    """8-State Debugger panel for Robocon Competition aligned with K230 codebase."""

    state_changed = Signal(int, str)
    sub_action_triggered = Signal(str)
    vision_result = Signal(object)
    state8_http_result = Signal(object)
    model_http_result = Signal(object)
    exposure_http_result = Signal(object)

    def __init__(self, comm: CommClient, parent: QWidget | None = None):
        super().__init__(parent)
        self.comm = comm
        self._state8_start_pose = None
        self._state8_status = {}
        self._state8_poll_pending = False
        self._state8_change_pending = False
        self._state8_configure_then_start = False
        self._state8_request_revision = 0
        self._model_request_pending = False
        self._model_switch_pending = False
        self._vision_supports_block_flow: bool | None = None
        self.current_state_id = 1  # 默认状态 1：找绿块
        self.active_action_name = "空闲就绪"
        self.target_lock = TargetLock()
        self._green_tracker = GreenTargetLock()
        self._excluded_green_count = 0
        self.monitor = TargetMonitor()
        self._monitor_observation = None
        self._monitor_sample_until = 0.0
        self._speed_provider = lambda: (300, DEFAULT_LATERAL_SPEED_MM_S, 45, DEFAULT_DIAGONAL_SPEED_MM_S)
        self._push_speed_provider = lambda: SafeDeliveryFlow.PUSH_SPEED_MM_S
        self.manual_motion_active = lambda: False
        self.release_manual_motion = lambda: None
        self.camera_command = None
        self._camera_target_ddeg = None
        self._departure_camera_ready_at = 0.0
        self._camera_command_angle_by_seq = {}
        self._camera_command_seq_order = deque()

        def _default_camera_preset(target):
            if target in ('block', '物块'):
                return 150
            elif target in (True, 'down', '低头'):
                return 158
            else:
                return 112

        self.camera_preset = _default_camera_preset

        # 视觉数据缓存（标准 1280x720 坐标系）
        self.vision_host = "192.168.1.100"
        self.vision_port = 8765
        self.target_x = float(CAMERA_CENTER_X)  # 默认在中央 640 px
        self.target_y = 400.0                   # 默认高度
        self.target_bottom_fraction = 0.0
        self._image_size = None
        self.target_class = "GREEN"
        self.target_valid = False               # 必须收到新鲜的真实检测结果
        self.error_x = 0                        # target_x - 640
        self.align_settle_count = 0             # 居中对齐连续帧计数
        self.near_settle_count = 0              # 停车位连续帧计数
        self._vision_busy = False
        self._vision_busy_since = 0.0
        self._vision_request_generation = 0
        self._vision_updated = 0.0
        self._vision_seq = None
        self._vision_healthy_until = 0.0
        self._delivery_vision_snapshot = None
        self._delivery_lab_profile = None
        self._delivery_lab_error = None
        self._vision_health_detail = '等待实时视觉检测'
        self._vision_last_request_ms = None
        self._vision_last_status = 'unknown'
        self._vision_last_age_ms = None
        self._green_flow = None
        self._green_stage = None
        self._green_model = None
        self._green_model_target = None
        self._green_capture_step_only = False
        self._green_capture_target_class = None
        self._green_capture_open_action = ACTION_GRIPPER_OPEN_SMALL
        self._green_expected = None
        self._green_busy_retry_count = 0
        self._green_retry_not_before = 0.0
        self._green_stage_started = 0.0
        self._green_samples = []
        self._green_sample_seq = None
        self._dense_scene = None
        self._latest_detection_sequence = None
        self._dense_votes = []
        self._green_scatter_done_for_lock = False
        self._green_scatter_lock_until = 0.0
        self._current_target_confidence = None
        self._green_search_lap = SearchLap()
        self._green_search_resume_mode = None
        self._scatter_stage = None
        self._scatter_group_stop_seq = None
        self._scatter_group = None
        self._scatter_filter_box = None
        self._scatter_odom_waiting = False
        self._scatter_vision_lost_since = None
        self._scatter_detection_at = 0.0
        self._scatter_miss_count = 0
        self._scatter_pending_group = None
        self._scatter_pending_frames = 0
        self._scatter_last_sequence = None
        self._scatter_busy_retry_not_before = 0.0
        self._scatter_busy_retry_count = 0
        self._scatter_sprint = None
        # Sequence IDs for STOP frames emitted as normal automation steps.
        # Their acknowledgements must not be mistaken for an operator stop.
        self._flow_stop_ack_deadlines = {}
        self._manual_action_wait = None
        self._manual_action_inflight = None
        self._departure_relocalize_target = None
        self._departure_relocalize_yaw_deg = None
        self._departure_relocalize_stop_generation = 0
        self._departure_relocalize_started = 0.0
        self._departure_relocalize_seq = None
        self._departure_relocalize_sent_at = None
        self._departure_relocalize_frame = None
        self._departure_relocalize_attempts = 0
        self._target_flow_mode = 'GREEN'
        self._green_stop_generation = 0
        self._green_align_stop_seq = None
        self._green_grab_distance = None
        self._green_capture_was_dense = False
        self._green_retry_scatter_class = None
        self._held_grab_distance = None
        self._held_single_green = False
        self._held_item_class = 'GREEN'
        self._held_search_mode = 'GREEN'
        self._recovery_hold_confirmed = False
        self._fault_display_stamp = ''
        self._held_green_count = 0
        self._delivery_zone = None
        self._delivery_zone_manual = False
        self._delivery_flow = None
        self._delivery_stage = None
        self._manual_material_stop_zone = None
        self._delivery_debug_phase = None
        self._delivery_camera_up_set = False
        self._delivery_busy_retry_count = 0
        self._delivery_release_stop_seq = None
        self._delivery_shift_stop_seq = None
        self._delivery_retry_not_before = 0.0
        self._delivery_relocalize_state = None
        self._delivery_relocalize_pose = None
        self._delivery_relocalize_seq = None
        self._delivery_relocalize_sent_at = None
        self._delivery_relocalize_frame = None
        self._delivery_relocalize_attempts = 0
        self._center_return_flow = None
        self._center_chained_delivery = False
        self._center_step_only = False
        self._center_step_phase = None
        self._center_waiting_idle = False
        self._center_wait_started = 0.0
        self._center_wait_generation = 0
        self._center_relocalize_stop_time = None
        self._center_relocalize_stop_generation = 0
        self._center_relocalize_frame = None
        self._center_relocalize_last_sent_at = None
        self._center_relocalize_attempts = 0
        self._is_macro_running = False
        self._state7_running = False
        self._state7_stage = None
        self._state7_completed_deliveries = 0
        self._move_expected = None
        self._safe_lock_box = None
        self._delivery_middle_x = None
        self.delivery_map = None
        self._roi_latest = None
        self._inspection_camera_seq = None
        self._inspection_camera_state = None
        self._inspection_result = None
        self._inspection_recovery_enabled = False
        self._inspection_frames = []
        self._inspection_box_frames = []
        self._inspection_last_seq = None
        self._inspection_settle_s = .2
        self._inspection_vote_s = .2
        self._camera_roi_requested = False
        self._inspection_settings = QSettings('RescueRobot', 'LocalizationConsole')
        self._manual_vision_pid = VisualPID(1.5, 0.25, 0.09)
        self._scatter_aim_pid = VisualPID(1.5, 0.25, 0.09)
        self._green_lock_box = None
        self._current_target_box = None
        self._pending_state_reset_seq = None
        self._packed_pending = None
        self._packed_late_terminal_expected = None
        self._packed_terminal = False
        self._confirmed_busy_rejection_seq = None
        self._recent_motion_tx = deque(maxlen=32)
        self._motion_generation = 0
        self._packed_terminal_motion_generation = 0
        self._last_action_feedback = None
        self._packed_feedback = None
        self._last_motion_feedback = None
        self._last_odom_feedback = None
        self._last_relocalize_result = None
        self._last_align_seq = None
        self.vision_result.connect(self._apply_vision_result)
        self.model_http_result.connect(self._on_model_http_result)
        self.comm.motion_command_sent.connect(self._on_motion_command_sent)
        self.comm.motion_state_received.connect(self._on_motion_feedback)
        self.comm.action_state_received.connect(self._on_packed_feedback)
        self.comm.odom_received.connect(self._on_packed_odom)
        self.comm.servo_state_received.connect(self._on_servo_feedback)
        self.comm.relocalize_result_received.connect(self._on_relocalize_result)
        self.comm.connected.connect(self._on_connection_feedback)

        # 运行状态控制
        self.is_continuous_spin = False         # 是否正在持续旋转搜寻
        self._continuous_spin_vision_lost_since = None
        self.is_closed_loop_align = False       # 是否正在闭环对准画面正中央
        self.is_closed_loop_approach = False    # 是否正在闭环前冲逼近停车位
        self._closed_loop_target_missing_since = None
        self._closed_loop_searching = False

        # 动作执行定时器 (20 Hz = 50ms)
        self.action_timer = QTimer(self)
        self._search_fault_return = None
        self.action_timer.timeout.connect(self._on_action_timer_tick)
        self.camera_timer = QTimer(self)
        self.camera_timer.setInterval(200)  # 保持目标角度，5 Hz
        self.camera_timer.timeout.connect(self._repeat_camera_target)
        self._action_remaining_ticks = 0
        self._action_cmd = ""
        self._active_vx = 0
        self._active_vy = 0
        self._active_wz = 0

        # 后台异步视觉拉取定时器 (10 Hz)
        self.vision_timer = QTimer(self)
        self.vision_timer.timeout.connect(self._poll_vision_detections)
        self.vision_timer.start(50)  # 采集不同推理帧时减少等待，仍限制同时仅一个请求

        self._setup_ui()
        self._update_vision_indicator()
        self._mark_unimplemented_controls()
        self._fit_controls_to_width()
        self.state8_http_result.connect(self._on_state8_http_result)
        self._state8_poll_timer = QTimer(self)
        self._state8_poll_timer.setInterval(1000)
        self._state8_poll_timer.timeout.connect(self._poll_state8_status)
        self._state8_poll_timer.start()
        self.status_publish_timer = QTimer(self)
        self.status_publish_timer.timeout.connect(self._publish_display_status)
        self.status_publish_timer.start(100)

    def _setup_ui(self) -> None:
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(4, 4, 4, 4)
        main_layout.setSpacing(3)

        # Style
        self.setStyleSheet(
            """
            QGroupBox {
                font-weight: bold;
                border: 1px solid #D2DFE8;
                border-radius: 8px;
                margin-top: 8px;
                padding-top: 10px;
                color: #1F3446;
                background-color: #FFFFFF;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 4px;
                color: #1F3446;
                font-size: 12px;
                font-weight: bold;
            }
            QPushButton {
                background-color: #F4F8FB;
                border: 1px solid #D2DFE8;
                border-radius: 6px;
                padding: 6px 8px;
                color: #1F3446;
                font-size: 11px;
                font-weight: 500;
            }
            QPushButton:hover {
                background-color: #E2E8F0;
                border-color: #C6D6E1;
            }
            QPushButton:pressed {
                background-color: #D2DFE8;
            }
            QLabel {
                color: #1F3446;
                font-size: 11px;
            }
            """
        )

        # ================= 1. 状态快速选择条 (1 ~ 8) =================
        sel_box = QGroupBox("选择当前进入的状态（状态 1 ～ 8）")
        sel_layout = QVBoxLayout(sel_box)
        sel_layout.setContentsMargins(6, 6, 6, 6)

        grid1 = QGridLayout()
        grid1.setSpacing(4)
        self.state_buttons: dict[int, QPushButton] = {}

        state_names = [
            (1, "1. 出发撞散"),
            (2, "2. 首趟找绿块与抓捕"),
            (3, "3. 找任意物块"),
            (4, "4. 送物块到安全区"),
            (5, "5. 回中心并重定位"),
            (6, "6. 里程计回己方半场送区"),
            (7, "7. 全流程自动循环"),
            (8, "8. RDK 本地决策全流程"),
        ]

        short_names = ['1 出发撞散', '2 找绿块', '3 找任意块', '4 送安全区', '5 回中心', '6 里程计送区', '7 全流程循环', '8 RDK本地全流程']
        for idx, (sid, sname) in enumerate(state_names):
            btn = QPushButton(short_names[idx])
            btn.setToolTip(sname)
            btn.setFixedHeight(28)
            btn.clicked.connect(lambda _, s=sid: self.select_state(s))
            r = idx // 4
            c = idx % 4
            grid1.addWidget(btn, r, c)
            self.state_buttons[sid] = btn

        sel_layout.addLayout(grid1)

        self.delivery_zone_bar = QFrame()
        self.delivery_zone_bar.setStyleSheet(
            'QFrame { background-color: #EEF4F8; border: 1px solid #C6D6E1; border-radius: 6px; }'
        )
        delivery_zone_layout = QHBoxLayout(self.delivery_zone_bar)
        delivery_zone_layout.setContentsMargins(5, 3, 5, 3)
        delivery_zone_layout.setSpacing(5)
        delivery_zone_layout.addWidget(QLabel('送区目标'))
        self.safe_red_btn = QPushButton('红色安全区')
        self.safe_red_btn.setMinimumHeight(30)
        self.safe_red_btn.setToolTip('选择红色安全区；状态2、3、4、5和链式送区共用')
        self.safe_red_btn.clicked.connect(lambda: self._choose_delivery_zone('SAFE_RED'))
        delivery_zone_layout.addWidget(self.safe_red_btn, 1)
        self.safe_blue_btn = QPushButton('蓝色安全区')
        self.safe_blue_btn.setMinimumHeight(30)
        self.safe_blue_btn.setToolTip('选择蓝色安全区；状态2、3、4、5和链式送区共用')
        self.safe_blue_btn.clicked.connect(lambda: self._choose_delivery_zone('SAFE_BLUE'))
        delivery_zone_layout.addWidget(self.safe_blue_btn, 1)
        self.delivery_zone_selection_label = QLabel('未选择')
        self.delivery_zone_selection_label.setMinimumWidth(90)
        self.delivery_zone_selection_label.setWordWrap(True)
        delivery_zone_layout.addWidget(self.delivery_zone_selection_label)
        sel_layout.addWidget(self.delivery_zone_bar)
        main_layout.addWidget(sel_box)
        self.shared_speed_label = QLabel("状态速度：100 mm/s | 转向上限：20 °/s")
        self.shared_speed_label.setWordWrap(True)
        main_layout.addWidget(self.shared_speed_label)
        self.latest_fault_label = QLabel('最近报错：暂无')
        self.latest_fault_label.setTextFormat(Qt.TextFormat.PlainText)
        self.latest_fault_label.setWordWrap(True)
        self.latest_fault_label.setStyleSheet('color: #ad4b00; padding: 3px 0;')
        main_layout.addWidget(self.latest_fault_label)
        self.vision_pid_check = QCheckBox('使用视觉 PID（取消勾选使用原瞄准）')
        self.vision_pid_check.setChecked(self._inspection_settings.value('vision/pid_enabled', False, type=bool))
        self.vision_pid_check.setToolTip('适用于一键流程和分步动作中的视觉瞄准。RDK 状态8使用同步的本地参数。')
        self.vision_pid_check.toggled.connect(
            lambda enabled: self._inspection_settings.setValue('vision/pid_enabled', enabled))
        main_layout.addWidget(self.vision_pid_check)
        self.parallel_square_check = QCheckBox('方正时提前边转边移（试验）')
        self.parallel_square_check.setChecked(
            self._inspection_settings.value('vision/parallel_square', False, type=bool))
        self.parallel_square_check.setToolTip(
            '新送区任务生效。取消勾选使用原方正策略；状态8随本地参数同步。')
        self.parallel_square_check.toggled.connect(
            lambda enabled: self._inspection_settings.setValue('vision/parallel_square', enabled))
        main_layout.addWidget(self.parallel_square_check)

        timing_row = QHBoxLayout()
        timing_row.addWidget(QLabel('低头稳定'))
        self.inspection_settle_spin = QDoubleSpinBox()
        self.inspection_settle_spin.setRange(.05, 5.0)
        self.inspection_settle_spin.setDecimals(2)
        self.inspection_settle_spin.setSingleStep(.05)
        self.inspection_settle_spin.setSuffix(' 秒')
        self.inspection_settle_spin.setToolTip('从发送低头命令开始计时；舵机没有物理到位反馈，请按实测设置。')
        self.inspection_settle_spin.setValue(self._inspection_settings.value('inspection/settle_seconds', .2, type=float))
        self.inspection_settle_spin.valueChanged.connect(lambda value: self._inspection_settings.setValue('inspection/settle_seconds', value))
        timing_row.addWidget(self.inspection_settle_spin)
        timing_row.addWidget(QLabel('识别投票'))
        self.inspection_vote_spin = QDoubleSpinBox()
        self.inspection_vote_spin.setRange(.05, 5.0)
        self.inspection_vote_spin.setDecimals(2)
        self.inspection_vote_spin.setSingleStep(.05)
        self.inspection_vote_spin.setSuffix(' 秒')
        self.inspection_vote_spin.setToolTip('采集不同推理帧投票；低头检查需至少 3 帧，少于 3 帧时结果为不确定。')
        self.inspection_vote_spin.setValue(self._inspection_settings.value('inspection/vote_seconds', .2, type=float))
        self.inspection_vote_spin.valueChanged.connect(lambda value: self._inspection_settings.setValue('inspection/vote_seconds', value))
        timing_row.addWidget(self.inspection_vote_spin)
        main_layout.addLayout(timing_row)

        # ================= 2. 视觉中心线与实时对准监视条 =================
        vis_box = QGroupBox("视觉对准（1280×720）")
        vis_layout = QVBoxLayout(vis_box)
        vis_layout.setContentsMargins(8, 6, 8, 6)
        vis_layout.setSpacing(4)
        self._allow_black = self._inspection_settings.value('vision/allow_black_blocks', True, type=bool)
        self.allow_black_check = QCheckBox('允许找黑块')
        self.allow_black_check.setChecked(self._allow_black)
        self.allow_black_check.setToolTip(
            '勾选后可主动找黑块并单独运送。取消勾选恢复旧规则。'
            '请停车后切换。RDK 实体键启动前请同步本地参数。')
        self.allow_black_check.toggled.connect(self._set_allow_black_blocks)
        vis_layout.addWidget(self.allow_black_check)
        self._material_only = self._inspection_settings.value('vision/material_only_after_first', False, type=bool)
        self.material_only_check = QCheckBox('首趟单绿后只抓绿块和黑块')
        self.material_only_check.setChecked(self._material_only)
        self.material_only_check.setToolTip('开启后，状态7/8第一趟仍只送单绿；后续只找绿块和黑块，'
                                         '低头识别到橙块即判无效。覆盖后续趟次的找黑块设置。'
                                         '请停车后切换，实体键启动前请同步RDK本地参数。')
        self.material_only_check.toggled.connect(self._set_material_only)
        vis_layout.addWidget(self.material_only_check)

        # Status row
        vis_row1 = QHBoxLayout()
        self.vis_target_label = QLabel("目标: [GREEN] | 坐标: (X: 640.0, Y: 400.0) | 误差 error_x: +0 px")
        self.vis_target_label.setStyleSheet("font-family: Consolas, monospace; font-weight: bold; font-size: 11px;")
        vis_row1.addWidget(self.vis_target_label)
        self.vis_target_label.setWordWrap(True)


        self.vis_align_badge = QLabel("已居中对准画面中央 (X=640)")
        self.vis_align_badge.setStyleSheet(
            "background-color: #DEF7EC; color: #03543F; border: 1px solid #84E1BC; "
            "border-radius: 4px; padding: 2px 8px; font-weight: bold; font-size: 11px;"
        )
        vis_layout.addLayout(vis_row1)
        vis_layout.addWidget(self.vis_align_badge)

        # Visual Alignment Slider / Coordinate Display
        vis_row2 = QHBoxLayout()
        vis_row2.addWidget(QLabel("左边缘(0px)"))

        self.align_slider = QSlider(Qt.Horizontal)
        self.align_slider.setRange(0, CAMERA_WIDTH)
        self.align_slider.setValue(CAMERA_CENTER_X)
        self.align_slider.setStyleSheet(
            """
            QSlider::groove:horizontal {
                height: 8px;
                background: #E2E8F0;
                border-radius: 4px;
            }
            QSlider::sub-page:horizontal {
                background: #C6D6E1;
                border-radius: 4px;
            }
            QSlider::handle:horizontal {
                background: #236A85;
                border: 2px solid #FFFFFF;
                width: 16px;
                margin-top: -4px;
                margin-bottom: -4px;
                border-radius: 8px;
            }
            """
        )
        self.align_slider.valueChanged.connect(self._on_align_slider_changed)
        vis_row2.addWidget(self.align_slider, 1)

        vis_row2.addWidget(QLabel("右边缘(1280px)"))
        vis_layout.addLayout(vis_row2)

        # Quick test target buttons
        vis_row3 = QGridLayout()
        btn_set_center = QPushButton("模拟：中央 640")
        btn_set_center.setFixedHeight(22)
        btn_set_center.clicked.connect(lambda: self.set_target_pos(640, 400, "GREEN"))
        vis_row3.addWidget(btn_set_center, 0, 0)

        btn_set_left = QPushButton("模拟：偏左 360")
        btn_set_left.setFixedHeight(22)
        btn_set_left.clicked.connect(lambda: self.set_target_pos(360, 400, "GREEN"))
        vis_row3.addWidget(btn_set_left, 0, 1)

        btn_set_right = QPushButton("模拟：偏右 920")
        btn_set_right.setFixedHeight(22)
        btn_set_right.clicked.connect(lambda: self.set_target_pos(920, 400, "GREEN"))
        vis_row3.addWidget(btn_set_right, 1, 0)

        btn_set_edge = QPushButton("模拟：左边缘 80")
        btn_set_edge.setFixedHeight(22)
        btn_set_edge.clicked.connect(lambda: self.set_target_pos(80, 400, "GREEN"))
        vis_row3.addWidget(btn_set_edge, 1, 1)

        vis_layout.addLayout(vis_row3)
        for row in (vis_row2, vis_row3):
            for i in range(row.count()):
                widget = row.itemAt(i).widget()
                if widget:
                    widget.hide()
        monitor_row = QHBoxLayout()
        monitor_row.addWidget(QLabel('监视目标'))
        self.monitor_select = QComboBox()
        for label, value in [('不选择', ''), ('绿色物块', 'GREEN'), ('黑色物块', 'BLACK'),
                             ('橙色物块', 'ORANGE'), ('蓝色物块', 'BLUE'),
                             ('红色安全区', 'SAFE_RED'), ('蓝色安全区', 'SAFE_BLUE'),
                             ('地图中心点', 'Center'), ('安全区隔离带', 'MIDDLE')]:
            self.monitor_select.addItem(label, value)
        self.monitor_select.currentIndexChanged.connect(self._monitor_changed)
        monitor_row.addWidget(self.monitor_select, 1)
        vis_layout.addLayout(monitor_row)
        model_row = QHBoxLayout()
        model_row.addWidget(QLabel('RDK推理模型'))
        self.rdk_model_combo = QComboBox()
        self.rdk_model_combo.setMinimumContentsLength(17)
        self.rdk_model_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        model_row.addWidget(self.rdk_model_combo, 1)
        self.rdk_model_refresh_btn = QPushButton('刷新')
        self.rdk_model_refresh_btn.setMinimumWidth(46)
        self.rdk_model_refresh_btn.clicked.connect(lambda: self._request_rdk_models())
        model_row.addWidget(self.rdk_model_refresh_btn)
        self.rdk_model_apply_btn = QPushButton('切换')
        self.rdk_model_apply_btn.setMinimumWidth(46)
        self.rdk_model_apply_btn.clicked.connect(self._select_rdk_model)
        self.rdk_model_apply_btn.setEnabled(False)
        model_row.addWidget(self.rdk_model_apply_btn)
        vis_layout.addLayout(model_row)
        self.rdk_model_status = QLabel('未读取模型；停车后刷新，切换成功会保存在RDK')
        self.rdk_model_status.setWordWrap(True)
        vis_layout.addWidget(self.rdk_model_status)
        exposure_row = QHBoxLayout()
        self.exposure_manual_check = QCheckBox('USB 手动曝光')
        self.exposure_manual_check.setToolTip('取消勾选恢复自动曝光；点应用后生效。')
        exposure_row.addWidget(self.exposure_manual_check)
        self.exposure_slider = QSlider(Qt.Horizontal)
        self.exposure_value = QLabel('— ms')
        self.exposure_slider.valueChanged.connect(lambda value: self.exposure_value.setText(f'{value/10:.1f} ms'))
        self.exposure_manual_check.toggled.connect(self._update_exposure_controls)
        exposure_row.addWidget(self.exposure_slider, 1)
        exposure_row.addWidget(self.exposure_value)
        self.exposure_refresh_btn = QPushButton('读取')
        self.exposure_refresh_btn.clicked.connect(lambda: self._request_camera_exposure())
        exposure_row.addWidget(self.exposure_refresh_btn)
        self.exposure_apply_btn = QPushButton('应用')
        self.exposure_apply_btn.clicked.connect(lambda: self._request_camera_exposure(apply=True))
        exposure_row.addWidget(self.exposure_apply_btn)
        vis_layout.addLayout(exposure_row)
        self.exposure_status = QLabel('点读取查看 RDK 当前 USB 曝光')
        self.exposure_status.setWordWrap(True)
        vis_layout.addWidget(self.exposure_status)
        self._exposure_pending = False
        self._exposure_host = None
        self.exposure_http_result.connect(self._apply_exposure_result)
        self._update_exposure_controls()
        self.monitor_label = QLabel('请选择监视目标；下沿百分比从画面顶部计算')
        self.monitor_label.setWordWrap(True)
        vis_layout.addWidget(self.monitor_label)
        self.sample_btn = QPushButton('打开单目距离采样')
        self.sample_btn.setMinimumHeight(28)
        self.sample_btn.clicked.connect(self._open_distance_sampling)
        vis_layout.addWidget(self.sample_btn)
        vis_box.setMinimumHeight(vis_box.sizeHint().height())
        main_layout.addWidget(vis_box)

        # ================= 3. 状态详情堆叠窗口 (7个专属子面板) =================
        self.stack = QStackedWidget()
        # Keep a state panel at its content height. Ignored/Expanding here makes
        # short descriptions absorb the whole side-panel viewport as blank space.
        self.stack.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Maximum)
        self.stack.addWidget(self._create_state1_panel())
        self.stack.addWidget(self._create_state2_panel())
        self.stack.addWidget(self._create_state3_panel())
        self.stack.addWidget(self._create_state4_panel())
        self.stack.addWidget(self._create_state5_panel())
        self.stack.addWidget(self._create_state6_panel())
        self.stack.addWidget(self._create_state7_panel())
        state8_panel = self._create_state8_panel()
        self.stack.addWidget(state8_panel)
        for i in range(self.stack.count()):
            panel = self.stack.widget(i)
            panel.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Maximum)
            if panel is state8_panel:
                # State 8 already has its own two button rows. The flat layout
                # below only extracts widgets and would discard both rows.
                continue
            old = panel.layout()
            items = []
            while old.count():
                item = old.takeAt(0)
                if item.widget():
                    items.append(item.widget())
            grid = QGridLayout()
            grid.setSpacing(3)
            old.setContentsMargins(5, 4, 5, 4)
            if items and isinstance(items[0], QLabel):
                info = items.pop(0)
                info.setWordWrap(True)
                info.setMinimumWidth(0)
                info.setMinimumHeight(0)
                info.setMaximumHeight(min(info.maximumHeight(), 58))
                info.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Maximum)
                info.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
                old.addWidget(info)
            button_index = 0
            for widget in items:
                if isinstance(widget, QPushButton):
                    full = widget.text()
                    widget.setToolTip(full + ('\n' + widget.toolTip() if widget.toolTip() else ''))
                    widget.setText(full.split(' (')[0].split('（')[0].strip())
                    grid.addWidget(widget, button_index // 2, button_index % 2)
                    button_index += 1
                else:
                    # State 6 now includes an algorithm QComboBox; keep controls
                    # in the panel layout instead of treating every widget as a button.
                    old.addWidget(widget)
            if button_index:
                old.addLayout(grid)
        main_layout.addWidget(self.stack)

        # ================= 4. 底部状态指示条与单步控制 =================
        ctrl_box = QFrame()
        ctrl_box.setStyleSheet("background-color: #F8FAFC; border: 1px solid #D2DFE8; border-radius: 6px; padding: 4px;")
        ctrl_layout = QVBoxLayout(ctrl_box)
        ctrl_layout.setContentsMargins(6, 4, 6, 4)
        ctrl_layout.setSpacing(4)

        # Status text
        self.status_line = QLabel("当前状态: [状态 2：首趟找绿块] | 子动作: [空闲就绪]")
        self.status_line.setStyleSheet("color: #236A85; font-weight: bold; font-size: 12px;")
        ctrl_layout.addWidget(self.status_line)
        self.departure_relocalize_status = QLabel('出发点重定位：尚未执行')
        self.departure_relocalize_status.setWordWrap(True)
        self.departure_relocalize_status.setStyleSheet(
            'color: #496579; background-color: #EEF4F8; border-radius: 4px; '
            'font-size: 10px; padding: 3px 6px;'
        )
        ctrl_layout.addWidget(self.departure_relocalize_status)

        # Step buttons row
        btn_row = QHBoxLayout()
        self.prev_btn = QPushButton("上一状态")
        self.prev_btn.clicked.connect(self._step_prev_state)
        btn_row.addWidget(self.prev_btn)

        self.abort_btn = QPushButton("停止动作 / 急停 (IDLE)")
        self.abort_btn.setStyleSheet("background-color: #FEE2E2; color: #DC2626; font-weight: bold;")
        # clicked(bool=False) must not bind that bool to send_stop=False.
        self.abort_btn.clicked.connect(lambda: self.stop_all_actions())
        btn_row.addWidget(self.abort_btn)

        self.next_btn = QPushButton("下一状态")
        self.next_btn.clicked.connect(self._step_next_state)
        btn_row.addWidget(self.next_btn)

        ctrl_layout.addLayout(btn_row)
        main_layout.addWidget(ctrl_box)

        self._update_delivery_zone_buttons()
        self.select_state(1)

    def select_state(self, state_id: int, preserve_state7: bool = False) -> None:
        """Switch active state 1~8."""
        if state_id not in self.state_buttons:
            self.status_line.setText(f'无效状态编号: {state_id}；当前仅有状态1～8')
            return
        if state_id != 8 and self.current_state_id == 8 and self.comm.remote_control_owner:
            self.status_line.setText('RDK 本地状态8仍持有底盘；先停车并“退出本地接管”后再切换状态')
            return
        if state_id != 8:
            self._state8_configure_then_start = False
        preserve = bool(preserve_state7 and self._state7_running)
        if not preserve and state_id != self.current_state_id:
            pc_motion_active = bool(
                self.action_timer.isActive() or self._state7_running or self._is_macro_running
                or self._green_flow is not None or self._delivery_flow is not None
                or self._scatter_stage is not None or self._center_return_flow is not None
                or self.is_continuous_spin or self.is_closed_loop_align
                or self.is_closed_loop_approach or self._manual_action_wait is not None
                or self._manual_action_inflight is not None or self._active_vx or self._active_vy
                or self._active_wz or self.packed_action_busy()
            )
            # Switching tabs while idle is a UI operation; do not inject a
            # STOP into STM32. If a PC flow is actually driving, stop that
            # flow before changing ownership or state.
            self.stop_all_actions(planned_stop=True) if pc_motion_active else self.stop_all_actions(send_stop=False)
        previous_state = self.current_state_id
        self.current_state_id = state_id
        if state_id == 2:
            self._target_flow_mode = 'GREEN'
        elif state_id == 3:
            self._target_flow_mode = 'ANY'
        self.target_valid = False
        self._vision_updated = 0.0
        self._update_vision_indicator()
        if previous_state != state_id and 8 in (previous_state, state_id):
            self.monitor_select.setEnabled(state_id != 8)
            self.monitor_label.setText('等待 RDK 状态8锁定目标' if state_id == 8 else '等待实时检测')
            publish(self.vision_host, None)
        self.stack.setCurrentIndex(state_id - 1)

        # Update button highlights
        for sid, btn in self.state_buttons.items():
            if sid == state_id:
                btn.setStyleSheet(
                    "background-color: #E4F2F7; color: #174F68; border: 2px solid #236A85; font-weight: bold;"
                )
            else:
                btn.setStyleSheet(
                    "background-color: #F4F8FB; color: #1F3446; border: 1px solid #D2DFE8;"
                )

        state_title = self.state_buttons[state_id].text()
        self.status_line.setText(f"当前状态: [{state_title}] | 子动作: [空闲就绪]")
        self.state_changed.emit(state_id, state_title)

    def _step_prev_state(self) -> None:
        sid = 8 if self.current_state_id <= 1 else self.current_state_id - 1
        self.select_state(sid)

    def _step_next_state(self) -> None:
        sid = 1 if self.current_state_id >= 8 else self.current_state_id + 1
        self.select_state(sid)

    # ==================== 视觉检测与对准指示器 ====================

    def set_target_pos(self, x: float, y: float, cls_name: str = "GREEN", valid: bool = False) -> None:
        """Set detected target position in standard 1280x720 coordinates."""
        self.target_x = float(x)
        self.target_y = float(y)
        self.target_class = cls_name
        self.target_valid = valid
        self.align_slider.blockSignals(True)
        self.align_slider.setValue(int(self.target_x))
        self.align_slider.blockSignals(False)
        self._update_vision_indicator()

    def _on_align_slider_changed(self, val: int) -> None:
        self.target_x = float(val)
        self.target_valid = False
        self._update_vision_indicator()

    def _update_vision_indicator(self) -> None:
        """Update vision alignment status badge and label based on standard X=640 centerline."""
        self.error_x = int(round(self.target_x - CAMERA_CENTER_X))
        abs_err = abs(self.error_x)

        if not self.target_valid:
            self.vis_target_label.setText("无有效实时目标（模拟位置仅供显示，不参与控制）")
            self.vis_align_badge.setText("等待实时视觉检测")
            self.vis_align_badge.setStyleSheet("background-color: #FDE8E8; color: #9B1C1C; padding: 2px 8px;")
            return

        # 安全区流程的 X 是槽位瞄准点，绿块流程的 X 是检测框中心。
        point_name = ('安全区瞄准点' if self.target_class in ('SAFE_RED', 'SAFE_BLUE') and self.current_state_id == 2 else '目标中心')
        self.vis_target_label.setText(
            f"目标: [{self.target_class}] | {point_name}: (X: {self.target_x:.1f}, Y: {self.target_y:.1f}) | "
            f"中心误差: {self.error_x:+d} px | 画面高度: {self.target_y / CAMERA_HEIGHT * 100:.1f}%"
        )

        # 对准判据：目标误差落入统一的画面居中死区。
        if abs_err <= ALIGN_DEADBAND_PX:
            self.vis_align_badge.setText(f"正对画面中央 (误差: {self.error_x:+d}px <= ±{ALIGN_DEADBAND_PX:.0f}px)")
            self.vis_align_badge.setStyleSheet(
                "background-color: #DEF7EC; color: #03543F; border: 1.5px solid #31C48D; "
                "border-radius: 4px; padding: 2px 8px; font-weight: bold; font-size: 11px;"
            )
        elif self.error_x < 0:
            if self.target_x < 200:
                self.vis_align_badge.setText(f"位于左侧边缘 (X={self.target_x:.0f}，严禁误判为对准!)")
                self.vis_align_badge.setStyleSheet(
                    "background-color: #FDE8E8; color: #9B1C1C; border: 1.5px solid #F98080; "
                    "border-radius: 4px; padding: 2px 8px; font-weight: bold; font-size: 11px;"
                )
            else:
                self.vis_align_badge.setText(f"目标偏左 (error_x: {self.error_x:+d}px，需向左回正)")
                self.vis_align_badge.setStyleSheet(
                    "background-color: #FEF08A; color: #854D0E; border: 1px solid #FACC15; "
                    "border-radius: 4px; padding: 2px 8px; font-weight: bold; font-size: 11px;"
                )
        else:
            if self.target_x > 1080:
                self.vis_align_badge.setText(f"位于右侧边缘 (X={self.target_x:.0f}，严禁误判为对准!)")
                self.vis_align_badge.setStyleSheet(
                    "background-color: #FDE8E8; color: #9B1C1C; border: 1.5px solid #F98080; "
                    "border-radius: 4px; padding: 2px 8px; font-weight: bold; font-size: 11px;"
                )
            else:
                self.vis_align_badge.setText(f"目标偏右 (error_x: {self.error_x:+d}px，需向右回正)")
                self.vis_align_badge.setStyleSheet(
                    "background-color: #FEF08A; color: #854D0E; border: 1px solid #FACC15; "
                    "border-radius: 4px; padding: 2px 8px; font-weight: bold; font-size: 11px;"
                )

    @staticmethod
    def _read_delivery_lab_ranges():
        lab_ranges = {
            'purple': {'l': [20, 250], 'a': [138, 225], 'b': [95, 205]},
            'black': {'l': [0, 92], 'a': [88, 178], 'b': [72, 188]},
        }
        settings_path = Path.home() / '.rdk_vision_console' / 'settings.json'
        try:
            settings = json.loads(settings_path.read_text(encoding='utf-8'))
            if isinstance(settings.get('lab_ranges'), dict):
                lab_ranges.update(settings['lab_ranges'])
        except (OSError, ValueError, AttributeError):
            pass
        return lab_ranges

    def _poll_vision_detections(self) -> None:
        """Fetch in a worker; all widget updates happen on the Qt thread."""
        now = time.monotonic()
        if self.target_valid and time.monotonic() - self._vision_updated > VISION_MAX_AGE_MS / 1000.0:
            self.target_valid = False
            self._current_target_box = None
            self._update_vision_indicator()
            if self.current_state_id == 8:
                self.monitor_label.setText('等待 RDK 状态8锁定目标')
                publish(self.vision_host, None)
        if self.current_state_id == 8:
            return
        if self._vision_busy:
            if now - self._vision_busy_since <= VISION_REQUEST_WATCHDOG_S:
                return
            # The HTTP request has a shorter socket timeout. Reclaim the poller
            # anyway if a worker/thread unexpectedly fails to return, and make
            # any late callback from that request harmless.
            self._vision_request_generation += 1
            self._vision_busy = False
            self._vision_health_detail = '视觉请求超过1.5秒；已回收旧请求并继续获取新帧'
        self._vision_busy = True
        self._vision_busy_since = now
        self._vision_request_generation += 1
        request_generation = self._vision_request_generation
        host, state = self.vision_host, self.current_state_id
        api = f"http://{host}:{self.vision_port}"
        flow = self._delivery_flow
        lab_flow = (flow if flow and flow.vision_correction_enabled
                    and flow.vision_alignment_mode in VISION_ALIGNMENT_MODES else None)
        previous_lab = self._delivery_lab_profile

        def fetch():
            data = None
            error = None
            lab_result = None
            if lab_flow is not None:
                ranges = self._read_delivery_lab_ranges()
                profile = previous_lab
                lab_error = None
                if profile is None or profile[:3] != (lab_flow, host, ranges):
                    profile = None
                    try:
                        request = urllib.request.Request(
                            f"{api}/api/delivery/lab", method="POST",
                            data=json.dumps({"lab_ranges": ranges}).encode("utf-8"),
                            headers={"Content-Type": "application/json"},
                        )
                        with urllib.request.urlopen(request, timeout=0.6) as resp:
                            configured_at = float(json.load(resp)["configured_at"])
                        if not math.isfinite(configured_at) or configured_at <= 0:
                            raise ValueError("invalid LAB configuration timestamp")
                        profile = (lab_flow, host, ranges, configured_at)
                    except urllib.error.HTTPError as exc:
                        lab_error = f"RDK 返回 HTTP {exc.code}"
                    except (OSError, TypeError, ValueError, KeyError) as exc:
                        lab_error = type(exc).__name__
                lab_result = (lab_flow, profile, lab_error)
            started = time.perf_counter()
            try:
                req = urllib.request.Request(f"{api}/api/detections", headers={"Accept": "application/json"})
                with urllib.request.urlopen(req, timeout=0.6) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                if lab_result is not None and lab_result[1] is not None and isinstance(data, dict):
                    profile = lab_result[1]
                    updated = data.get("updated_monotonic")
                    if (data.get("status") == "running" and isinstance(updated, (int, float))
                            and not data.get("line_features")
                            and (updated < profile[3] - 1.0 or updated > profile[3] + 1.0)):
                        # The board service can restart while a PC flow survives.
                        lab_result = (lab_flow, None, None)
            except Exception as exc:
                error = type(exc).__name__
            finally:
                elapsed_ms = (time.perf_counter() - started) * 1000.0
                try:
                    self.vision_result.emit((host, state, data, elapsed_ms, error, request_generation, lab_result))
                except (RuntimeError, TypeError):
                    pass  # The window may have closed while the request was in flight.

        try:
            threading.Thread(target=fetch, daemon=True).start()
        except RuntimeError as exc:
            self._vision_busy = False
            self._vision_busy_since = 0.0
            self._vision_healthy_until = 0.0
            self.target_valid = False
            self._vision_health_detail = f'视觉请求线程启动失败：{type(exc).__name__}'
            self._update_vision_indicator()

    def _monitor_changed(self) -> None:
        self.monitor.select(self.monitor_select.currentData() or '')
        self._monitor_observation = None
        self.monitor_label.setText('等待实时检测；下沿百分比从画面顶部计算')
        publish(self.vision_host, None)

    def note_camera_target(self, angle_ddeg):
        """Track requested camera pose for display; this is not physical feedback."""
        down = self.camera_preset(True) * 10
        up = self.camera_preset(False) * 10
        self._camera_roi_requested = angle_ddeg == down and down != up

    def _remember_camera_command(self, seq, angle_ddeg):
        if isinstance(seq, int) and not isinstance(seq, bool):
            self._camera_command_angle_by_seq[seq & 0xFF] = int(angle_ddeg)
            self._camera_command_seq_order.append(seq & 0xFF)
            while len(self._camera_command_seq_order) > 64:
                expired = self._camera_command_seq_order.popleft()
                self._camera_command_angle_by_seq.pop(expired, None)

    def _send_camera_target_once(self, quiet=False):
        if self._camera_target_ddeg is None or not self.comm or not self.comm.is_connected:
            return None
        if self.camera_command:
            seq = self.camera_command(1, self._camera_target_ddeg, quiet=quiet)
        else:
            seq = self.comm.get_next_seq()
            if not self.comm.send_frame(servo_frame(seq, 1, self._camera_target_ddeg)):
                return None
        if isinstance(seq, int) and not isinstance(seq, bool):
            self._remember_camera_command(seq, self._camera_target_ddeg)
            return seq & 0xFF
        return None

    def set_camera_target(self, angle_ddeg):
        """Select a camera angle and keep commanding it at 5 Hz until replaced."""
        try:
            angle_ddeg = int(angle_ddeg)
            if not 0 <= angle_ddeg <= 1800:
                raise ValueError
        except (TypeError, ValueError):
            return None
        self._camera_target_ddeg = angle_ddeg
        self.note_camera_target(angle_ddeg)
        if not self.camera_timer.isActive():
            self.camera_timer.start()
        return self._send_camera_target_once(quiet=False)

    def _repeat_camera_target(self):
        if self._camera_target_ddeg is not None:
            self._send_camera_target_once(quiet=True)

    def switch_camera_preset(self, target='block'):
        """切换至预设角度 ('block'/'物块', 'down'/'低头', 'up'/'抬头')"""
        angle_deg = self.camera_preset(target)
        return self.set_camera_target(angle_deg * 10) is not None

    def prepare_departure_camera(self):
        self.set_camera_target(DEPARTURE_CAMERA_DDEG)
        self._departure_camera_ready_at = time.monotonic() + DEPARTURE_CAMERA_SETTLE_S

    def _publish_display_status(self):
        showing_roi = self._camera_roi_requested or self._green_stage in ('inspect_down_wait', 'inspect_vote', 'inspect_up_wait')
        roi = {'polygon': [list(point) for point in ROI_POLYGON]} if showing_roi else None
        button = self.state_buttons.get(self.current_state_id)
        state = button.text() if button else f'状态 {self.current_state_id}'
        publish_status(self.vision_host, state, self.status_line.text(), roi)

    def _safe_zone_from_current_heading(self, now=None):
        """Map-frame heading selects the only safe-zone class accepted on that side."""
        now = time.monotonic() if now is None else now
        m = self.delivery_map
        odom = self._last_odom_feedback
        if (m is None or not m.is_anchored or not m.has_received_pose or not m.pose_valid
                or odom is None or now - odom[0] > 0.5 or not odom[1].get('valid')
                or not math.isfinite(m.map_yaw_deg)):
            return None
        return safe_zone_for_heading(m.map_yaw_deg)

    def _update_monitor(self, data, healthy) -> None:
        if not healthy:
            self._monitor_observation = None
            self.monitor_label.setText(self._vision_health_detail or '视觉数据不可用或已过期，等待实时检测')
            publish(self.vision_host, None)
            return
        observation, state = self.monitor.update(data)
        if observation:
            pct = observation['box'][3] * 100
            height = float(data['height'])
            self._monitor_observation = {**observation, 'host': self.vision_host,
                                         'width': float(data['width']), 'height': height}
            self._monitor_sample_until = time.monotonic() + max(0.0, .75 - float(data['age_ms']) / 1000.0)
            self.monitor_label.setText(f"{state} {self.monitor_select.currentText()} | 下沿 {pct:.1f}%（{pct * height / 100:.0f}/{height:.0f} px）")
        else:
            self._monitor_observation = None
            self.monitor_label.setText(f'{state}；下沿百分比从画面顶部计算')
        publish(self.vision_host, observation)

    def _sample_observation(self):
        if time.monotonic() >= self._monitor_sample_until:
            return None
        return self._monitor_observation

    def _open_distance_sampling(self):
        DistanceSampleDialog(self._sample_observation, self).exec()

    def _apply_vision_result(self, result: object) -> None:
        request_ms = None
        request_error = None
        request_generation = None
        lab_result = None
        try:
            host, state, data = result[:3]
            if len(result) >= 5:
                request_ms, request_error = result[3:5]
            if len(result) >= 6:
                request_generation = result[5]
            if len(result) >= 7:
                lab_result = result[6]
        except (TypeError, ValueError):
            return
        if (request_generation is not None
                and request_generation != self._vision_request_generation):
            return
        self._vision_busy = False
        self._vision_busy_since = 0.0
        if host != self.vision_host or state != self.current_state_id or state == 8:
            return
        if lab_result is not None and lab_result[0] is self._delivery_flow:
            self._delivery_lab_profile, self._delivery_lab_error = lab_result[1:]
        selected = None
        green_lock_held = False
        self._delivery_middle_x = None
        self._excluded_green_count = 0
        departure_unfiltered = state == 1 and self._scatter_stage in (
            'search', 'found_hold', 'align', 'impact_check', 'sprint', 'sprint_stop', 'sprint_idle')
        received_at = time.monotonic()
        try:
            age_ms = detection_capture_age_ms(data) if isinstance(data, dict) else 10000
            status = str(data.get('status', 'unknown')) if isinstance(data, dict) else 'no response'
            healthy = (isinstance(data, dict) and status == "running"
                       and 0 <= age_ms <= VISION_MAX_AGE_MS
                       and data.get("inference_sequence") is not None)
        except (TypeError, ValueError):
            healthy = False
            status = 'invalid response'
            age_ms = 10000.0
        self._vision_last_request_ms = (float(request_ms) if request_ms is not None else None)
        self._vision_last_status = status
        self._vision_last_age_ms = age_ms if isinstance(data, dict) else None
        invalid_reason = None
        if not healthy:
            if request_error:
                last_age_ms = (max(0.0, received_at - self._vision_updated) * 1000.0
                               if self._vision_updated else None)
                last_age = f'; 上次检测已 {last_age_ms:.0f} ms' if last_age_ms is not None else ''
                elapsed = f'{float(request_ms):.0f} ms' if request_ms is not None else '未知时长'
                self._vision_health_detail = f'视觉API读取失败 {request_error}（{elapsed}）{last_age}'
            else:
                error_detail = (str(data.get('error', '')).strip()[:120]
                                if isinstance(data, dict) else '')
                suffix = f'；{error_detail}' if error_detail else ''
                invalid_reason = f'RDK视觉状态={status}，检测帧龄 {age_ms:.0f} ms{suffix}'
        monitor_data = data
        all_detections = data.get('detections', []) if healthy else []
        if healthy:
            self._vision_supports_block_flow = data.get('block_flow_supported', True)
            safe_context = (state in (4, 5) or self._delivery_flow is not None
                            or self._center_return_flow is not None)
            if safe_context:
                all_detections = heading_filtered_detections(data, self._safe_zone_from_current_heading())
        if healthy:
            try:
                rw, rh = float(data['width']), float(data['height'])
                if not (math.isfinite(rw) and math.isfinite(rh) and rw > 0 and rh > 0):
                    raise ValueError('invalid frame dimensions')
                self._image_size = (int(rw), int(rh))
            except (KeyError, TypeError, ValueError, OverflowError):
                healthy = False
                invalid_reason = 'RDK检测帧尺寸无效'
        if healthy:
            all_detections = orange_search_detections(
                all_detections, rw, rh, angle=self._camera_target_ddeg,
                up=round(self.camera_preset(False) * 10),
                block=round(self.camera_preset('block') * 10),
                down=round(self.camera_preset(True) * 10))
            dets = all_detections if departure_unfiltered else filter_safe_zone_targets(all_detections)
            monitor_data = dict(data, detections=dets)
            self._vision_healthy_until = received_at + max(0.0, VISION_MAX_AGE_MS / 1000.0 - age_ms / 1000.0)
            api = f'{float(request_ms):.0f} ms' if request_ms is not None else '未知时长'
            self._vision_health_detail = f'视觉流运行 | YOLO帧龄 {age_ms:.0f} ms | API {api}'
        else:
            # A stale response and a transport timeout both start the same
            # bounded pause/search recovery; never keep the previous frame
            # marked healthy after an API request has failed.
            self._vision_healthy_until = 0.0
            self._vision_health_detail = invalid_reason or '视觉检测响应无效'
        self._delivery_vision_snapshot = None
        if healthy:
            self._delivery_vision_snapshot = (host, data, received_at - float(data['age_ms']) / 1000.0)
        self._update_monitor(monitor_data, healthy)
        if healthy:
            try:
                counts, boxes = roi_detection_summary(inspection_detections(data), rw, rh)
                self._roi_latest = (received_at - age_ms / 1000.0, data['inference_sequence'], counts)
                self._roi_latest_boxes = boxes
            except (KeyError, TypeError, ValueError):
                self._roi_latest = None
        else:
            self._roi_latest = None
            self.target_valid = False
            self._current_target_box = None
            self._latest_detections = []
            self._latest_detection_sequence = None
            self._dense_scene = None
            self._update_vision_indicator()
            publish(self.vision_host, None)
            return
        if healthy:
            self._latest_detections = all_detections
            self._latest_detection_sequence = data['inference_sequence']
            zones = safe_boxes(all_detections)
            self._dense_scene = (data['inference_sequence'], dets, rw, rh)
            delivery_active = self._delivery_flow is not None
            safe_target_context = state in (4, 5) or delivery_active
            self._excluded_green_count = sum(1 for d in all_detections if isinstance(d, dict)
                                             and d.get('class_name') == 'GREEN' and target_in_safe_zone(d, zones))
            choices = {
                1: departure_target_classes(self._allow_black),
                2: ("GREEN",),
                3: block_target_classes(self._target_flow_mode, self._allow_black),
                4: ((self._delivery_zone,) if self._delivery_zone else ()),
                5: ("Center", "SAFE_BLUE", "SAFE_RED", "MIDDLE"),
            }
            if delivery_active:
                # Chained green/any-block macros keep the selected UI state at
                # 2/3 while handing control to safe delivery. Track the active
                # flow's safe-zone class instead of the old block-search class.
                allowed = (self._delivery_flow.zone,)
            elif self._center_return_flow is not None:
                if self._center_return_flow.target_zone is None:
                    allowed = ("Center", "SAFE_BLUE", "SAFE_RED", "MIDDLE")
                else:
                    allowed = ("Center", self._center_return_flow.target_zone, "MIDDLE")
            else:
                allowed = choices.get(state, ())
            valid = [d for d in dets if isinstance(d, dict) and d.get("class_name") in allowed
                     and isinstance(d.get("box"), list) and len(d["box"]) == 4]
            if departure_unfiltered:
                seq = data['inference_sequence']
                self._scatter_detection_at = received_at - age_ms / 1000.0
                frozen = self._scatter_stage in ('sprint', 'sprint_stop', 'sprint_idle')
                current = self._scatter_group[1] if self._scatter_group else None

                def hold_scatter_group(group):
                    if group is None or self._scatter_filter_box is None:
                        return None
                    fx1, fy1, fx2, fy2 = self._scatter_filter_box
                    box = [fx1, fy1, fx2, fy2]
                    self._scatter_group = (seq, ((fx1 + fx2) / 2.0, group[1], group[2], box))
                    return {'class_name': 'GROUP', 'box': box}

                def normalized_box(box):
                    return (box[0] * 640.0 / rw, box[1] * 360.0 / rh,
                            box[2] * 640.0 / rw, box[3] * 360.0 / rh)

                def group_match(box_a, box_b):
                    a, b = normalized_box(box_a), normalized_box(box_b)
                    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
                    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
                    intersection = ix * iy
                    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
                    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
                    union = area_a + area_b - intersection
                    iou = intersection / union if union > 0 else 0.0
                    center_a = ((a[0] + a[2]) / 2.0, (a[1] + a[3]) / 2.0)
                    center_b = ((b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0)
                    distance = math.hypot(center_a[0] - center_b[0], center_a[1] - center_b[1])
                    return distance <= 240.0 and (iou >= 0.03 or distance <= 90.0), distance

                if frozen:
                    selected = hold_scatter_group(current)
                elif seq == self._scatter_last_sequence:
                    # The detections endpoint may return the same inference
                    # frame more than once; count only distinct YOLO frames.
                    selected = hold_scatter_group(current)
                else:
                    self._scatter_last_sequence = seq
                    groups = departure_targets(dets, rw, rh, allow_black=self._allow_black)
                    if not groups:
                        self._scatter_miss_count += 1
                        self._scatter_pending_group = None
                        self._scatter_pending_frames = 0
                        if self._scatter_miss_count <= SCATTER_GROUP_MISS_FRAMES:
                            selected = hold_scatter_group(current)
                        else:
                            self._scatter_group = None
                            self._scatter_filter_box = None
                            selected = None
                    elif current is None:
                        group = groups[0]
                        self._scatter_filter_box = list(group[3])
                        fx1, fy1, fx2, fy2 = self._scatter_filter_box
                        self._scatter_group = (seq, ((fx1 + fx2) / 2.0, group[1], group[2], [fx1, fy1, fx2, fy2]))
                        self._scatter_miss_count = 0
                        self._scatter_pending_group = None
                        self._scatter_pending_frames = 0
                        selected = {'class_name': 'GROUP', 'box': list(self._scatter_filter_box)}
                    else:
                        matches = [(group_match(self._scatter_filter_box, item[3])[1], item)
                                   for item in groups if group_match(self._scatter_filter_box, item[3])[0]]
                        if matches:
                            group = min(matches, key=lambda item: item[0])[1]
                            self._scatter_miss_count = 0
                            self._scatter_pending_group = None
                            self._scatter_pending_frames = 0
                            alpha = 0.45
                            self._scatter_filter_box = [
                                alpha * group[3][k] + (1.0 - alpha) * self._scatter_filter_box[k]
                                for k in range(4)]
                            selected = hold_scatter_group(group)
                        else:
                            candidate = groups[0]
                            self._scatter_miss_count += 1
                            if (self._scatter_pending_group is not None and
                                    group_match(self._scatter_pending_group[3], candidate[3])[0]):
                                self._scatter_pending_frames += 1
                                alpha = 0.45
                                old = self._scatter_pending_group
                                self._scatter_pending_group = (
                                    alpha * candidate[0] + (1.0 - alpha) * old[0],
                                    candidate[1], candidate[2],
                                    tuple(alpha * candidate[3][k] + (1.0 - alpha) * old[3][k]
                                          for k in range(4)))
                            else:
                                self._scatter_pending_group = candidate
                                self._scatter_pending_frames = 1
                            if self._scatter_pending_frames >= SCATTER_GROUP_CONFIRM_FRAMES:
                                group = self._scatter_pending_group
                                self._scatter_aim_pid.reset()
                                self._scatter_filter_box = list(group[3])
                                self._scatter_group = (seq, group)
                                self._scatter_miss_count = 0
                                self._scatter_pending_group = None
                                self._scatter_pending_frames = 0
                                selected = {'class_name': 'GROUP', 'box': list(self._scatter_filter_box)}
                            elif self._scatter_miss_count <= SCATTER_GROUP_MISS_FRAMES:
                                selected = hold_scatter_group(current)
                            else:
                                selected = None
            green_track_active = (state in (2, 3) and self._green_flow is not None
                                  and self._green_stage in ('vision', 'dense_move_wait'))
            hold_green_lock = (green_track_active and
                               (self._green_stage == 'dense_move_wait' or
                                (self._green_scatter_done_for_lock and
                                 time.monotonic() < self._green_scatter_lock_until)))
            tracking_blocks = green_track_active
            if tracking_blocks:
                old_lock = self._green_tracker.locked
                allowed_block_classes = block_target_classes(self._target_flow_mode, self._allow_black)
                blocked_green = [d for d in all_detections if isinstance(d, dict)
                                 and d.get('class_name') in allowed_block_classes and target_in_safe_zone(d, zones)]
                blocked_matches_lock = False
                if old_lock is not None and blocked_green:
                    try:
                        blocked_candidates = self._green_tracker._candidates(
                            blocked_green, float(data['width']), float(data['height']), allowed_block_classes)
                        for candidate in blocked_candidates:
                            distance = green_box_distance(old_lock[0], candidate[0])
                            if distance <= 140 and (green_box_iou(old_lock[0], candidate[0]) >= .05 or distance <= 55):
                                blocked_matches_lock = True
                                break
                    except (KeyError, TypeError, ValueError):
                        blocked_matches_lock = True
                if (not hold_green_lock and old_lock is not None
                        and (target_in_safe_zone(old_lock[2], zones) or blocked_matches_lock or (blocked_green and not valid))):
                    self._green_tracker.reset()
                    self._green_scatter_done_for_lock = False
                    self._green_scatter_lock_until = 0.0
                    self._green_flow.phase = 'SEARCH'
                    self._green_flow.aligned = self._green_flow.near = self._green_flow.error_frames = 0
                    self._green_flow.correcting = False
                    self._green_samples = []
                    self._green_sample_seq = None
                try:
                    selected = self._green_tracker.update(
                        valid, float(data['width']), float(data['height']), data['inference_sequence'],
                        allowed_classes=allowed_block_classes, hold_lock=hold_green_lock)
                except (TypeError, ValueError, KeyError):
                    selected = None
                green_lock_held = (selected is not None and
                                   not self._green_tracker.current_observation)
                if self._green_tracker.changed and old_lock is not None:
                    self._green_flow.phase = 'SEARCH'
                    self._green_flow.aligned = self._green_flow.near = self._green_flow.error_frames = 0
                    self._green_flow.correcting = False
                    self._green_samples = []
                    self._green_sample_seq = None
                if self._green_tracker.changed and not hold_green_lock:
                    self._green_scatter_done_for_lock = False
                    self._green_scatter_lock_until = 0.0
                if selected is not None and target_in_safe_zone(selected, zones) and not hold_green_lock:
                    self._green_tracker.reset()
                    self._green_scatter_done_for_lock = False
                    self._green_scatter_lock_until = 0.0
                    self._green_flow.phase = 'SEARCH'
                    self._green_flow.aligned = self._green_flow.near = self._green_flow.error_frames = 0
                    self._green_flow.correcting = False
                    self._green_samples = []
                    self._green_sample_seq = None
                    selected = None
                elif selected is not None:
                    selected = self._green_tracker.filter_detection(
                        selected, float(data['width']), float(data['height']), data['inference_sequence'])
            elif valid:
                if delivery_active and self._safe_lock_box is not None:
                    old = self._safe_lock_box
                    def safe_distance(d):
                        b=d['box']
                        return math.hypot((float(b[0])+float(b[2])-old[0]-old[2])/2,
                                          (float(b[1])+float(b[3])-old[1]-old[3])/2)
                    try:
                        candidate=min(valid,key=safe_distance)
                        # A large off-axis shift can move the only detected box
                        # of the chosen color abruptly as its full shape appears.
                        standalone_square = self._delivery_flow.square_step_only
                        if ((standalone_square and len(valid) == 1)
                                or safe_distance(candidate) <= max(float(data.get('width',1280)), 1) * .22):
                            selected=candidate
                    except (TypeError,ValueError):
                        selected=None
                else:
                    selected = max(valid, key=lambda d: d["box"][3])
        if selected is None:
            self.target_valid = False
            self._current_target_box = None
            if self._delivery_flow is not None:
                if healthy:
                    self._safe_lock_box = None
                publish(self.vision_host, None)
            if self._green_flow is not None and self._green_stage in ('vision', 'dense_move_wait'):
                publish(self.vision_host, None)
                mode_desc = block_target_label(self._target_flow_mode, self._allow_black)
                self.monitor_label.setText(f'自动找{mode_desc}：安全区内目标已排除' if healthy and self._excluded_green_count else f'自动找{mode_desc}：未检测到可用目标')
            if state == 1 and self._scatter_stage is not None:
                publish(self.vision_host, None)
                self.monitor_label.setText('出发撞散：未检测到物块群')
            self._update_vision_indicator()
            return
        try:
            width, height = float(data["width"]), float(data["height"])
            if width <= 0 or height <= 0:
                raise ValueError("invalid image dimensions")
            x1, y1, x2, y2 = map(float, selected["box"])
            if not all(math.isfinite(v) for v in (x1, y1, x2, y2)):
                raise ValueError("invalid box")
            if x2 <= x1 or y2 <= y1:
                raise ValueError("invalid box size")
            seq = data.get("inference_sequence")
            if seq is None:
                raise ValueError("missing inference sequence")
        except (TypeError, ValueError, KeyError):
            self.target_valid = False
            self._update_vision_indicator()
            return
        if safe_target_context and selected['class_name'] in ('SAFE_RED', 'SAFE_BLUE'):
            for middle in data.get('detections', []):
                if not isinstance(middle, dict) or middle.get('class_name') != 'MIDDLE':
                    continue
                try:
                    mx1, my1, mx2, my2 = map(float, middle['box'])
                    mx, my = (mx1 + mx2) / 2, (my1 + my2) / 2
                    if (all(math.isfinite(v) for v in (mx1, my1, mx2, my2)) and
                            mx2 > mx1 and my2 > my1 and x1 < mx < x2 and y1 <= my <= y2):
                        self._delivery_middle_x = mx / width
                        break
                except (KeyError, TypeError, ValueError):
                    continue
        self._vision_seq = seq
        self._current_target_box = (x1, y1, x2, y2)
        self._current_target_confidence = selected.get('confidence') if not green_lock_held else None
        if state == 1 and self._scatter_stage is not None and selected.get('class_name') == 'GROUP':
            selected_box = [max(0., min(1., x1/width)), max(0., min(1., y1/height)),
                            max(0., min(1., x2/width)), max(0., min(1., y2/height))]
            publish(self.vision_host, {'class_name': 'GROUP', 'box': selected_box, 'sequence': seq})
            self.monitor_label.setText(f'物块群已锁定 | 中心 X={((x1+x2)/2):.1f}')
        if delivery_active and self._delivery_flow.phase != 'CENTER':
            self._safe_lock_box = (x1, y1, x2, y2)
            selected_box = [max(0., min(1., x1/width)), max(0., min(1., y1/height)),
                            max(0., min(1., x2/width)), max(0., min(1., y2/height))]
            publish(self.vision_host, {'class_name': selected['class_name'], 'box': selected_box, 'sequence': seq})
        self._image_size = (int(width), int(height))
        self.target_bottom_fraction = max(0.0, min(1.0, y2 / height))
        if state in (2, 3) and self._green_flow is not None and self._green_stage in ('vision', 'dense_move_wait'):
            selected_box = [max(0.0, min(1.0, x1/width)), max(0.0, min(1.0, y1/height)),
                            max(0.0, min(1.0, x2/width)), self.target_bottom_fraction]
            publish(self.vision_host, {'class_name': selected['class_name'], 'box': selected_box,
                                        'sequence': seq,
                                        'hold': bool(hold_green_lock or
                                                     (green_lock_held and self._green_scatter_done_for_lock))})
            if (self._green_stage == 'vision' and self._green_scatter_done_for_lock
                    and self._green_tracker.current_observation):
                self._green_scatter_lock_until = time.monotonic() + 0.75
            mode_desc = block_target_label(self._target_flow_mode, self._allow_black)
            if green_lock_held and self._green_stage == 'dense_move_wait':
                self.monitor_label.setText(f'自动找{mode_desc}：打散中保持原目标，等待重新识别')
            elif green_lock_held and self._green_scatter_done_for_lock:
                self.monitor_label.setText(f'自动找{mode_desc}：暂时丢失，保持已锁目标并等待确认')
            else:
                self.monitor_label.setText(f'自动找{mode_desc}已锁定 ({selected["class_name"]}) | 下沿 {self.target_bottom_fraction * 100:.1f}%')
        self._vision_updated = received_at - age_ms / 1000.0
        if state in (2, 3) and self._green_flow is not None and self._green_stage == 'vision' and self._green_flow.phase != 'WAIT_SEARCH':
            self._green_lock_box = (x1, y1, x2, y2)
        point_x = (x1 + x2) / 2.0
        if state == 1 and self._scatter_group and self._scatter_group[0] == seq:
            point_x = self._scatter_group[1][0]
        if safe_target_context and selected['class_name'] in ('SAFE_RED', 'SAFE_BLUE'):
            if self._delivery_middle_x is not None:
                point_x = (x1 + self._delivery_middle_x * width) / 2.0
            else:
                point_x = x1 + 0.40 * (x2 - x1)
        self.set_target_pos(point_x*CAMERA_WIDTH/width, (y1+y2)*CAMERA_HEIGHT/(2.0*height),
                            selected["class_name"], not green_lock_held)

    def _mark_unimplemented_controls(self) -> None:
        # These UI actions currently contain placeholders, not the labelled algorithms.
        for button in self.findChildren(QPushButton):
            label = button.text()
            if label.startswith(('一键完整执行状态 4', '一键完整执行状态 5')):
                continue
            if button is getattr(self, 's2_auto_btn', None):
                continue
            if ("一键完整执行状态" in label or "一键安全执行状态" in label or "纯底盘安全流水线" in label
                or any(key in label for key in ("ROI 物块计数", "合规性规则检验", "单目测距计算",
                                                "框前密集分析", "静止选优采样", "识别物块群重心", "识别物块群中心",
                                                "中心十字视觉对准", "槽位偏置", "对准安全区物料槽位", "原地旋转瞄准群重心", "目标类别偏好",
                                                "选择目标安全区", "按测距微面前进", "直冲进槽到位",
                                                "闭环接近安全区停车位"))):
                button.setEnabled(False)
                button.setStyleSheet("background-color: #E2E8F0; color: #64748B; border: 1px solid #C6D6E1;")
                button.setToolTip("该功能尚未完成真实逻辑，暂不用于实测；请使用已实现的分步操作。")
                button.setText("未实现 | " + label)

    def _fit_controls_to_width(self) -> None:
        # Long action descriptions are retained as tooltips, while button captions
        # stay legible in a resizable, narrow control pane.
        for group in self.findChildren(QGroupBox):
            title = group.title()
            if " (STATE_" in title:
                group.setToolTip(title)
                group.setTitle(title.split(" (STATE_")[0])
        # Rows with a stretchable input need to reserve room for their action buttons.
        compact_actions = (self.rdk_model_refresh_btn, self.rdk_model_apply_btn,
                           self.exposure_refresh_btn, self.exposure_apply_btn)
        for button in self.findChildren(QPushButton):
            if button in compact_actions:
                button.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
                button.setFixedWidth(max(52, button.sizeHint().width()))
                continue
            button.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
            label = button.text()
            if len(label) > 24 and button not in self.state_buttons.values():
                description = button.toolTip()
                button.setToolTip(label + ("\n" + description if description else ""))
                short = label.split(" (")[0].split(" （")[0]
                button.setText(short)
        for label in self.findChildren(QLabel):
            label.setWordWrap(True)
            label.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Preferred)

    def _on_motion_command_sent(self, frame_type: int, seq: int) -> None:
        self._recent_motion_tx.append((time.monotonic(), frame_type, seq))
        # SEQ is uint8. A new non-STOP command supersedes any old STOP with
        # that SEQ; a stage change alone must not discard in-flight feedback.
        if frame_type != 0x10:
            self._flow_stop_ack_deadlines.pop(seq, None)

    def _is_matching_busy_rejection(self, data: dict) -> bool:
        if data.get('state') != 5 or int(data.get('reason', -1)) != 5:
            return False
        seq = data.get('command_seq')
        if self._packed_pending and self._packed_pending[0] == seq:
            return True
        if self._confirmed_busy_rejection_seq == seq:
            return True
        now = time.monotonic()
        return any(now - stamp <= 1.0 and tx_type == 0x11 and tx_seq == seq
                   for stamp, tx_type, tx_seq in self._recent_motion_tx)

    def _show_latest_fault(self, source, fault):
        if not isinstance(fault, dict) or not fault.get('message'):
            return
        stamp = str(fault.get('time', ''))
        if stamp and stamp < self._fault_display_stamp:
            return
        self._fault_display_stamp = stamp or self._fault_display_stamp
        clock = stamp[11:19] if len(stamp) >= 19 else ''
        self.latest_fault_label.setText(f"最近报错：{clock} {source} · {fault['message']} · {fault.get('result', '')}")

    def _record_local_fault(self, message, result='已停止'):
        self._latest_local_fault = dict(time=datetime.now().astimezone().isoformat(timespec='milliseconds'),
                                        message=message, result=result)
        self._show_latest_fault('PC', self._latest_local_fault)
        self._log_flow_event('latest_fault', message=message, result=result)

    def _on_motion_feedback(self, data: dict) -> None:
        self._motion_generation += 1
        self._last_motion_feedback = (time.monotonic(), data)
        self._finish_packed_if_idle()
        if data.get('state') != 5 or int(data.get('reason', -1)) != 5:
            self._confirmed_busy_rejection_seq = None
        if self._pending_state_reset_seq is not None and data.get("command_seq") == self._pending_state_reset_seq:
            if data.get("state") == 0 and data.get("reason") == 0:
                self._pending_state_reset_seq = None
                self.status_line.setText("里程计归零成功；地图锚点请单独对齐")
            elif data.get("state") == 5:
                self._pending_state_reset_seq = None
                self.status_line.setText(f"里程计归零失败：{data.get('reason_text', '底盘拒绝')}")
        # A matching idle report closes the controller's planned-stop episode.
        # Drop the SEQ then; this avoids treating a later physical STOP that
        # reuses the last SEQ as a planned phase transition.
        if data.get("state") == 0:
            try:
                idle_seq = int(data.get("command_seq", -1))
            except (TypeError, ValueError):
                idle_seq = -1
            self._flow_stop_ack_deadlines.pop(idle_seq, None)
        if self.action_timer.isActive() and self._is_matching_busy_rejection(data):
            self.status_line.setText('当前命令被控制器暂拒（BUSY）；已保留流程并等待重试')
            return
        if (self.action_timer.isActive() and data.get('state') in (4, 5)
                and int(data.get('reason', -1)) == 2):
            self.status_line.setText('速度流短暂中断：底盘已制动，流程保留；新速度到达后自动恢复')
            return
        if (self.action_timer.isActive() and data.get('state') == 4
                and int(data.get('reason', -1)) == 1):
            try:
                stop_seq = int(data.get('command_seq', -1))
            except (TypeError, ValueError):
                stop_seq = -1
            # 0x81 MOTION_STATE is periodic (about 30 Hz), not a one-shot ACK.
            # Keep a planned STOP sequence valid for the whole settle window;
            # consuming it on the first report makes the next identical report
            # look like an operator stop and aborts otherwise healthy flows.
            stop_deadline = self._flow_stop_ack_deadlines.get(stop_seq)
            if stop_deadline is not None and time.monotonic() <= stop_deadline:
                # State flows deliberately send STOP to settle before the next
                # phase (for example, after heading alignment or target lock).
                return
            if stop_deadline is not None:
                self._flow_stop_ack_deadlines.pop(stop_seq, None)
            self.stop_all_actions(planned_stop=True, send_stop=False)
            self.status_line.setText('底盘已确认 STOP；自动流程已清除')
            return
        if self.action_timer.isActive() and data.get("state") == 5:
            reason = data.get("reason_text", "底盘拒绝或动作失败")
            # FAILED already means STM32 stopped/rejected the action. A new
            # STOP here would overwrite the original SENSOR/other diagnosis.
            if self._delivery_flow is not None:
                self._log_flow_event('velocity_failed', delivery_phase=self._delivery_flow.phase,
                                     feedback=data)
            message = f"底盘报告动作失败：{reason}"
            matched_velocity = any(kind == 0x11 and seq == data.get('command_seq') and time.monotonic() - at < 1.5
                                   for at, kind, seq in self._recent_motion_tx)
            if matched_velocity and data.get('reason') in (3, 10):
                now = time.monotonic()
                if self._retry_held_delivery(now, message) or self._retry_search(now, message):
                    return
            if self._packed_pending is not None and data.get('command_seq') == self._packed_pending[0]:
                return  # A matching 0x82 terminal result or its watchdog performs classification.
            self._stop_after_delivery_fault(message, send_stop=False)

        if not self.action_timer.isActive() and self._packed_pending and self._packed_terminal:
            expected = self._packed_pending
            action_feedback = self._packed_feedback[1] if self._packed_feedback else {}
            if (action_feedback.get('command_seq'), action_feedback.get('action_id')) == expected and int(action_feedback.get('reason', -1)) == 5:
                self._clear_idle_busy_rejection(expected, action_feedback)

    def _on_servo_feedback(self, data: dict) -> None:
        seq = data.get('command_seq')
        delivery_recheck = (self._delivery_flow is not None
                            and self._delivery_flow.phase in ('GREEN_RECHECK', 'GREEN_RECHECK_UP'))
        if ((self._green_stage in ('inspect_down_wait', 'inspect_vote', 'inspect_up_wait') or delivery_recheck)
                and data.get('servo_id') == 1
                and self._camera_command_angle_by_seq.get(seq) == self._camera_target_ddeg):
            self._inspection_camera_state = data.get('state')

    def _on_relocalize_result(self, data: dict) -> None:
        self._last_relocalize_result = (time.monotonic(), data)

    def _on_connection_feedback(self, connected: bool, message: str) -> None:
        if not connected:
            self._last_action_feedback = self._last_motion_feedback = self._last_odom_feedback = None
            if not self._packed_terminal:
                self._packed_feedback = None
            if self._delivery_stage == 'release_idle':
                self._delivery_stage = 'release_stop'
            self._confirmed_busy_rejection_seq = None
            self._recent_motion_tx.clear()
            self._flow_stop_ack_deadlines.clear()
            self._manual_action_wait = None
            self._manual_action_inflight = None
            if self._packed_pending:
                self.status_line.setText('连接断开：动作实际状态未知；重新连接并检查底盘')
        if not connected and self.action_timer.isActive():
            if not self._queue_flow_fault(time.monotonic(), f'RDK 通信暂断：{message}'):
                self._record_local_fault(f'RDK 通信暂断：{message}', '等待连接恢复')
        elif connected and self.action_timer.isActive():
            self.status_line.setText('RDK 通信已恢复：继续当前流程步骤')

    def _add_packed_button(self, layout, action_id: int, label: str) -> None:
        button = QPushButton(label)
        button.setToolTip('按 v0.6 发送一次；参数、速度及实际机械动作须电控确认。')
        button.clicked.connect(lambda: self._request_packed_action(action_id))
        layout.addWidget(button)

    def packed_action_busy(self) -> bool:
        if self._packed_pending is not None:
            return True
        if self._motion_ready():
            return False
        return bool(self._last_action_feedback is not None
                    and time.monotonic() - self._last_action_feedback[0] < 1.0
                    and self._last_action_feedback[1].get('status') == 1)

    def _on_packed_odom(self, data: dict) -> None:
        self._last_odom_feedback = (time.monotonic(), data)

    def _motion_ready(self) -> bool:
        if not self._last_motion_feedback or time.monotonic() - self._last_motion_feedback[0] > 1.0:
            return False
        motion = self._last_motion_feedback[1]
        # 0x81 state 3 is the firmware's explicit ACTION_COMPLETED/owner-released
        # state. A missing or reordered 0x82 must not strand the PC in BUSY.
        if motion.get('state') in (0, 3):
            return True
        # Some reference firmware versions report a rejected BUSY command as
        # global FAILED(5). Permit only a new queued attempt for that confirmed
        # rejection; the firmware's owner/backend gates remain authoritative.
        return (motion.get('state') == 5 and int(motion.get('reason', -1)) == 5
                and motion.get('command_seq') == self._confirmed_busy_rejection_seq)

    def _finish_packed_if_idle(self) -> None:
        if self._packed_pending and self._last_motion_feedback:
            stamp, motion = self._last_motion_feedback
            if time.monotonic() - stamp > 1.0:
                return
            expected_seq, _expected_action = self._packed_pending
            matching_done = motion.get('state') == 3 and motion.get('command_seq') == expected_seq
            action_feedback = self._packed_feedback[1] if self._packed_feedback else {}
            busy_rejected = (
                action_feedback.get('command_seq') == expected_seq
                and self._is_packed_busy_rejection(action_feedback)
            )
            terminal_and_idle = (
                self._packed_terminal and not busy_rejected
                and (motion.get('state') == 0 or matching_done)
            )
            if matching_done or terminal_and_idle:
                if matching_done and not self._packed_terminal:
                    # 0x81 can release the motion owner before the corresponding
                    # 0x82 arrives. Keep its identity for the flow waiting for 0x82.
                    self._packed_late_terminal_expected = self._packed_pending
                self._packed_pending = None
                self._packed_terminal = False

    def _packed_completed(self, expected) -> bool:
        if not expected or self._packed_pending is not None or not self._last_motion_feedback:
            return False
        stamp, motion = self._last_motion_feedback
        return (time.monotonic() - stamp <= 1.0 and motion.get('state') == 3
                and motion.get('command_seq') == expected[0])

    @staticmethod
    def _is_packed_busy_rejection(data: dict) -> bool:
        return (data.get('status') == 4 and data.get('step', 0) == 0
                and int(data.get('reason', -1)) == 5)

    def _clear_idle_busy_rejection(self, expected, data: dict) -> bool:
        """Release a terminal BUSY rejection only after the controller is idle."""
        if (not expected or not self._is_packed_busy_rejection(data)
                or self._packed_pending != expected or not self._packed_terminal
                or not self._last_motion_feedback
                or self._motion_generation <= self._packed_terminal_motion_generation):
            return False
        stamp, motion = self._last_motion_feedback
        matching_busy_state = (motion.get('state') == 5 and int(motion.get('reason', -1)) == 5
                               and motion.get('command_seq') == expected[0])
        if time.monotonic() - stamp > 1.0 or (motion.get('state') not in (0, 3) and not matching_busy_state):
            return False
        self._packed_pending = None
        self._packed_terminal = False
        self._confirmed_busy_rejection_seq = expected[0]
        return True

    def _on_packed_feedback(self, data: dict) -> None:
        self._last_action_feedback = (time.monotonic(), data)
        identity = (data.get('command_seq'), data.get('action_id'))
        state = data.get('status')
        if not self._packed_pending:
            if identity == self._packed_late_terminal_expected and state in (2, 3, 4):
                self._packed_feedback = self._last_action_feedback
                self._packed_late_terminal_expected = None
                if self._manual_action_inflight and self._manual_action_inflight[:2] == identity:
                    self._manual_action_inflight = None
                self._show_packed_feedback(data)
            return
        seq, action_id = self._packed_pending
        if identity != (seq, action_id):
            return
        if self._packed_terminal:
            return  # A periodic report cannot replace the terminal result for this command.
        self._packed_feedback = self._last_action_feedback
        self._packed_ack = True
        self._show_packed_feedback(data)
        if state in (2, 3, 4):
            manual = self._manual_action_inflight
            if manual is not None and manual[:2] == (seq, action_id):
                self._manual_action_inflight = None
                if self._is_packed_busy_rejection(data):
                    # Confirmed rejection did not execute. Wait for a fresh
                    # idle report, then retry; never retry unknown delivery.
                    self._packed_pending = None
                    self._packed_ack = self._packed_terminal = False
                    self._manual_action_wait = (action_id, manual[2], self._motion_generation)
                    self.status_line.setText('动作被BUSY暂拒；等待空闲后重新下发')
                    QTimer.singleShot(50, self._poll_manual_action)
                    return
            if not self._packed_terminal:
                self._packed_terminal_motion_generation = self._motion_generation
            self._packed_terminal = True
            if int(data.get('reason', -1)) == 5 and not self.action_timer.isActive():
                if self._clear_idle_busy_rejection((seq, action_id), data):
                    if action_id == 9:
                        self._move_expected = None
                    self.status_line.setText('控制器暂拒本条命令（BUSY）；未发送 STOP，可在控制器空闲后重试')
                    return
            self._finish_packed_if_idle()

    def _show_packed_feedback(self, data: dict) -> None:
        self.status_line.setText(f"{data.get('action_text', '打包动作')}：{data.get('status_text', '未知')} | 步骤 {data.get('step', 0)} | {data.get('reason_text', '')}")

    def _packed_timeout(self, seq: int, action_id: int) -> None:
        if self._packed_pending == (seq, action_id) and not self._packed_ack:
            self.status_line.setText('未收到对应动作反馈，实际状态未知；不要重复发送，请检查底盘或按 STOP')

    def _request_packed_action(self, action_id: int) -> None:
        if not self.comm.is_connected:
            self.status_line.setText('未连接底盘，无法发送动作')
            return
        arg = 0
        if action_id in (4, 5):
            prompt = '请输入实测行程 mm（20～2000；不能使用未标定的估算值）'
            arg, ok = QInputDialog.getInt(self, '动作距离', prompt, 0, 0, 2000)
            if not ok:
                return
            if action_id in (4, 5) and arg < 20:
                self.status_line.setText('抓捕和推物行程必须填写 20～2000 mm')
                return
        busy = self.packed_action_busy() or not self._motion_ready() or self.manual_motion_active()
        self.release_manual_motion()
        self.stop_all_actions(planned_stop=True, send_stop=False)
        if busy:
            if not self._send_flow_stop():
                self.status_line.setText('停车命令未发送，动作尚未下发')
                return
            self._manual_action_wait = (action_id, arg, self._motion_generation)
            self.status_line.setText('已请求停止原动作；收到空闲反馈后发送本次动作')
            QTimer.singleShot(50, self._poll_manual_action)
        else:
            self._dispatch_manual_action(action_id, arg)

    def _poll_manual_action(self) -> None:
        pending = self._manual_action_wait
        if pending is None:
            return
        action_id, arg, generation = pending
        if not self.comm.is_connected:
            self._manual_action_wait = None
            self.status_line.setText('连接已断开，本次待发送动作已取消')
            return
        if self._last_motion_feedback:
            data = self._last_motion_feedback[1]
            if self._motion_generation > generation and data.get('state') == 5:
                self._manual_action_wait = None
                self.status_line.setText(f"底盘拒绝：{data.get('reason_text', 'FAILED')}；动作未下发")
                return
        if self._motion_generation > generation and self._motion_ready():
            self._manual_action_wait = None
            self._dispatch_manual_action(action_id, arg)
            return
        QTimer.singleShot(50, self._poll_manual_action)

    def _dispatch_manual_action(self, action_id: int, arg: int) -> None:
        seq = self.comm.get_next_seq()
        if (self._last_action_feedback
                and self._last_action_feedback[1].get('command_seq') == seq
                and self._last_action_feedback[1].get('action_id') == action_id):
            seq = self.comm.get_next_seq()
        self._packed_pending = (seq, action_id)
        self._packed_late_terminal_expected = None
        self._packed_feedback = None
        self._packed_ack = self._packed_terminal = False
        self._manual_action_inflight = (seq, action_id, arg)
        self._recovery_hold_confirmed = False
        if not self.comm.send_frame(action_frame(seq, action_id, arg)):
            self._packed_pending = None
            self._manual_action_inflight = None
            self.status_line.setText('动作发送失败；请检查连接')
            return
        self.status_line.setText(f'动作 {action_id} 已发送（参数 {arg} mm），等待匹配回执')
        QTimer.singleShot(2000, lambda: self._packed_timeout(seq, action_id))

    # ==================== 状态 1 ~ 8 各子面板创建 ====================

    def _create_state1_panel(self) -> QWidget:
        """状态 1：出发撞散（原状态 3，带平滑滤波与视觉发布）。"""
        box = QGroupBox("状态 1 · 出发撞散 (STATE_1_SCATTER)")
        l = QVBoxLayout(box)
        info = QLabel(f"离场后按同一方向找群并对准。冲刺到最后一块离开画面底边，最长{DepartureSprint.MAX_SECONDS:g}秒。")
        info.setWordWrap(True)
        info.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        info.setMinimumWidth(0)
        info.setMaximumWidth(540)
        info.setMinimumHeight(38)
        info.setMaximumHeight(48)
        info.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
        info.setStyleSheet("color: #60798B; font-size: 10px;")
        l.addWidget(info, 0, Qt.AlignLeft)
        b1 = QPushButton("1. 按所选出发区出发，完成后发送位置重定位（动作 10～13）")
        b1.clicked.connect(self._start_departure)
        l.addWidget(b1)
        b2 = QPushButton("2. 合爪（动作 8）")
        b2.clicked.connect(lambda: self._request_packed_action(8))
        l.addWidget(b2)
        b3 = QPushButton("3. 按航向对准场地中心、寻找物块群并对准")
        b3.clicked.connect(lambda: self._start_scatter('search_only'))
        l.addWidget(b3)
        b4 = QPushButton(f"4. 对准后视觉冲刺（最长{DepartureSprint.MAX_SECONDS:g}秒）")
        b4.clicked.connect(lambda: self._start_scatter('impact_only'))
        l.addWidget(b4)
        b_auto = QPushButton("一键出发、合爪、找群撞散")
        b_auto.setStyleSheet("background-color: #236A85; color: white; font-weight: bold;")
        b_auto.clicked.connect(lambda: self._start_scatter('all'))
        l.addWidget(b_auto)
        return box

    def _create_state2_panel(self) -> QWidget:
        """状态 2：首趟找绿块流程及分步调试。"""
        box = QGroupBox("状态 2 · 首趟找绿块与抓捕 (STATE_2_GREEN)")
        l = QVBoxLayout(box)

        info = QLabel("闭合爪子 → 搜索对准 → 连续前进至下沿停车线 → 切物块角度 → 单块小张爪抓捕；低头检视不合格时按小张爪姿态释放、后退、合爪。")
        info.setStyleSheet("color: #60798B; font-size: 10px;")
        l.addWidget(info)

        b1 = QPushButton("1. 闭合爪子（动作 8）")
        b1.clicked.connect(lambda: self._request_packed_action(8))
        l.addWidget(b1)

        self.s1_spin_btn = QPushButton("2. 旋转搜索绿块")
        self.s1_spin_btn.clicked.connect(self._toggle_s2_spin_search)
        l.addWidget(self.s1_spin_btn)

        b2 = QPushButton("3. 居中对准绿块")
        b2.clicked.connect(lambda: self._start_vision_alignment("S2_ALIGN", "视觉闭环对准绿块"))
        l.addWidget(b2)

        b3 = QPushButton("4. 前进至下沿停车线")
        b3.clicked.connect(lambda: self._start_vision_approach("S2_APPROACH", "逼近绿块停车线"))
        l.addWidget(b3)

        b4 = QPushButton("5. 停车后再次对准")
        b4.clicked.connect(lambda: self._start_vision_alignment("S2_ALIGN_FINAL", "停车后二次对准"))
        l.addWidget(b4)

        b5 = QPushButton("6. 测距抓捕当前绿块（小张爪）")
        b5.clicked.connect(lambda: self._start_green_measure_capture(target_mode='GREEN'))
        l.addWidget(b5)

        b6 = QPushButton("7. 低头检视（不合格自动张爪、后退、合爪）")
        b6.clicked.connect(self._start_green_inspection)
        l.addWidget(b6)

        b_auto = QPushButton("一键执行首趟找绿流程")
        b_auto.setStyleSheet("background-color: #236A85; color: white; font-weight: bold;")
        b_auto.clicked.connect(lambda: self._start_macro_sequence("S2_MACRO"))
        l.addWidget(b_auto)

        return box

    def _create_state3_panel(self) -> QWidget:
        """状态 3：后续找任意物块（排除蓝色，宽松密集判定，合规低头检视）。"""
        box = QGroupBox("状态 3 · 后续找任意物块 (STATE_3_ANY_BLOCK)")
        l = QVBoxLayout(box)

        info = QLabel("搜索并锁定合规物块 → 逼近停车线 → 按近邻情况选择张爪 → 低头检视抓取是否合规。")
        info.setStyleSheet("color: #60798B; font-size: 10px;")
        l.addWidget(info)

        b1 = QPushButton("1. 闭合爪子（动作 8）")
        b1.clicked.connect(lambda: self._request_packed_action(8))
        l.addWidget(b1)

        self.s3_spin_btn = QPushButton("2. 旋转搜索任意物块")
        self.s3_spin_btn.clicked.connect(self._toggle_s3_spin_search)
        l.addWidget(self.s3_spin_btn)

        b2 = QPushButton("3. 居中对准物块")
        b2.clicked.connect(lambda: self._start_vision_alignment("S3_ALIGN", "视觉闭环对准选定物块"))
        l.addWidget(b2)

        b3 = QPushButton("4. 前进至下沿停车线")
        b3.clicked.connect(lambda: self._start_vision_approach("S3_APPROACH", "逼近物块停车线"))
        l.addWidget(b3)

        b4 = QPushButton("5. 停车后再次对准")
        b4.clicked.connect(lambda: self._start_vision_alignment("S3_ALIGN_FINAL", "停车后二次对准"))
        l.addWidget(b4)

        b5 = QPushButton("6. 测距抓捕当前目标（自动选择大小张爪）")
        b5.clicked.connect(lambda: self._start_green_measure_capture(target_mode='ANY'))
        l.addWidget(b5)

        b6 = QPushButton("7. 低头检视（不合格自动张爪、后退、合爪）")
        b6.clicked.connect(self._start_green_inspection)
        l.addWidget(b6)

        b_auto = QPushButton("一键执行找任意物块流程")
        b_auto.setStyleSheet("background-color: #236A85; color: white; font-weight: bold;")
        b_auto.clicked.connect(lambda: self._start_macro_sequence("S3_ANY_MACRO"))
        l.addWidget(b_auto)

        return box

    def _start_departure(self) -> None:
        zone = getattr(self.delivery_map, 'active_zone_id', None)
        if zone not in (1, 2, 3, 4):
            self.status_line.setText('请先选择有效的出发区')
            return
        self._start_scatter('departure_only')

    def _set_departure_relocalize_status(self, message: str) -> None:
        label = getattr(self, 'departure_relocalize_status', None)
        if label is not None:
            label.setText(f'离场位置重定位：{message}')

    def _start_scatter(self, mode='all') -> None:
        if self.action_timer.isActive():
            self.status_line.setText('当前已有自动流程运行，完成或停止后再启动状态1')
            return
        departure_only = mode == 'departure_only'
        if not self._can_start_action(require_vision=not departure_only, allow_busy=True):
            return
        zone = getattr(self.delivery_map, 'active_zone_id', None)
        if zone not in SCATTER_DIAGONAL_YAW:
            self.status_line.setText('请先选择 1～4 号出发区'); return
        if mode not in ('impact_only', 'departure_only'):
            m = self.delivery_map
            if m is None:
                self.status_line.setText('出发区已选择，但地图组件不可用'); return
            # The one-click macro first runs the fixed departure action, then
            # re-localizes to this selected zone before any closed-loop turn.
            # Requiring a valid field pose here deadlocks first-time startup:
            # STM32 may only publish a valid field pose after that relocation.
            if mode != 'all':
                if not m.has_received_pose:
                    self.status_line.setText(f'已选择 {zone} 号出发区，但尚未收到里程计；请检查 STM32 连接和 ODOM 上报'); return
                if not m.is_anchored:
                    self.status_line.setText(f'已选择 {zone} 号出发区，但地图尚未锚定；请等待有效里程计'); return
                if not m.pose_valid:
                    self.status_line.setText(f'已选择 {zone} 号出发区，但当前位姿/IMU 航向无效；请检查 STM32 状态'); return
                if not math.isfinite(m.map_yaw_deg):
                    self.status_line.setText(f'已选择 {zone} 号出发区，但地图航向值无效；请重新确认车头方向'); return
            if self._configured_speed()[2] <= 0:
                self.status_line.setText('请先设置大于零的旋转角速度'); return
        if not departure_only and self._image_size != (1280, 720):
            self.status_line.setText('找群需要 1280×720 画面'); return
        busy = self.packed_action_busy() or not self._motion_ready()
        self._scatter_zone = zone
        self._scatter_target_yaw_deg = None
        self._scatter_sweep = DepartureSweep()
        next_stage = ('depart_request' if mode in ('all', 'departure_only')
                      else ('impact_check' if mode == 'impact_only' else 'face_diagonal'))
        self._scatter_stage = 'wait_initial_idle' if busy else next_stage
        self._scatter_group_stop_seq = None
        self._scatter_mode = mode
        self._scatter_aim_pid.reset()
        self._scatter_align_seq = None
        self._scatter_group = None
        self._scatter_filter_box = None
        self._scatter_odom_waiting = False
        self._scatter_miss_count = 0
        self._scatter_pending_group = None
        self._scatter_pending_frames = 0
        self._scatter_last_sequence = None
        self.target_valid = False
        self._scatter_sprint = None
        self._scatter_busy_retry_not_before = 0.0
        self._scatter_busy_retry_count = 0
        self._departure_relocalize_target = DEPARTURE_RELOCALIZE_POSITIONS_MM.get(zone)
        self._departure_relocalize_yaw_deg = None
        self._departure_relocalize_stop_generation = 0
        self._departure_relocalize_started = 0.0
        self._departure_relocalize_seq = None
        self._departure_relocalize_sent_at = None
        self._departure_relocalize_frame = None
        self._departure_relocalize_attempts = 0
        if mode in ('all', 'departure_only'):
            if self._camera_target_ddeg != DEPARTURE_CAMERA_DDEG:
                self.prepare_departure_camera()
            target = self._departure_relocalize_target
            if target is not None:
                self._set_departure_relocalize_status(
                    f'出发区 {zone}，目标 ({target[0]}, {target[1]}) mm；等待离场动作完成')
        self._scatter_started = time.monotonic()
        self._scatter_stop_generation = self._motion_generation if busy else self._motion_generation - 1
        self.action_timer.start(50)
        if busy:
            self.status_line.setText('状态1已排队：当前动作结束且底盘空闲后继续')
        elif departure_only:
            self.status_line.setText(f'状态1：等待出发区 {zone} 离场动作；完成后发送位置重定位')
        else:
            self.status_line.setText(f'状态1：等待出发区 {zone} 动作' if mode == 'all' else ('等待新画面确认物块群对准' if mode == 'impact_only' else '准备按航向对准场地中心'))

    def _finish_departure_relocalization(self, now: float, message: str) -> None:
        self._set_departure_relocalize_status(message)
        if self._scatter_mode == 'departure_only':
            self.stop_all_actions(planned_stop=True, send_stop=False)
            self.status_line.setText(message)
            return
        self._scatter_stage = 'close_request'
        self._scatter_stop_generation = self._motion_generation - 1
        self._scatter_started = now
        self._scatter_busy_retry_not_before = 0.0
        self.status_line.setText(f'{message}；继续状态1后续流程')

    def _scatter_departure_relocalize_tick(self, now: float) -> None:
        if self._departure_relocalize_seq is None:
            motion = self._last_motion_feedback[1] if self._last_motion_feedback else {}
            idle = (self._motion_ready() and motion.get('state') in (0, 3)
                    and self._motion_generation > self._departure_relocalize_stop_generation)
            if now - self._departure_relocalize_started > 5.0 and not idle:
                self.status_line.setText('离场动作完成；仍等待底盘空闲反馈，重定位步骤保留')
                return
            if self._packed_pending is not None or not idle:
                self.status_line.setText('离场动作完成；等待底盘静止确认后发送位置重定位')
                return

            target = self._departure_relocalize_target
            if target is None:
                self._finish_departure_relocalization(now, '出发点坐标未配置；跳过重定位，地图保持原锚点')
                return
            m = self.delivery_map
            if m is not None and getattr(m, 'pose_valid', False) and math.isfinite(m.map_yaw_deg):
                yaw_deg = float(m.map_yaw_deg) % 360.0
            elif m is not None and math.isfinite(m.anchor_yaw_deg):
                yaw_deg = float(m.anchor_yaw_deg) % 360.0
            else:
                yaw_deg = 0.0
            self._departure_relocalize_yaw_deg = yaw_deg
            seq = self.comm.get_next_relocalize_seq()
            try:
                raw = relocalize_frame(seq, target[0], target[1], int(round(yaw_deg * 1000)) % 360000)
            except (TypeError, ValueError) as exc:
                self._finish_departure_relocalization(now, f'出发点重定位参数无效：{exc}；地图保持原锚点')
                return
            self._last_relocalize_result = None
            if not self.comm.send_frame(raw):
                self.status_line.setText('出发点重定位帧暂未入发送队列；保留请求并重试')
                return
            self._departure_relocalize_seq = seq
            self._departure_relocalize_sent_at = now
            self._departure_relocalize_frame = raw
            self._departure_relocalize_attempts = 1
            self._scatter_stage = 'depart_relocalize_ack_wait'
            self._set_departure_relocalize_status(
                f'已发送目标 ({target[0]}, {target[1]}) mm / 航向 {yaw_deg:.1f}°，等待 STM32 回执')
            self.status_line.setText(
                f'离场动作已完成，已发送位置重定位 ({target[0]}, {target[1]}) / 航向 {yaw_deg:.1f}°，等待 0x85 回执')
            return

        result = self._last_relocalize_result
        if (result is not None and result[0] >= self._departure_relocalize_sent_at
                and result[1].get('command_seq') == self._departure_relocalize_seq):
            data = result[1]
            if int(data.get('status', 1)) == 0:
                x_mm, y_mm = self._departure_relocalize_target
                yaw_deg = self._departure_relocalize_yaw_deg
                try:
                    if self.delivery_map is not None:
                        self.delivery_map.set_relocalized_pose(x_mm, y_mm, yaw_deg)
                    message = f'出发点重定位已确认：({x_mm}, {y_mm})，航向 {yaw_deg:.1f}°'
                except (AttributeError, TypeError, ValueError) as exc:
                    message = f'STM32已确认出发点重定位，但地图更新失败：{exc}'
            else:
                reason = int(data.get('reason', -1))
                reason_text = {
                    4: '传感器或位姿无效',
                    5: '底盘仍忙、未满足静止条件或控制未放行',
                    6: '重定位参数或序号冲突',
                    7: '功能未启用或位姿版本已变化',
                }.get(reason, '未知原因')
                message = (f'STM32拒绝出发点重定位（status={data.get("status")}, '
                           f'reason={reason}:{reason_text}）；地图保持原锚点')
            if int(data.get('status', 1)) != 0 or '地图更新失败' in message:
                self._stop_after_delivery_fault(message)
                return
            self._finish_departure_relocalization(now, message)
            return

        if now - self._departure_relocalize_sent_at >= DEPARTURE_RELOCALIZE_ACK_TIMEOUT_S:
            if (self._departure_relocalize_attempts < RELOCALIZE_ACK_RETRY_MAX
                    and self._departure_relocalize_frame is not None):
                self._departure_relocalize_sent_at = now
                if self.comm.send_frame(self._departure_relocalize_frame):
                    self._departure_relocalize_attempts += 1
                    self.status_line.setText(
                        f'未收到出发点重定位回执，原 SEQ 重发（{self._departure_relocalize_attempts}/'
                        f'{RELOCALIZE_ACK_RETRY_MAX}）')
                else:
                    self.status_line.setText('重定位重试帧暂未入发送队列；请求步骤保留')
                return
            if self._departure_relocalize_attempts >= RELOCALIZE_ACK_RETRY_MAX:
                self._departure_relocalize_sent_at = now
                self._stop_after_delivery_fault('出发点重定位未收到匹配回执')
                return
        self._set_departure_relocalize_status(
            f'等待 STM32 确认目标 ({self._departure_relocalize_target[0]}, '
            f'{self._departure_relocalize_target[1]}) mm')
        self.status_line.setText('等待 STM32 确认出发点位置重定位')

    def _prepare_scatter_sprint(self, now):
        group = self._scatter_group
        if (not self.target_valid or now - self._vision_updated > .75 or not group
                or group[0] != self._vision_seq):
            self.status_line.setText('物块群画面已过期，等待新画面确认')
            return
        forward, _, _ = self._configured_speed()
        last = self._last_motion_feedback
        steering = last is not None and 0 <= now-last[0] <= .5 and last[1].get('state') == 1
        if forward <= 0 or (not steering and not self._motion_ready()):
            self.status_line.setText('等待底盘速度控制可用')
            return
        sprint = DepartureSprint(now, group[1][3], self._latest_detections,
                                *self._image_size, allow_black=self._allow_black)
        if not sprint.remaining:
            self.status_line.setText('等待新画面确认冲刺目标')
            return
        if not self.comm.send_frame(velocity_frame(self.comm.get_next_seq(), forward, 0, 0)):
            self.status_line.setText('冲刺速度帧未入队，等待重试')
            return
        self._scatter_aim_pid.reset()
        self._scatter_sprint = sprint
        self._scatter_stage = 'sprint'
        self.status_line.setText(f'已开始视觉冲刺，锁定 {len(sprint.remaining)} 块')
        self._log_flow_event('departure_sprint_started', members=len(sprint.remaining), speed_mm_s=forward,
                             sequence=self._vision_seq, error_px=self.error_x,
                             frame_age_ms=round((now - self._vision_updated) * 1000, 1))

    def _stop_scatter_sprint(self, now, reason):
        sprint = self._scatter_sprint
        self._scatter_stage = 'sprint_stop'
        self._scatter_sprint = None
        self._scatter_sprint_status = (DEPARTURE_SPRINT_STOP_LABELS[reason] if reason != 'link_lost'
                                       else '冲刺通信中断')
        self._log_flow_event('departure_sprint_stopped', reason=reason, elapsed_s=round(now - sprint.started, 3),
                             remaining=len(sprint.remaining))

    def _scatter_sprint_tick(self, now):
        stage = self._scatter_stage
        if stage == 'sprint':
            captured = (self._vision_healthy_until - VISION_MAX_AGE_MS / 1000.0
                        if self._image_size == (1280, 720) and now < self._vision_healthy_until else None)
            sequence = self._latest_detection_sequence if captured is not None else None
            sprint = self._scatter_sprint
            reason = sprint.step(now, sequence, captured, self._latest_detections)
            if reason is None:
                forward, _, _ = self._configured_speed()
                if self.comm.send_frame(velocity_frame(self.comm.get_next_seq(), forward, 0, 0)):
                    self.status_line.setText(f'视觉冲刺中，剩余 {len(sprint.remaining)} 块')
                    return
                reason = 'link_lost'
            self._stop_scatter_sprint(now, reason)
            stage = 'sprint_stop'
        if stage == 'sprint_stop':
            seq = self._send_planned_stop()
            if seq is not None:
                self._scatter_group_stop_seq = seq
                self._scatter_started = now
                self._scatter_stage = 'sprint_idle'
            self.status_line.setText(self._scatter_sprint_status + '，等待底盘确认停车')
            return
        last = self._last_motion_feedback
        if (not last or not self._scatter_started <= last[0] <= now or now - last[0] > .5
                or last[1].get('state') != 0 or last[1].get('command_seq') != self._scatter_group_stop_seq):
            return
        if not self.switch_camera_preset('block'):
            return
        if self._state7_running and self._state7_stage == 'DEPARTURE':
            self.stop_all_actions(planned_stop=True, send_stop=False, preserve_state7=True)
            self._state7_start_macro('GREEN')
        else:
            self.stop_all_actions(planned_stop=True, send_stop=False)
            self.status_line.setText(self._scatter_sprint_status + '，状态1结束')

    def _scatter_tick(self, now):
        if not self.comm.is_connected:
            if self._scatter_stage == 'sprint':
                self._stop_scatter_sprint(now, 'link_lost')
            self.status_line.setText('RDK 通信暂断，等待底盘停车')
            return
        stage = self._scatter_stage
        if stage in ('sprint', 'sprint_stop', 'sprint_idle'):
            self._scatter_sprint_tick(now)
            return
        if stage in ('depart_relocalize_wait', 'depart_relocalize_ack_wait'):
            self._scatter_departure_relocalize_tick(now)
            return
        if stage == 'wait_initial_idle':
            if self.packed_action_busy() or not self._motion_ready():
                self.status_line.setText('状态1排队中：等待当前动作结束及底盘空闲反馈')
                return
            self._scatter_stop_generation = self._motion_generation - 1
            self._scatter_stage = ('depart_request' if self._scatter_mode in ('all', 'departure_only')
                                   else ('impact_check' if self._scatter_mode == 'impact_only' else 'face_diagonal'))
            self._scatter_started = now
            self.status_line.setText('底盘空闲，状态1继续执行')
            return
        if stage in ('depart_request', 'close_request'):
            if (now < self._scatter_busy_retry_not_before
                    or (stage == 'depart_request' and now < self._departure_camera_ready_at)):
                return
            if self._motion_generation > self._scatter_stop_generation:
                action = self._scatter_zone + 9 if stage == 'depart_request' else 8
                if self._green_send_action(action, 0, now):
                    self._scatter_stage = {'depart_request':'depart_wait', 'close_request':'close_wait'}[stage]
                    self._scatter_started = now
                    self.status_line.setText(f'状态1：动作 {action} 已发送，等待完成')
                elif self.packed_action_busy():
                    self._scatter_busy_retry_not_before = now + 0.2
                    self.status_line.setText('控制器仍忙，状态1等待空闲后再发送')
                else:
                    self._scatter_busy_retry_not_before = now + 0.2
                return
            return
        if stage in ('depart_wait', 'close_wait'):
            expected = self._green_expected
            last = self._packed_feedback
            if last and expected:
                data = last[1]
                if (data.get('command_seq'), data.get('action_id')) == expected:
                    if data.get('status') in (3, 4):
                        if self._is_packed_busy_rejection(data):
                            if not self._clear_idle_busy_rejection(expected, data):
                                self.status_line.setText('状态1本步收到 BUSY 拒绝；等待当前控制 owner 释放')
                                return
                            self._scatter_busy_retry_count += 1
                            request_stage = {
                                'depart_wait': 'depart_request',
                                'close_wait': 'close_request',
                            }[stage]
                            self._scatter_stage = request_stage
                            self._scatter_stop_generation = self._motion_generation - 1
                            self._scatter_busy_retry_not_before = now + min(1.0, .25 * self._scatter_busy_retry_count)
                            self._scatter_started = now
                            self.status_line.setText(f'状态1收到 BUSY；保留当前步骤并退避重试（第 {self._scatter_busy_retry_count} 次）')
                            return
                        self._stop_after_delivery_fault(f"状态1动作失败（{data.get('reason_text', '未知原因')}）",
                                                        recover=data.get('reason') != 1)
                        return
                    if data.get('status') == 2 and self._packed_pending is None:
                        if stage == 'depart_wait':
                            self.switch_camera_preset('up')
                            self._departure_camera_ready_at = now + DEPARTURE_CAMERA_SETTLE_S
                            self._scatter_stage = 'depart_relocalize_wait'
                            self._departure_relocalize_started = now
                            self._departure_relocalize_stop_generation = self._motion_generation
                            self._departure_relocalize_seq = None
                            self._departure_relocalize_sent_at = None
                            self.status_line.setText('32端离场动作完成；等待静止后发送对应出发点坐标')
                        elif stage == 'close_wait':
                            self._scatter_stage = 'face_diagonal'
                            self._scatter_started = now
                            self.target_valid = False
                            self.status_line.setText('合爪完成，准备按航向对准场地中心')
                        return
            wait_deadline = self._scatter_started + (15 if stage == 'close_wait' else 90)
            if now > wait_deadline:
                self.status_line.setText('状态1仍等待匹配的电控完成回执；步骤保留，不重复发送或清除流程')
            return
        _, _, angular = self._configured_speed()
        if stage in ('face_diagonal', 'face_wait', 'search', 'found_hold', 'align') and angular <= 0:
            self.status_line.setText('旋转角速度为 0；保留当前步骤，调整速度后继续'); return
        if stage == 'face_diagonal':
            m = self.delivery_map
            odom = self._last_odom_feedback
            if (not m or not m.is_anchored or not m.has_received_pose or not m.pose_valid or
                    not odom or now-odom[0] > .5 or not odom[1].get('valid') or
                    not all(math.isfinite(value) for value in (m.map_x_mm, m.map_y_mm, m.map_yaw_deg))):
                if not self._scatter_odom_waiting:
                    if self._send_flow_stop():
                        self._scatter_odom_waiting = True
                    self.status_line.setText('地图/里程计暂时无效：只停车一次并保留航向步骤，等待新数据')
                else:
                    self.status_line.setText('地图/里程计尚未恢复：航向步骤保留，收到有效数据后继续')
                return
            self._scatter_odom_waiting = False
            target_yaw = self._scatter_target_yaw_deg
            if target_yaw is None:
                target_yaw = SCATTER_DIAGONAL_YAW[self._scatter_zone]
                self._scatter_target_yaw_deg = target_yaw
            error = (target_yaw-m.map_yaw_deg+180.) % 360.-180.
            if self._scatter_sweep.heading_reached(error, HEADING_ALIGNMENT_DEADBAND_DEG):
                seq = self._send_planned_stop()
                if seq is None:
                    self.status_line.setText('中心航向停车帧未入队；保留对准步骤并重试'); return
                self._scatter_group_stop_seq = seq
                self._scatter_stage = 'face_wait'; self._scatter_started = now
                self.status_line.setText('已按航向对准场地中心，停车后视觉识别物块群'); return
            align_speed = angular if abs(error) > 30.0 else fine_alignment_speed(angular * 0.75, angular)
            if not self.comm.send_frame(velocity_frame(self.comm.get_next_seq(), 0, 0,
                                                       self._scatter_sweep.velocity(align_speed))):
                self.status_line.setText('航向速度帧未入队；保留当前步骤并重发'); return
            self.status_line.setText(f'按航向对准场地中心 {target_yaw:.1f}°，误差 {error:+.1f}°'); return
        if stage == 'face_wait':
            last = self._last_motion_feedback
            if (now >= self._departure_camera_ready_at and last
                    and self._scatter_started <= last[0] <= now and now - last[0] <= .5
                    and last[1].get('state') == 0 and last[1].get('command_seq') == self._scatter_group_stop_seq):
                self._scatter_stage = 'search'; self._scatter_group = None; self.target_valid = False
                self._scatter_filter_box = None
                self._scatter_miss_count = 0
                self._scatter_pending_group = None
                self._scatter_pending_frames = 0
                self._scatter_last_sequence = None
                self._scatter_started = now
                self.status_line.setText('中心航向对准完成，开始识别物块群')
            return
        vision_ready = (now < self._vision_healthy_until and self._image_size == (1280, 720)
                        and now - self._scatter_detection_at <= DepartureSprint.FRAME_MAX_AGE_S)
        valid = (vision_ready and self.target_valid and self._scatter_group is not None
                 and self._scatter_miss_count == 0)
        last = self._last_motion_feedback
        group_stop_confirmed = (self._scatter_group_stop_seq is not None and last and now - last[0] <= .5
                                and last[1].get('state') == 0
                                and last[1].get('command_seq') == self._scatter_group_stop_seq)
        if stage != 'align' or not valid:
            self._scatter_aim_pid.reset()
        recovering = self._scatter_vision_lost_since is not None
        if not vision_ready or (stage != 'search' and not valid):
            if not recovering:
                if not group_stop_confirmed:
                    seq = self._send_planned_stop()
                    if seq is None:
                        self.status_line.setText('停车帧未入队，继续请求停车')
                        return
                    self._scatter_group_stop_seq = seq
                self._scatter_vision_lost_since = now
                if stage != 'search':
                    self._scatter_stage = stage = 'found_hold'
                    self._scatter_started = now
                    self._scatter_align_seq = self._vision_seq
                self._log_flow_event('departure_group_lost', phase=stage, sequence=self._latest_detection_sequence,
                                     vision_ok=vision_ready)
            if not vision_ready:
                self.status_line.setText('物块群视觉不可用，停车等新画面')
                return
            if now - self._scatter_vision_lost_since < DepartureSweep.GROUP_LOSS_S or not group_stop_confirmed:
                self.status_line.setText('物块群暂时丢失，原地等待最多1秒')
                return
            self._scatter_group = self._scatter_filter_box = self._scatter_pending_group = None
            self._scatter_pending_frames = 0
            self._scatter_stage = 'search'
            self._scatter_started = now
            self._scatter_vision_lost_since = None
            self.target_valid = False
            self._log_flow_event('departure_group_search_resumed', sequence=self._latest_detection_sequence)
            return
        if recovering:
            if not group_stop_confirmed:
                return
            self._scatter_vision_lost_since = None
            if valid:
                self._log_flow_event('departure_group_reacquired', sequence=self._vision_seq)
        if stage == 'search' and group_stop_confirmed and self._scatter_detection_at < self._scatter_started:
            return
        if not valid:
            wz = self._scatter_sweep.velocity(angular)
            if not self.comm.send_frame(velocity_frame(self.comm.get_next_seq(), 0, 0, wz)):
                self.status_line.setText('旋转速度帧未入队；保留搜索步骤并重发'); return
            self._scatter_group_stop_seq = None
            colors = '绿、黑、橙、蓝' if self._allow_black else '绿、橙、蓝'
            self.status_line.setText(f'旋转寻找物块（{colors}）'); return
        centered = abs(self.error_x) <= SCATTER_ALIGN_DEADBAND_PX
        if stage == 'search':
            self._log_flow_event('departure_group_acquired', sequence=self._vision_seq,
                                 members=self._scatter_group[1][2], error_px=self.error_x,
                                 frame_age_ms=round((now - self._vision_updated) * 1000, 1))
            if not centered and not group_stop_confirmed:
                seq = self._send_planned_stop()
                if seq is None:
                    self.status_line.setText('发现物块群但停车帧未入队；保留锁定并重试'); return
                self._scatter_group_stop_seq = seq
                self._scatter_stage = 'found_hold'; self._scatter_started = now
                self._scatter_align_seq = self._vision_seq
                self.status_line.setText('发现偏离中心的物块群，停车后开始短转对准'); return
        elif stage == 'found_hold':
            if (not group_stop_confirmed or self._vision_seq == self._scatter_align_seq
                    or self._vision_updated < self._scatter_started):
                return
        self._scatter_stage = 'align'
        if not centered:
            limit = min(angular, DepartureSweep.ALIGN_MAX_TURN_DDEG_S)
            correction = self._visual_aim_wz(self._scatter_aim_pid, self.error_x, limit, SCATTER_ALIGN_DEADBAND_PX)
            wz = DepartureSweep.alignment_velocity(correction, self.error_x, limit)
            if not self.comm.send_frame(velocity_frame(self.comm.get_next_seq(), 0, 0, wz)):
                self.status_line.setText('对准速度帧未入队；保留目标锁定并重发'); return
            self._scatter_group_stop_seq = None
            self.status_line.setText(f'对准物块群，偏差 {self.error_x:+.0f}px'); return
        if self._scatter_mode == 'search_only':
            self.stop_all_actions(planned_stop=True)
            self.status_line.setText('物块群已对准，可开始视觉冲刺'); return
        self._prepare_scatter_sprint(now)

    def _create_state4_panel(self) -> QWidget:
        """State 4: 按物资或伤员的顺序执行前推和释放。"""
        box = QGroupBox("状态 4 · 送安全区与卸货 (STATE_4_SAFE_DELIVERY)")
        l = QVBoxLayout(box)

        info = QLabel("一键流程先视觉回中心，找不到时使用里程计。橙块或至少两块绿块先大张爪，后退 5 cm 再推进。其他物资夹持推进到停车线后张爪。")
        info.setStyleSheet("color: #60798B; font-size: 10px;")
        l.addWidget(info)

        self.delivery_zone_label4 = QLabel("送区目标请在上方状态选择区设置红/蓝安全区")
        l.addWidget(self.delivery_zone_label4)

        b1 = QPushButton("1. 视觉优先回中心（一圈未见再用里程计）")
        b1.clicked.connect(lambda: self._start_return_center(
            target_zone=self._delivery_zone, chained_delivery=False,
            phase='VISUAL_CENTER', step_only=True))
        l.addWidget(b1)

        b2 = QPushButton("2. 抬头转向并搜索所选安全区")
        b2.clicked.connect(lambda: self._start_delivery('FACE'))
        l.addWidget(b2)

        b3 = QPushButton("3. 对准安全区投放通道")
        b3.clicked.connect(lambda: self._start_delivery('ALIGN'))
        l.addWidget(b3)

        b4 = QPushButton("4. 物资左移12 cm / 伤员右移11 cm（速度60%）")
        b4.clicked.connect(lambda: self._start_delivery('SHIFT'))
        l.addWidget(b4)

        b5 = QPushButton("5. 逼近安全区停车线")
        b5.clicked.connect(lambda: self._start_delivery('APPROACH'))
        l.addWidget(b5)

        b6 = QPushButton("6. 最终视觉对准 (物资左侧/伤员右侧与Middle)")
        b6.clicked.connect(lambda: self._start_delivery('FINAL_ALIGN'))
        l.addWidget(b6)

        b7 = QPushButton("7. 可选：低头检视爪内物块")
        b7.clicked.connect(self._start_delivery_inspection)
        l.addWidget(b7)

        b8 = QPushButton("8. 夹持推进 / 大张爪")
        b8.clicked.connect(lambda: self._start_delivery(self._delivery_unload_step(first=True)))
        l.addWidget(b8)

        b9 = QPushButton("9. 物资停车张爪 / 伤员推进")
        b9.clicked.connect(lambda: self._start_delivery(self._delivery_unload_step(first=False)))
        l.addWidget(b9)

        b10 = QPushButton(f"10. 退出安全区并转向{SafeDeliveryFlow.EXIT_TURN_DEG:g}°")
        b10.clicked.connect(lambda: self._start_delivery('EXIT'))
        l.addWidget(b10)

        b_auto = QPushButton("一键完整执行状态 4 送安全区全流程")
        b_auto.setStyleSheet("background-color: #236A85; color: white; font-weight: bold;")
        b_auto.clicked.connect(lambda: self._start_delivery(None))
        l.addWidget(b_auto)

        return box

    def _create_state5_panel(self) -> QWidget:
        """State 5: 回中心点并重定位 (视觉优先 -> 里程计兜底 -> 视觉接管 -> 对准所选安全区)."""
        box = QGroupBox("状态 5 · 回中心点并重定位 (STATE_5_RETURN_CENTER)")
        l = QVBoxLayout(box)

        info = QLabel("转圈视觉搜寻中心，未找到则里程计回中心；途中视觉发现中心立即接管并继续行驶。视觉下沿到阈值后再前进 25 cm 停车，对准所选安全区并等待重定位成功回执。")
        info.setStyleSheet("color: #60798B; font-size: 10px;")
        l.addWidget(info)

        self.delivery_zone_label5 = QLabel("送区目标请在上方状态选择区设置红/蓝安全区")
        l.addWidget(self.delivery_zone_label5)

        b1 = QPushButton("1. 原地旋转搜寻中心点 (Center)")
        b1.clicked.connect(lambda: self._start_return_center(target_zone=self._delivery_zone, chained_delivery=False, phase='SPIN_SEARCH', step_only=True))
        l.addWidget(b1)

        b2 = QPushButton("2. 里程计直接回中心点 (1500, 1500)")
        b2.clicked.connect(lambda: self._start_return_center(target_zone=self._delivery_zone, chained_delivery=False, phase='ODOM_CENTER', step_only=True))
        l.addWidget(b2)

        b3 = QPushButton("3. 视觉到下沿后再前进 25 cm 停车")
        b3.clicked.connect(lambda: self._start_return_center(target_zone=self._delivery_zone, chained_delivery=False, phase='APPROACH_CENTER', step_only=True))
        l.addWidget(b3)

        b4 = QPushButton("4. 原地转圈对准所选安全区 (Middle/中心)")
        b4.clicked.connect(lambda: self._start_return_center(target_zone=self._delivery_zone, chained_delivery=False, phase='ALIGN_SAFE', step_only=True))
        l.addWidget(b4)

        b5 = QPushButton("5. 发送重定位至中心 (航向跟随所选安全区)")
        b5.clicked.connect(self._exec_relocalize_center)
        l.addWidget(b5)

        b_auto = QPushButton("一键完整执行状态 5 (回中心 -> 逼近停车 -> 对准所选安全区 -> 重定位)")
        b_auto.setStyleSheet("background-color: #236A85; color: white; font-weight: bold;")
        b_auto.clicked.connect(lambda: self._start_return_center(target_zone=self._delivery_zone, chained_delivery=False, phase='SPIN_SEARCH', step_only=False))
        l.addWidget(b_auto)

        return box

    def _create_state6_panel(self) -> QWidget:
        """State 6: odometry return to the own-half waypoint, then visual delivery."""
        box = QGroupBox("状态 6 · 里程计回己方半场并视觉送区")
        l = QVBoxLayout(box)
        info = QLabel("先原地按航向转向己方安全区，再用里程计平移到场地中心与己方场地底边的中点。随后视觉对准安全区中心，可选车身方正校正。分步按钮完成当前阶段后停车，也可一键执行全流程。")
        info.setWordWrap(True)
        info.setStyleSheet("color: #60798B; font-size: 10px;")
        l.addWidget(info)

        target = QLabel("视觉校正算法：")
        target.setStyleSheet("color: #60798B; font-size: 10px;")
        l.addWidget(target)
        self.state6_alignment_combo = QComboBox()
        self.state6_alignment_combo.addItem("方案1：紫色安全区弧线校正", "PURPLE_EDGE")
        self.state6_alignment_combo.addItem("方案2：MIDDLE 框内连续黑线竖直 + 居中", "MIDDLE_BLACK")
        self.state6_alignment_combo.addItem("方案3：MIDDLE → 安全区黑色中线 → 紫色弧线", "FUSED")
        saved_mode = self._inspection_settings.value('state6/vision_alignment_mode', 'FUSED', type=str)
        index = self.state6_alignment_combo.findData(saved_mode)
        self.state6_alignment_combo.setCurrentIndex(index if index >= 0 else self.state6_alignment_combo.findData('FUSED'))
        self.state6_alignment_combo.currentIndexChanged.connect(
            lambda _index: self._inspection_settings.setValue(
                'state6/vision_alignment_mode', self.state6_alignment_combo.currentData()))
        l.addWidget(self.state6_alignment_combo)
        self.state6_correction_check = QCheckBox('\u542f\u7528\u89c6\u89c9\u65b9\u6b63\u6821\u6b63')
        self.state6_correction_check.setChecked(
            self._inspection_settings.value('state6/vision_correction_enabled', True, type=bool))
        self.state6_correction_check.setToolTip('\u53d6\u6d88\u52fe\u9009\u65f6\u8df3\u8fc7\u89c6\u89c9\u65b9\u6b63\u6821\u6b63\uff1b\u4f46\u4ecd\u4f1a\u5148\u7528\u89c6\u89c9\u5c06\u5b89\u5168\u533a\u4e2d\u5fc3\u5bf9\u51c6')
        self.state6_correction_check.toggled.connect(
            lambda enabled: self._inspection_settings.setValue('state6/vision_correction_enabled', enabled))
        l.addWidget(self.state6_correction_check)

        target = QLabel("出发区1/2对应红方目标 (1500,2250) mm，3/4对应蓝方目标 (1500,750) mm。目标为场地中心与己方底边的中点。LAB阈值可在视觉 EXE 调节。")
        target.setWordWrap(True)
        target.setStyleSheet("color: #60798B; font-size: 10px;")
        l.addWidget(target)

        steps = (
            ("1. 原地按航向面向己方安全区", "HOME_HEADING"),
            ("2. 里程计平移到中心与己方场地底边的中点", "CENTER"),
            ("3. 视觉对准安全区中心", "FACE"),
            ("4. 视觉校正车身与安全区", "SQUARE"),
            ("5. 物资左移12cm / 伤员右移11cm", "SHIFT"),
            ("6. 视觉逼近安全区停车线", "APPROACH"),
            ("7. 最终视觉对准", "FINAL_ALIGN"),
            ("8. 夹持推进 / 大张爪", "UNLOAD_FIRST"),
            ("9. 物资停车张爪 / 伤员推进", "UNLOAD_SECOND"),
            (f"10. 退出安全区并转向{SafeDeliveryFlow.EXIT_TURN_DEG:g}°", "EXIT"),
        )
        for label, phase in steps:
            button = QPushButton(label)
            button.clicked.connect(
                lambda _checked=False, selected_phase=phase:
                    self._start_state6_delivery(selected_phase))
            l.addWidget(button)

        b_auto = QPushButton("一键执行状态 6：航向面向安全区 → 里程计平移到己方中心 → 视觉居中/校正 → 物资左移12cm/伤员右移11cm → 送区")
        b_auto.setStyleSheet("background-color: #236A85; color: white; font-weight: bold;")
        b_auto.clicked.connect(lambda _checked=False: self._start_state6_delivery())
        l.addWidget(b_auto)
        return box

    def _create_state7_panel(self) -> QWidget:
        box = QGroupBox('\u72b6\u6001 7 \u00b7 \u51fa\u53d1\u3001\u6293\u53d6\u4e0e\u9001\u533a\u81ea\u52a8\u5faa\u73af')
        l = QVBoxLayout(box)
        info = QLabel('出发撞散后，第一趟送单绿，第二趟专找橙色，第三、第四趟优先找橙色。'
                      '第三、第四趟橙块搜满一圈后改找黑块。第五趟先找黑块，黑块搜满一圈后找任意块。第六趟起找任意块。关闭「允许找黑块」时跳过黑块搜索。')
        info.setWordWrap(True)
        info.setStyleSheet('color: #60798B; font-size: 10px;')
        l.addWidget(info)
        l.addWidget(QLabel('\u72b6\u60016\u89c6\u89c9\u6821\u6b63\u7b97\u6cd5\uff1a'))
        self.state7_alignment_combo = QComboBox()
        self.state7_alignment_combo.addItem('方案1：紫色安全区弧线校正', 'PURPLE_EDGE')
        self.state7_alignment_combo.addItem('\u65b9\u68482\uff1aMIDDLE \u5185\u8fde\u7eed\u9ed1\u7ebf\u7ad6\u76f4 + \u5c45\u4e2d', 'MIDDLE_BLACK')
        self.state7_alignment_combo.addItem('方案3：MIDDLE → 安全区黑色中线 → 紫色弧线', 'FUSED')
        saved_mode = self._inspection_settings.value('state7/vision_alignment_mode', 'FUSED', type=str)
        mode_index = self.state7_alignment_combo.findData(saved_mode)
        self.state7_alignment_combo.setCurrentIndex(mode_index if mode_index >= 0 else self.state7_alignment_combo.findData('FUSED'))
        self.state7_alignment_combo.currentIndexChanged.connect(
            lambda _index: self._inspection_settings.setValue(
                'state7/vision_alignment_mode', self.state7_alignment_combo.currentData()))
        l.addWidget(self.state7_alignment_combo)
        self.state7_correction_check = QCheckBox('\u542f\u7528\u72b6\u60016\u7b2c3\u6b65\u89c6\u89c9\u65b9\u6b63\u6821\u6b63')
        self.state7_correction_check.setChecked(
            self._inspection_settings.value('state7/vision_correction_enabled', True, type=bool))
        self.state7_correction_check.toggled.connect(
            lambda enabled: self._inspection_settings.setValue('state7/vision_correction_enabled', enabled))
        l.addWidget(self.state7_correction_check)
        run = QPushButton('\u4e00\u952e\u6267\u884c\u72b6\u60017\uff1a\u5168\u6d41\u7a0b\u5faa\u73af\uff08\u76f4\u5230\u624b\u52a8\u505c\u6b62\uff09')
        run.setStyleSheet('background-color: #236A85; color: white; font-weight: bold;')
        run.clicked.connect(lambda _checked=False: self._start_state7_flow())
        l.addWidget(run)
        return box

    def _create_state8_panel(self) -> QWidget:
        box = QGroupBox('状态 8 · RDK 本地决策全流程（PC仅观察）')
        layout = QVBoxLayout(box)
        layout.setSpacing(5)
        info = QLabel(
            '实体键2停车并收爪。重置后把车放回出发区和已同步航向，点一键启动或按实体启动键；离场后抬头续跑当前趟。'
            '“同步本地参数”成功后清零趟次，下次启动从撞散开始。'
        )
        info.setWordWrap(True)
        info.setStyleSheet('color: #60798B; font-size: 10px;')
        layout.addWidget(info)
        self.state8_pose_label = QLabel('起点/航向：等待PC完成车端位置同步（匹配0x85成功后可用）')
        self.state8_pose_label.setWordWrap(True)
        layout.addWidget(self.state8_pose_label)
        self.state8_status_label = QLabel('RDK状态8：等待连接')
        self.state8_status_label.setWordWrap(True)
        self.state8_status_label.setStyleSheet(
            'background-color: #EEF4F8; border: 1px solid #D2DFE8; border-radius: 5px; padding: 5px;'
        )
        layout.addWidget(self.state8_status_label)
        self.state8_odom_label = QLabel('里程计/航向：等待RDK状态包')
        self.state8_odom_label.setWordWrap(True)
        layout.addWidget(self.state8_odom_label)
        self.state8_request_label = QLabel()
        self.state8_request_label.setStyleSheet('color: #9A3412;')
        self.state8_request_label.hide()
        layout.addWidget(self.state8_request_label)
        row = QHBoxLayout()
        self.state8_configure_btn = QPushButton('同步本地参数')
        self.state8_configure_btn.clicked.connect(self._configure_state8)
        self.state8_configure_btn.setEnabled(False)
        row.addWidget(self.state8_configure_btn)
        self.state8_start_btn = QPushButton('一键启动 / 从起点重启')
        self.state8_start_btn.setStyleSheet('background-color: #236A85; color: white; font-weight: bold;')
        self.state8_start_btn.clicked.connect(self._start_state8)
        self.state8_start_btn.setEnabled(False)
        row.addWidget(self.state8_start_btn)
        layout.addLayout(row)
        row2 = QHBoxLayout()
        self.state8_stop_btn = QPushButton('停车')
        self.state8_stop_btn.setStyleSheet('background-color: #FEE2E2; color: #B91C1C; font-weight: bold;')
        self.state8_stop_btn.clicked.connect(lambda: self._request_state8('stop', {}))
        row2.addWidget(self.state8_stop_btn)
        self.state8_disable_btn = QPushButton('退出本地接管（确认后恢复PC）')
        self.state8_disable_btn.clicked.connect(lambda: self._request_state8('disable', {}))
        row2.addWidget(self.state8_disable_btn)
        layout.addLayout(row2)
        note = QLabel(
            '状态8需RDK已部署 rescue_app，并且STM32固件实现 0x19/0x86/0x87。'
            '未收到匹配的0x87 ARM回执时，RDK不会下发流程运动。'
        )
        note.setWordWrap(True)
        note.setStyleSheet('color: #9A3412; font-size: 10px;')
        layout.addWidget(note)
        self.state8_stop_btn.setEnabled(False)
        self.state8_disable_btn.setEnabled(False)
        return box

    def clear_state8_start_pose(self) -> None:
        self._state8_start_pose = None
        self._state8_configure_then_start = False
        self.state8_pose_label.setText('起点/航向：等待PC完成车端位置同步（匹配0x85成功后可用）')
        self._update_state8_buttons()

    def _select_rdk_model(self) -> None:
        if (self.action_timer.isActive() or self.manual_motion_active() or self.packed_action_busy()
                or self._state7_running or self._is_macro_running or self._green_flow is not None
                or self._delivery_flow is not None or self._center_return_flow is not None
                or self._scatter_stage is not None or self._manual_action_wait is not None
                or self._manual_action_inflight is not None):
            self.rdk_model_status.setText('请先结束PC动作并松开手动方向键，再切换模型')
            return
        if self._state8_status.get('local_control_active') or self._state8_status.get('state') in ('CONFIGURED', 'RUNNING', 'ARMING', 'STOPPING'):
            self.rdk_model_status.setText('请停车并退出RDK本地接管后切换模型')
            return
        model_id = self.rdk_model_combo.currentData()
        if model_id:
            self._request_rdk_models(model_id)

    def _update_exposure_controls(self, *_args):
        available = not self._exposure_pending and self._exposure_host == self.vision_host and bool(self.vision_host)
        self.exposure_refresh_btn.setEnabled(not self._exposure_pending)
        self.exposure_manual_check.setEnabled(available)
        self.exposure_apply_btn.setEnabled(available)
        self.exposure_slider.setEnabled(available and self.exposure_manual_check.isChecked())

    def _request_camera_exposure(self, *, apply=False):
        host = self.vision_host
        if self._exposure_pending:
            return
        if not host:
            self.exposure_status.setText('请先设置 RDK 地址')
            return
        if apply and self._exposure_host != host:
            self.exposure_status.setText('RDK 地址已变更，请先读取曝光')
            self._update_exposure_controls()
            return
        payload = None
        if apply:
            payload = ({'mode': 'manual', 'exposure': self.exposure_slider.value()}
                       if self.exposure_manual_check.isChecked() else {'mode': 'auto'})
        self._exposure_pending = True
        self._update_exposure_controls()
        self.exposure_status.setText('正在应用曝光…' if apply else '正在读取曝光…')

        def worker():
            try:
                request = urllib.request.Request(
                    f'http://{host}:8765/api/camera/exposure',
                    data=json.dumps(payload).encode('utf-8') if apply else None,
                    headers={'Content-Type': 'application/json'} if apply else {})
                with urllib.request.urlopen(request, timeout=12) as response:
                    value = json.load(response)
                result = (host, value, '')
            except urllib.error.HTTPError as exc:
                try:
                    detail = json.load(exc).get('error', str(exc))
                except (ValueError, AttributeError):
                    detail = str(exc)
                result = (host, None, detail)
            except (OSError, ValueError) as exc:
                result = (host, None, str(exc))
            self.exposure_http_result.emit(result)

        threading.Thread(target=worker, daemon=True).start()

    def _apply_exposure_result(self, result):
        host, value, error = result
        self._exposure_pending = False
        self._exposure_host = None
        if host != self.vision_host:
            self.exposure_status.setText('RDK 地址已变更，请重新读取曝光')
        elif error:
            self.exposure_status.setText('曝光请求失败：' + error)
        else:
            self._exposure_host = host
            self.exposure_slider.setRange(value['minimum'], value['maximum'])
            self.exposure_slider.setSingleStep(value['step'])
            self.exposure_slider.setValue(value['exposure'])
            self.exposure_value.setText(f"{value['exposure']/10:.1f} ms")
            manual = value['mode'] == 'manual'
            self.exposure_manual_check.setChecked(manual)
            self.exposure_status.setText(f"RDK 手动曝光：{value['exposure']/10:.1f} ms" if manual
                                        else 'RDK 自动曝光 · 滑块显示上次固定值')
        self._update_exposure_controls()

    def _request_rdk_models(self, model_id=None) -> None:
        if self._model_request_pending:
            return
        host = str(self.vision_host).strip()
        if not host:
            self.rdk_model_status.setText('请先设置RDK地址')
            return
        self._model_request_pending = True
        self._model_switch_pending = model_id is not None
        self.rdk_model_apply_btn.setEnabled(False)
        self.rdk_model_refresh_btn.setEnabled(False)
        self.rdk_model_status.setText('正在切换并检查实时推理…' if model_id else '正在读取RDK模型列表…')
        if model_id:
            self.target_valid = False
            self._vision_healthy_until = 0.0
            self._vision_request_generation += 1
            self._vision_busy = False
        def worker():
            try:
                payload = json.dumps({'model_id': model_id}).encode('utf-8') if model_id else None
                request = urllib.request.Request(
                    f'http://{host}:8765/api/models' + ('/select' if model_id else ''),
                    data=payload, headers={'Content-Type': 'application/json'})
                opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
                with opener.open(request, timeout=45 if model_id else 4) as response:
                    value = json.loads(response.read().decode('utf-8'))
                self.model_http_result.emit({'host': host, 'value': value})
            except Exception as exc:
                detail = str(exc)
                if isinstance(exc, urllib.error.HTTPError):
                    try:
                        detail = json.loads(exc.read().decode('utf-8')).get('error', detail)
                    except (OSError, ValueError):
                        pass
                recovered = None
                if model_id:
                    try:
                        request = urllib.request.Request(f'http://{host}:8765/api/models')
                        with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(request, timeout=4) as response:
                            recovered = json.loads(response.read().decode('utf-8'))
                    except Exception:
                        pass
                self.model_http_result.emit({'host': host, 'error': detail, 'value': recovered})
        threading.Thread(target=worker, daemon=True).start()

    def _on_model_http_result(self, result) -> None:
        self._model_request_pending = False
        self._model_switch_pending = False
        self._vision_request_generation += 1
        self._vision_busy = False
        self._vision_healthy_until = 0.0
        self._vision_seq = None
        self.target_valid = False
        self.target_lock.reset()
        self._green_tracker.reset()
        self.monitor.select(self.monitor_select.currentData() or '')
        self._scatter_group = None
        self._roi_latest = None
        self._delivery_vision_snapshot = None
        self._monitor_observation = None
        self.rdk_model_refresh_btn.setEnabled(True)
        if result.get('host') != str(self.vision_host).strip():
            self.rdk_model_status.setText('RDK地址已变化，请重新刷新')
            return
        if result.get('error') and not result.get('value'):
            self._vision_supports_block_flow = None
            self.rdk_model_status.setText('模型请求失败：' + result['error'])
            self.rdk_model_apply_btn.setEnabled(self.rdk_model_combo.count() > 0)
            return
        data = result['value']
        self.rdk_model_combo.clear()
        selected = None
        for model in data.get('models', []):
            if model.get('available'):
                self.rdk_model_combo.addItem(model['label'], model['id'])
                if model['id'] == data.get('selected_id'):
                    selected = model
        idx = self.rdk_model_combo.findData(data.get('selected_id'))
        if idx >= 0:
            self.rdk_model_combo.setCurrentIndex(idx)
        self.rdk_model_apply_btn.setEnabled(self.rdk_model_combo.count() > 0)
        self._vision_supports_block_flow = selected['block_flow_supported'] if selected else None
        if selected:
            suffix = '支持当前抓块流程' if selected['block_flow_supported'] else '当前模型不含绿/橙类别，抓块流程不可启动'
            self.rdk_model_status.setText('当前：' + selected['label'] + '；' + suffix)
            if result.get('error'):
                self.rdk_model_status.setText('切换失败：' + result['error'] + '；当前：' + selected['label'])

    def set_state8_start_pose(self, relocalize: dict) -> None:
        """Remember only a start pose accepted by a matching STM32 0x85 result."""
        try:
            pose = {
                'start_zone': int(relocalize['zone_id']),
                'x_mm': int(relocalize['x_mm']),
                'y_mm': int(relocalize['y_mm']),
                'yaw_deg': float(relocalize['yaw_deg']) % 360.0,
            }
        except (KeyError, TypeError, ValueError):
            return
        if pose['start_zone'] not in (1, 2, 3, 4):
            return
        self._state8_start_pose = pose
        self.state8_pose_label.setText(
            f"起点/航向：已收到0x85确认 · 出发区{pose['start_zone']} · "
            f"({pose['x_mm']}, {pose['y_mm']}) mm · {pose['yaw_deg']:.1f}°"
        )
        self._update_state8_buttons()

    def _set_allow_black_blocks(self, enabled: bool) -> None:
        if (self._state7_running or self._scatter_stage or self._green_stage
                or self._action_cmd or self._state8_change_pending
                or self._state8_status.get('state') in ('ARMING', 'RUNNING', 'STOPPING')):
            was_blocked = self.allow_black_check.blockSignals(True)
            self.allow_black_check.setChecked(self._allow_black)
            self.allow_black_check.blockSignals(was_blocked)
            self.status_line.setText('请停车后切换黑块策略')
            return
        self._allow_black = enabled
        self._inspection_settings.setValue('vision/allow_black_blocks', enabled)
        if self._state8_status.get('configured'):
            self._show_state8_request_error('黑块策略已更新。用实体键启动前请同步本地参数。')

    def _set_material_only(self, enabled: bool) -> None:
        if (self._state7_running or self._scatter_stage or self._green_stage or self._action_cmd
                or self._state8_change_pending or self._state8_status.get('local_control_active')
                or self._state8_status.get('state') in ('ARMING', 'RUNNING', 'STOPPING')):
            was_blocked = self.material_only_check.blockSignals(True)
            self.material_only_check.setChecked(self._material_only)
            self.material_only_check.blockSignals(was_blocked)
            self.status_line.setText('请停车并退出RDK本地接管后切换抓取策略')
            return
        self._material_only = enabled
        self._inspection_settings.setValue('vision/material_only_after_first', enabled)
        if self._state8_status.get('configured'):
            self._show_state8_request_error('抓取策略已更新。用实体键启动前请同步本地参数。')

    def _start_state8(self) -> None:
        if (self._state8_status.get('configured') and 'push_speed_mm_s' in self._state8_status
                and self._state8_status['push_speed_mm_s'] != self._push_speed_provider()):
            self._show_state8_request_error('最终推进速度已修改，请先同步本地参数。')
            return
        if (self._state8_status.get('configured', False)
                and self._state8_status.get('allow_black_blocks', False) == self._allow_black
                and self._state8_status.get('material_only_after_first', False) == self._material_only):
            self._request_state8('start', {})
        else:
            self._configure_state8(start_after=True)

    def _configure_state8(self, *, start_after: bool = False) -> None:
        pose = self._state8_start_pose
        if not pose:
            self._show_state8_request_error('请先选择出发区/航向并同步车端，等待0x85确认。')
            return
        samples = Path.home() / 'Documents' / 'RDKVisionConsole' / 'distance_samples.csv'
        models = {}
        try:
            calibrations = [('GREEN', '横放')]
            if not self._material_only:
                calibrations.extend([('ORANGE', '横放'), ('ORANGE', '竖放')])
            if self._allow_black or self._material_only:
                calibrations.append(('BLACK', '横放'))
            for class_name, orientation in calibrations:
                model = DistanceModel.from_csv(
                    samples, class_name, orientation, '车头', 1280, 720
                )
                models[f'{class_name}:{orientation}'] = [list(point) for point in model.points]
        except (OSError, ValueError) as exc:
            self._show_state8_request_error(f'测距标定未准备好：{exc}')
            return
        speeds = self._speed_provider()
        lab_ranges = self._read_delivery_lab_ranges()
        payload = {
            'start_zone': pose['start_zone'],
            'start_pose': {'x_mm': pose['x_mm'], 'y_mm': pose['y_mm'], 'yaw_deg': pose['yaw_deg']},
            'speeds': {
                'forward_mm_s': int(speeds[0]),
                'lateral_mm_s': int(speeds[1]),
                'angular_ddeg_s': int(round(float(speeds[2]) * 10.0)),
                'diagonal_mm_s': int(speeds[3]),
            },
            'camera': {
                'block_ddeg': int(round(self.camera_preset('block') * 10)),
                'down_ddeg': int(round(self.camera_preset(True) * 10)),
                'up_ddeg': int(round(self.camera_preset(False) * 10)),
            },
            'inspection': {
                'settle_s': float(self.inspection_settle_spin.value()),
                'vote_s': float(self.inspection_vote_spin.value()),
            },
            'vision_pid_enabled': self.vision_pid_check.isChecked(),
            'delivery': {
                'target_zone': self._own_delivery_zone(),
                'alignment_mode': self.state7_alignment_combo.currentData(),
                'correction_enabled': self.state7_correction_check.isChecked(),
                'parallel_square': self.parallel_square_check.isChecked(),
            },
            'lab_ranges': lab_ranges,
            'distance_models': models,
            'allow_black_blocks': self._allow_black,
            'material_only_after_first': self._material_only,
        }
        if 'push_speed_mm_s' in self._state8_status:
            payload['speeds']['push_speed_mm_s'] = self._push_speed_provider()
        self._state8_configure_then_start = start_after
        self._request_state8('configure', payload)

    def _show_state8_request_error(self, message: str) -> None:
        self.state8_request_label.setText(message)
        self.state8_request_label.setVisible(bool(message))

    def _update_state8_buttons(self) -> None:
        status = self._state8_status
        active = bool(status.get('local_control_active'))
        state = status.get('state')
        settled = state not in ('ARMING', 'RUNNING', 'STOPPING')
        ready = bool(status.get('connected')) and not self._state8_change_pending and settled
        can_configure = ready and self._state8_start_pose is not None
        self.state8_configure_btn.setEnabled(can_configure)
        self.state8_start_btn.setEnabled(can_configure or (ready and bool(status.get('configured'))))
        self.state8_stop_btn.setEnabled(active or state == 'ARMING')
        self.state8_disable_btn.setEnabled(active and settled)

    def _request_state8(self, endpoint: str, payload: dict | None = None, method: str = 'POST') -> None:
        if endpoint in ('configure', 'start') and self._model_switch_pending:
            self._show_state8_request_error('正在切换RDK模型，请等待完成')
            return
        # RDK checks the active model and detector before arming. A cached PC
        # model-list result can be missing or stale after a service restart.
        host = str(self.vision_host).strip()
        if not host:
            self._state8_configure_then_start = False
            self._show_state8_request_error('RDK地址为空，无法访问本地状态8接口')
            return
        if endpoint == 'status':
            if self._state8_poll_pending:
                return
            self._state8_poll_pending = True
        else:
            self._show_state8_request_error('')
            if endpoint in ('configure', 'start'):
                if self._state8_change_pending:
                    return
                self._state8_change_pending = True
                self._update_state8_buttons()
            else:
                self._state8_configure_then_start = False
            self._state8_request_revision += 1
        revision = self._state8_request_revision
        request_data = None if method == 'GET' else json.dumps(payload or {}).encode('utf-8')
        url = f'http://{host}:8765/api/state8/{endpoint}'

        def worker():
            try:
                request = urllib.request.Request(
                    url, data=request_data, method=method,
                    headers={'Content-Type': 'application/json'} if request_data is not None else {},
                )
                with urllib.request.urlopen(request, timeout=1.5) as response:
                    value = json.loads(response.read().decode('utf-8'))
                self.state8_http_result.emit({'endpoint': endpoint, 'revision': revision, 'value': value, 'error': None})
            except urllib.error.HTTPError as exc:
                try:
                    detail = json.loads(exc.read()).get('error') or str(exc)
                except (OSError, ValueError):
                    detail = str(exc)
                self.state8_http_result.emit({'endpoint': endpoint, 'revision': revision, 'value': None, 'error': detail})
            except Exception as exc:
                self.state8_http_result.emit({'endpoint': endpoint, 'revision': revision, 'value': None, 'error': str(exc)})

        threading.Thread(target=worker, name=f'state8-http-{endpoint}', daemon=True).start()

    def _poll_state8_status(self) -> None:
        interval = 250 if self.current_state_id == 8 else 1000
        if self._state8_poll_timer.interval() != interval:
            self._state8_poll_timer.setInterval(interval)
        self._request_state8('status', method='GET')

    def _show_state8_vision_target(self, status: dict) -> None:
        if self.current_state_id != 8:
            return
        target = status.get('vision_target') if status.get('connected') and status.get('state') == 'RUNNING' else None
        if isinstance(target, dict):
            try:
                x1, y1, x2, y2 = map(float, target['box'])
                age_ms = float(target['age_ms'])
                class_name = target['class_name']
                if (isinstance(class_name, str) and class_name and target['sequence'] is not None
                        and 0 <= age_ms <= VISION_MAX_AGE_MS
                        and 0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
                    self._vision_updated = time.monotonic() - age_ms / 1000.0
                    self.target_bottom_fraction = y2
                    self.set_target_pos((x1 + x2) * CAMERA_WIDTH / 2,
                                        (y1 + y2) * CAMERA_HEIGHT / 2, class_name, True)
                    self.monitor_label.setText(f'RDK目标：{class_name} | 下沿 {y2 * 100:.1f}%')
                    publish(self.vision_host, target)
                    return
            except (KeyError, TypeError, ValueError):
                pass
        self.target_valid = False
        self._current_target_box = None
        self._update_vision_indicator()
        self.monitor_label.setText('等待 RDK 状态8锁定目标')
        publish(self.vision_host, None)

    def _on_state8_http_result(self, result: dict) -> None:
        endpoint = result.get('endpoint', '')
        if endpoint == 'status':
            self._state8_poll_pending = False
            if result.get('revision') != self._state8_request_revision:
                return
        elif endpoint in ('configure', 'start'):
            self._state8_change_pending = False
        start_after = endpoint == 'configure' and self._state8_configure_then_start
        if endpoint == 'configure':
            self._state8_configure_then_start = False
        error = result.get('error')
        if error:
            if endpoint != 'status':
                self._show_state8_request_error(f'状态8请求失败：{error}')
            elif self.current_state_id == 8:
                self.state8_status_label.setText(f'RDK状态8接口不可用：{error}')
            if endpoint == 'status':
                self._state8_status = {**self._state8_status, 'connected': False}
                self._show_state8_vision_target(self._state8_status)
            self._update_state8_buttons()
            return
        value = result.get('value') or {}
        if endpoint in ('configure', 'start', 'stop', 'disable') or endpoint == 'status':
            status = value
            previous_stage = self._state8_status.get('stage')
            self._state8_status = status
            self._show_latest_fault('RDK 状态8', status.get('last_fault'))
            self._show_state8_vision_target(status)
            state = str(status.get('state', '未知'))
            stage = str(status.get('stage', '等待阶段信息'))
            message = str(status.get('message', ''))
            claimed = bool(status.get('local_control_active', False))
            if claimed and not self.comm.remote_control_owner:
                self.camera_timer.stop()
                self._camera_target_ddeg = None
                self._camera_roi_requested = False
            if (stage == '检测到STM32重启' and stage != previous_stage
                    and self._state8_start_pose is not None):
                self.clear_state8_start_pose()
            self.comm.set_remote_control_owner(claimed)
            zone_name = {'SAFE_RED': '红色安全区', 'SAFE_BLUE': '蓝色安全区'}.get(status.get('delivery_zone'))
            zone_text = f' · RDK送区目标：{zone_name}' if zone_name else ''
            if 'allow_black_blocks' in status and status['allow_black_blocks'] is not None:
                zone_text += ' · 找黑块开启' if status['allow_black_blocks'] else ' · 找黑块关闭'
            if status.get('material_only_after_first'):
                zone_text += ' · 首趟后只找绿/黑'
            if status.get('configured') and status.get('push_speed_mm_s') is not None:
                zone_text += f" · RDK最终推进 {status['push_speed_mm_s']} mm/s"
            elif status.get('connected') and 'push_speed_mm_s' not in status:
                zone_text += ' · 最终推进沿用 RDK 板载速度（本车旧版 450 mm/s）'
            resume_mode = status.get('resume_search_mode')
            if resume_mode in BLOCK_TARGET_LABELS:
                round_number = status['completed_deliveries'] + 1
                search_label = block_target_label(resume_mode, status.get('allow_black_blocks', False))
                message += f'\n重启续跑：第{round_number}趟，找{search_label}'
            self.state8_status_label.setText(f'RDK状态：{state} · {stage}{zone_text}\n{message}')
            odom = status.get('odom') or {}
            if odom:
                self.state8_odom_label.setText(
                    f"RDK里程计：X={odom.get('x_mm', '?')} mm，Y={odom.get('y_mm', '?')} mm，"
                    f"航向={float(odom.get('yaw_deg', status.get('heading_deg') or 0)):.1f}° · "
                    f"ODOM龄期 {status.get('odom_age_ms', '?')} ms · 视觉龄期 {status.get('vision_age_ms', '?')} ms"
                )
            else:
                self.state8_odom_label.setText('里程计/航向：等待RDK状态包')
            self._update_state8_buttons()
            if self.current_state_id == 8:
                self.status_line.setText(f'当前状态: [8 RDK本地全流程] | {state} · {stage}')
        if endpoint == 'configure' and value.get('allow_black_blocks', False) != self._allow_black:
            self._show_state8_request_error('RDK未确认所选黑块策略，请更新RDK服务后重新同步参数')
            return
        if endpoint == 'configure' and value.get('material_only_after_first', False) != self._material_only:
            self._show_state8_request_error('RDK未确认首趟后只找绿/黑策略，请更新RDK服务并重新同步参数')
            return
        if (endpoint == 'configure' and 'push_speed_mm_s' in value
                and value['push_speed_mm_s'] != self._push_speed_provider()):
            self._show_state8_request_error('RDK 未确认当前最终推进速度，请检查板端版本并重新同步参数。')
            return
        if start_after and self.current_state_id == 8 and value.get('state') == 'CONFIGURED' and value.get('configured'):
            if value.get('delivery_zone') != self._own_delivery_zone():
                self._show_state8_request_error('RDK返回的送区目标与当前选择不一致；未启动，请更新RDK服务并重新同步参数')
                return
            self._request_state8('start', {})

    # ==================== 持续自转搜寻与闭环对准动作处理 ====================

    def _start_state7_flow(self) -> None:
        if self.action_timer.isActive():
            self.status_line.setText('当前已有流程运行；先停止后再启动状态7')
            return
        self._state7_running = True
        self._state7_completed_deliveries = 0
        self._state7_stage = 'DEPARTURE'
        self.select_state(1, preserve_state7=True)
        self._start_scatter('all')
        if self._scatter_stage is None:
            self._state7_running = False
            self._state7_stage = None

    def _state7_start_macro(self, mode: str) -> None:
        self._state7_stage = mode
        self.select_state(2 if mode == 'GREEN' else 3, preserve_state7=True)
        macro = {'GREEN': 'S2_MACRO', 'ORANGE': 'S3_ORANGE_MACRO',
                 'BLACK': 'S3_BLACK_MACRO', 'ANY': 'S3_ANY_MACRO', 'MATERIAL': 'S3_MATERIAL_MACRO'}[mode]
        self._start_macro_sequence(macro)
        if self._green_flow is not None:
            self._log_flow_event('block_search_started', mode=mode, round=self._state7_completed_deliveries + 1)
        if self._green_flow is None:
            self._state7_running = False
            self._state7_stage = None

    def _state7_start_odom_delivery(self) -> None:
        self.action_timer.stop()
        self.stop_all_actions(planned_stop=True, send_stop=False, preserve_state7=True)
        self._state7_stage = 'DELIVERY_ODOM'
        self.select_state(6, preserve_state7=True)
        self._start_state6_delivery(
            alignment_mode=self.state7_alignment_combo.currentData(),
            correction_enabled=self.state7_correction_check.isChecked(),
            preserve_state7=True)
        if self._delivery_flow is None:
            self._state7_running = False
            self._state7_stage = None

    def _state7_delivery_completed(self) -> None:
        if not self._state7_running:
            return
        self._state7_completed_deliveries += 1
        self._state7_start_macro(competition_search_mode(
            self._state7_completed_deliveries, self._allow_black, material_only=self._material_only))

    def _resume_green_search_after_center(self) -> bool:
        mode = self._green_search_resume_mode
        if mode not in ('GREEN', 'ANY', 'MATERIAL'):
            return False
        self._green_search_resume_mode = None
        self._green_search_lap.reset()
        preserve = self._state7_running
        self.action_timer.stop()
        self.stop_all_actions(planned_stop=True, send_stop=False, preserve_state7=preserve,
                              preserve_search_resume=True)
        if preserve:
            self._state7_start_macro(mode)
        else:
            self.select_state(2 if mode == 'GREEN' else 3)
            self._start_macro_sequence({'GREEN': 'S2_MACRO', 'ANY': 'S3_ANY_MACRO',
                                        'MATERIAL': 'S3_MATERIAL_MACRO'}[mode])
        return True

    def _green_search_turn_guard(self, now: float, turning: bool) -> bool:
        flow = self._green_flow
        if flow is None or flow.phase in ('WAIT_FINAL_ALIGN', 'MEASURE'):
            self._green_search_lap.reset()
            return False
        if self._green_stage != 'vision':
            return False
        odom = self._last_odom_feedback
        at, pose = odom if odom is not None else (0.0, None)
        swept = self._green_search_lap.observe(now, at, pose)
        if not turning or flow.phase not in ('SEARCH', 'ALIGN', 'FINAL_ALIGN') or abs(swept) < 360.0:
            return False
        self._log_flow_event('search_camera_full_turn', mode=self._target_flow_mode,
                             swept_deg=swept, phase=flow.phase)
        at_park = self._green_flow.parked_for_capture
        block_view = self._camera_target_ddeg == int(round(self.camera_preset('block') * 10))
        target = 'up' if at_park or block_view else 'block'
        if at_park:
            self._log_flow_event('block_park_search_exhausted', mode=self._target_flow_mode)
        if self._state7_running:
            previous = self._target_flow_mode
            next_mode = competition_search_after_lap(previous, self._state7_completed_deliveries, self._allow_black)
            if next_mode != previous:
                self._target_flow_mode = self._state7_stage = next_mode
                self._log_flow_event('block_search_fallback', round=self._state7_completed_deliveries + 1,
                                     previous_mode=previous, mode=next_mode)
        self._begin_search_camera_switch(now, target)
        return True

    def _begin_search_camera_switch(self, now, target, *, resume_final_align=False):
        self._green_search_camera_target = target
        self._green_search_resume_final_align = resume_final_align
        self._green_stage = 'search_camera_stop'
        self._green_align_stop_seq = self._send_planned_stop()
        self._green_stop_generation = self._motion_generation
        self._green_search_lap.reset()
        self.target_valid = False
        self._current_target_box = None
        self._green_tracker.reset()
        self.status_line.setText('找块切换视角：等待停车确认')

    def _green_search_camera_tick(self, now):
        if self._green_stage == 'search_camera_stop':
            if not self._green_alignment_stop_ready(now):
                return
            self._green_stage = 'search_camera_send'
        if self._green_stage == 'search_camera_send':
            if not self.switch_camera_preset(self._green_search_camera_target):
                return
            self._green_search_camera_ready_at = now + CAMERA_UP_SETTLE_S
            self._green_stage = 'search_camera_wait'
            self._green_tracker.reset()
            self.target_valid = False
        ready = self._green_search_camera_ready_at
        # Health expiry is capture time + max age, including frames with no target.
        # _vision_updated only advances for selected targets and cannot gate searching.
        if (now < ready or self._vision_healthy_until - VISION_MAX_AGE_MS / 1000.0 <= ready
                or now >= self._vision_healthy_until
                or self._image_size != (1280, 720)):
            self.status_line.setText('找块切换视角：等待稳定250ms后的新画面')
            return
        self._resume_green_search(now)
        if self._green_search_resume_final_align:
            self._green_flow.parked_for_capture = True
            self._green_flow.phase = 'FINAL_ALIGN'
            self.status_line.setText('停车后已切至物块视角，开始二次对准')
        else:
            self._green_flow.phase = 'SEARCH'
            self.status_line.setText('已切换找块视角，继续旋转搜索')

    def set_speed_provider(self, provider: Callable[[], tuple[int, int, int, int]], *,
                           push_speed_provider: Callable[[], int]) -> None:
        """Share the linear and angular speed settings with the state actions."""
        self._speed_provider = provider
        self._push_speed_provider = push_speed_provider
        self.refresh_speed_display()

    def refresh_speed_display(self, *_args) -> None:
        forward, lateral, angular = self._configured_speed()
        self.shared_speed_label.setText(
            f"状态速度：前后 {forward} / 平移 {lateral} / 斜移 {self._diagonal_speed()}"
            f" / 最终推进 {self._push_speed_provider()} mm/s"
            f" | 旋转上限：{angular / 10:g} °/s"
        )

    def _configured_speed(self) -> tuple[int, int, int]:
        forward, lateral, angular, _ = self._speed_provider()
        return int(forward), int(lateral), int(angular) * 10

    def _diagonal_speed(self) -> int:
        return int(self._speed_provider()[3])

    def _toggle_s2_spin_search(self) -> None:
        """Toggle continuous spin search for green blocks in State 2."""
        self._target_flow_mode = 'GREEN'
        if self.is_continuous_spin and self._action_cmd == "S2_SPIN_SEARCH":
            self.stop_all_actions(planned_stop=True)
            self.s1_spin_btn.setText("2. 旋转搜索绿块")
            self.s1_spin_btn.setStyleSheet("")
        else:
            if not self._start_continuous_spin("S2_SPIN_SEARCH", "自转搜寻绿色物块（使用设定角速度）", wz=1):
                return
            self.s1_spin_btn.setText("停止旋转搜索")
            self.s1_spin_btn.setStyleSheet("background-color: #FEF08A; color: #854D0E; font-weight: bold;")

    def _toggle_s3_spin_search(self) -> None:
        """Toggle continuous spin search for any valid blocks (green/black/orange) in State 3."""
        self._target_flow_mode = 'ANY'
        if self.is_continuous_spin and self._action_cmd == "S3_SPIN_SEARCH":
            self.stop_all_actions(planned_stop=True)
            self.s3_spin_btn.setText("2. 旋转搜索任意物块")
            self.s3_spin_btn.setStyleSheet("")
        else:
            if not self._start_continuous_spin("S3_SPIN_SEARCH", "自转搜寻任意物块（排除蓝色，使用设定角速度）", wz=1):
                return
            self.s3_spin_btn.setText("停止旋转搜索")
            self.s3_spin_btn.setStyleSheet("background-color: #FEF08A; color: #854D0E; font-weight: bold;")

    def _toggle_s4_spin_search(self) -> None:
        """Toggle continuous spin search for non-blue blocks in State 4."""
        if self.is_continuous_spin and self._action_cmd == "S4_SEARCH_MULTI":
            self.stop_all_actions(planned_stop=True)
            self.s4_spin_btn.setText("1. 自转搜寻物块")
            self.s4_spin_btn.setStyleSheet("")
        else:
            if not self._start_continuous_spin("S4_SEARCH_MULTI", "自转搜寻非蓝物块（使用设定角速度）", wz=1):
                return
            self.s4_spin_btn.setText("停止自转搜寻")
            self.s4_spin_btn.setStyleSheet("background-color: #FEF08A; color: #854D0E; font-weight: bold;")

    def _toggle_s5_spin_search(self) -> None:
        """Toggle continuous spin search for safe zone in State 5."""
        if self.is_continuous_spin and self._action_cmd == "S5_SPIN_SEARCH":
            self.stop_all_actions(planned_stop=True)
            self.s5_spin_btn.setText("2. 自转搜寻安全区")
            self.s5_spin_btn.setStyleSheet("")
        else:
            if not self._start_continuous_spin("S5_SPIN_SEARCH", "自转搜寻安全区（使用设定角速度）", wz=-1):
                return
            self.s5_spin_btn.setText("停止自转搜寻")
            self.s5_spin_btn.setStyleSheet("background-color: #FEF08A; color: #854D0E; font-weight: bold;")

    def _start_continuous_spin(self, cmd_id: str, desc: str, wz: int = 180) -> bool:
        """周期发送旋转指令，实际运行时间取决于底盘固件。"""
        if not self._can_start_action(require_vision=True):
            return False
        self._prepare_flow_start()
        self.is_continuous_spin = True
        self._continuous_spin_vision_lost_since = None
        self._action_cmd = cmd_id
        self.active_action_name = desc
        self._active_vx = 0
        self._active_vy = 0
        self._active_wz = wz
        self.action_timer.start(50)  # 20 Hz
        self.status_line.setText(f"当前动作: [{desc}] 运行中... (持续发送旋转指令；实际时长受底盘固件限制，随时按急停)")
        self.sub_action_triggered.emit(desc)
        return True

    def _start_vision_alignment(self, cmd_id: str, desc: str) -> None:
        """启动视觉闭环对准动作：根据目标中心与画面正中央 X=640 的误差 error_x 进行 PID 调整。"""
        if not self._can_start_action(require_target=True):
            return
        self._prepare_flow_start()
        self.is_closed_loop_align = True
        self._closed_loop_target_missing_since = None
        self._closed_loop_searching = False
        self._action_cmd = cmd_id
        self.active_action_name = desc
        self.align_settle_count = 0
        self.action_timer.start(50)  # 20 Hz
        self.status_line.setText(f"当前动作: [{desc}] 视觉闭环回正中... (基准中央 X=640, 死区 ±{ALIGN_DEADBAND_PX:.0f}px)")
        self.sub_action_triggered.emit(desc)

    def _start_vision_approach(self, cmd_id: str, desc: str, stop_y: float = TARGET_NEAR_CENTER_Y) -> None:
        """启动视觉闭环逼近动作：前冲逼近目标，并在垂直高度到达停车线时刹停。"""
        if not self._can_start_action(require_target=True):
            return
        self._prepare_flow_start()
        self.is_closed_loop_approach = True
        self._closed_loop_target_missing_since = None
        self._closed_loop_searching = False
        self._action_cmd = cmd_id
        self.active_action_name = desc
        self._stop_target_y = stop_y
        self.near_settle_count = 0
        self._approach_last_seq = None
        self._approach_error_frames = 0
        self._approach_correcting = False
        self.action_timer.start(50)  # 20 Hz
        self.status_line.setText(f"当前动作: [{desc}] 直冲逼近中... (目标停车线 cy>={stop_y:.0f}px)")
        self.sub_action_triggered.emit(desc)

    # ==================== 底层动作执行与定时器管理 ====================

    def _exec_sub_action(self, cmd_id: str, desc: str, duration_s: float = 0.0, vx: int = 0, vy: int = 0, wz: int = 0) -> None:
        """Execute atomic sub-action with duration."""
        if self.packed_action_busy():
            self.status_line.setText('打包动作尚未结束或状态未知')
            return
        if duration_s > 0 and not self._can_start_action():
            return
        self._prepare_flow_start()
        self.active_action_name = desc
        self.status_line.setText(f"当前动作: [{desc}] 运行中...")
        self.sub_action_triggered.emit(desc)

        if duration_s > 0:
            self._action_cmd = cmd_id
            self._action_remaining_ticks = int(duration_s * 20)  # 20Hz
            self._active_vx = vx
            self._active_vy = vy
            self._active_wz = wz
            self.action_timer.start(50)  # 50ms = 20Hz
        else:
            self.status_line.setText(f"当前动作: [{desc}] 执行完成")

    def _can_start_action(self, require_vision: bool = False, require_target: bool = False,
                          allow_busy: bool = False) -> bool:
        if self._model_switch_pending:
            self.status_line.setText('正在切换RDK模型，等待实时推理检查完成')
            return False
        if ((require_vision or require_target) and self._vision_supports_block_flow is False
                and self.current_state_id in (1, 2, 3, 7)):
            self.status_line.setText('当前所选模型不含绿/橙类别，请选择支持抓块的比赛模型')
            return False
        if self.packed_action_busy() and not allow_busy:
            self.status_line.setText('打包动作尚未结束或状态未知，请先确认底盘状态')
            return False
        if not self.comm.is_connected:
            self.status_line.setText("未连接底盘，无法开始动作")
            return False
        if self.manual_motion_active():
            self.status_line.setText("请先松开手动方向键")
            return False
        now = time.monotonic()
        if (require_vision or require_target) and now >= self._vision_healthy_until:
            self.status_line.setText("视觉数据不可用，请确认 YOLO 正在运行")
            return False
        if require_target and (not self.target_valid or now - self._vision_updated > VISION_MAX_AGE_MS / 1000.0):
            self.status_line.setText("没有新鲜的目标检测，无法开始动作")
            return False
        return True

    def _send_servo_cmd(self, servo_id: int, angle_ddeg: int, desc: str) -> None:
        if servo_id == 1:
            self.set_camera_target(angle_ddeg)
            self.status_line.setText(f'{desc}：请查看底盘电控的舵机反馈')
            return
        # 电控安全防护：爪子/推料机构（ID=2）未做实车角度标定，严禁发送，防止堵转烧舵机！
        if servo_id == 2:
            self.status_line.setText("爪子/推料机构待硬件标定，已强制拦截不发（防烧保护生效）")
            self.sub_action_triggered.emit("推料/爪子待标定已拦截")
            return

        seq = self.comm.get_next_seq()
        try:
            raw = servo_frame(seq, servo_id, angle_ddeg)
        except ValueError as exc:
            self.status_line.setText(f"舵机命令未发送：{exc}")
            return
        sent = self.comm.send_frame(raw)
        self.status_line.setText(f"{desc} 已发送，等待底盘反馈" if sent else f"{desc} 未发送：连接不可用")
        self.sub_action_triggered.emit(desc)

    def _exec_reset_odom(self) -> None:
        if self.packed_action_busy():
            self.status_line.setText('打包动作期间不能设置原点')
            return
        seq = self.comm.get_next_seq()
        raw = reset_odom_frame(seq)
        sent = self.comm.send_frame(raw)
        self._pending_state_reset_seq = seq if sent else None
        if sent:
            QTimer.singleShot(2000, lambda: self._expire_state_reset(seq))
        self.status_line.setText("里程计归零已发送，等待底盘反馈" if sent else "里程计归零未发送：连接不可用")
        self.sub_action_triggered.emit("RESET_ODOM")

    def _expire_state_reset(self, seq: int) -> None:
        if self._pending_state_reset_seq == seq:
            self._pending_state_reset_seq = None
            self.status_line.setText("里程计归零反馈超时，请检查底盘状态")

    def _target_distance_model(self, class_name, target_box):
        orientation = '横放'
        if class_name == 'ORANGE' and target_box is not None:
            x1, y1, x2, y2 = map(float, target_box)
            orientation = '竖放' if (y2 - y1) > (x2 - x1) else '横放'
        return DistanceModel.from_csv(
            Path.home() / 'Documents' / 'RDKVisionConsole' / 'distance_samples.csv',
            class_name, orientation, '车头', 1280, 720), orientation

    def _start_green_measure_capture(self, target_mode='GREEN') -> None:
        target_mode = str(target_mode).upper()
        if target_mode not in ('GREEN', 'ANY'):
            self.status_line.setText(f'未知目标流程：{target_mode}')
            return
        self._target_flow_mode = target_mode
        if not self._can_start_action(require_vision=True, require_target=True):
            return
        allowed = block_target_classes(target_mode, self._allow_black)
        if self.target_class not in allowed or self._image_size != (1280, 720):
            self.status_line.setText('需要 1280×720 的新鲜目标（状态2仅绿色；状态3按找黑块开关筛选）')
            return
        needs_alignment = abs(self.error_x) > GreenFlow.ALIGN_PX
        if needs_alignment:
            self.status_line.setText('目标尚未居中；先执行对准步骤，再单独测距抓捕')
            return
        try:
            model, orientation = self._target_distance_model(self.target_class, self._current_target_box)
        except DistanceCalibrationError as exc:
            self.status_line.setText(f'{self.target_class}标定数据不可用：{exc}')
            return
        target_box = self._current_target_box
        target_class = self.target_class
        model_key = (target_class, orientation)
        self._prepare_flow_start()
        self._target_flow_mode = target_mode
        self._green_model = model
        self._green_model_target = model_key
        self._green_flow = self._new_green_flow(time.monotonic())
        self._green_lock_box = target_box
        if target_box is not None:
            self._green_tracker.seed({'class_name': target_class, 'box': list(target_box)}, 1280, 720)
        self._green_flow.phase = 'MEASURE'
        self._green_stage = 'vision'
        self._green_capture_step_only = True
        self._green_capture_target_class = target_class
        self._green_capture_open_action = ACTION_GRIPPER_OPEN_SMALL
        self._green_busy_retry_count = 0
        self._green_retry_not_before = 0.0
        self._green_stage_started = time.monotonic()
        self._green_stop_generation = self._motion_generation
        self._green_samples = []
        self._green_sample_seq = self._vision_seq
        self._action_cmd = 'S2_GREEN_FLOW'
        self.action_timer.start(50)
        self.status_line.setText(f'等待停车反馈，采集 5 帧并测距抓捕 {target_class}（{orientation}）')

    def _start_return_center(self, target_zone=None, chained_delivery=False, phase='SPIN_SEARCH',
                             step_only=False, preserve_state7=False,
                             preserve_search_resume=False):
        visual_search = phase in ('SPIN_SEARCH', 'VISUAL_CENTER')
        if visual_search:
            if not self._can_start_action(require_vision=True, allow_busy=True):
                message = self.status_line.text()
                if getattr(self, '_is_macro_running', False) and self.action_timer.isActive():
                    self.stop_all_actions(planned_stop=True, preserve_state7=preserve_state7,
                                          preserve_search_resume=preserve_search_resume)
                    self.status_line.setText(f'回中心未启动：{message}')
                return
            now = time.monotonic()
            m = self.delivery_map
            if (m is None or not m.is_anchored or not math.isfinite(m.map_yaw_deg)):
                message = '先确认地图锚点；流程可在有效里程计恢复后继续'
                if getattr(self, '_is_macro_running', False) and self.action_timer.isActive():
                    self.status_line.setText(f'回中心暂未启动：{message}')
                    return
                self.status_line.setText(message)
                return
        elif not self.comm.is_connected:
            self.status_line.setText('未连接底盘，无法开始回中心点')
            return
        if (self.action_timer.isActive() and self._center_return_flow is None
                and (self._scatter_stage is not None or self._delivery_flow is not None
                     or self._green_flow is not None)):
            self.status_line.setText('已有自动流程运行，完成或停止后再启动回中心')
            return
        manual_zone = bool(getattr(self, '_delivery_zone_manual', False))
        if manual_zone:
            zone = target_zone if target_zone in ('SAFE_BLUE', 'SAFE_RED') else self._delivery_zone
        else:
            # Refresh an automatically detected old selection from the current
            # camera view. This prevents yesterday's/last-run side from defining
            # the heading while the camera is now facing the opposite zone.
            zone = self._infer_visible_delivery_zone()
            if zone is not None and zone != self._delivery_zone:
                self._delivery_zone = zone
                self._update_delivery_zone_buttons()
            elif zone is None and self._delivery_zone is not None:
                self._delivery_zone = None
                self._update_delivery_zone_buttons()
        if zone is None and phase == 'RELOCALIZE':
            zone = self._infer_visible_delivery_zone()
            if zone is not None:
                self._delivery_zone = zone
                self._delivery_zone_manual = False
                self._update_delivery_zone_buttons()
        if zone is None and phase == 'RELOCALIZE':
            self.status_line.setText('请先选择红/蓝安全区，或确保画面中只识别到一个安全区后再重定位')
            return
        initially_busy = self.packed_action_busy() or not self._motion_ready()
        if not initially_busy:
            self.stop_all_actions(planned_stop=True, send_stop=False, preserve_state7=preserve_state7,
                                  preserve_search_resume=preserve_search_resume)
        self._center_return_flow = CenterReturnFlow(
            target_zone=zone, now=time.monotonic(), vision_pid=self.vision_pid_check.isChecked())
        flow_phase = 'SPIN_SEARCH' if phase == 'VISUAL_CENTER' else phase
        self._center_return_flow.phase = flow_phase
        self._center_chained_delivery = chained_delivery
        self._center_step_only = bool(step_only)
        self._center_step_phase = phase if step_only else None
        self._last_relocalize_result = None
        self._action_cmd = 'S5_RETURN_CENTER'
        self._center_waiting_idle = True
        self._center_wait_started = time.monotonic()
        self._center_wait_generation = self._motion_generation
        self._center_relocalize_stop_time = None
        self._center_relocalize_stop_generation = 0
        self._center_relocalize_frame = None
        self._center_relocalize_last_sent_at = None
        self._center_relocalize_attempts = 0
        self.action_timer.start(50)
        prefix = '当前动作结束后继续；' if initially_busy else ''
        zone_label = zone or '视觉首次识别后自动锁定'
        self.status_line.setText(f'{prefix}回中心点流程已启动：阶段 [{phase}]，目标安全区 [{zone_label}]')

    def _exec_relocalize_center(self) -> None:
        """手动向 32 下发重定位到中心点，航向随当前选择的安全区。"""
        self._start_return_center(target_zone=self._delivery_zone, chained_delivery=False,
                                  phase='RELOCALIZE', step_only=True)

    def _return_center_tick(self, now):
        if not self.comm.is_connected:
            self.status_line.setText('RDK 通信暂断：保留回中心阶段，恢复连接后继续')
            return
        if self._center_waiting_idle:
            if (self._motion_generation > self._center_wait_generation
                    and self._packed_pending is None and self._motion_ready()):
                self._center_waiting_idle = False
                self.status_line.setText('底盘已报告空闲，开始回中心阶段')
            else:
                self.status_line.setText('回中心已排队：保留当前阶段，等待底盘空闲反馈')
                return
        m = self.delivery_map
        odom_ok = bool(m is not None and m.is_anchored and m.has_received_pose and m.pose_valid
                       and self._last_odom_feedback is not None and now - self._last_odom_feedback[0] <= 0.5
                       and self._last_odom_feedback[1].get('valid'))

        vision_ok = (now < self._vision_healthy_until)
        dets = getattr(self, '_latest_detections', [])
        rw = float(self._image_size[0]) if self._image_size else 1280.0
        rh = float(self._image_size[1]) if self._image_size else 720.0

        center_visible = False
        center_cx = 640.0
        center_bottom = 0.0
        safe_visible = False
        safe_cx = 640.0
        safe_red_visible = False
        safe_red_cx = 640.0
        safe_red_box = None
        safe_blue_visible = False
        safe_blue_cx = 640.0
        safe_blue_box = None
        middle_visible = False
        middle_cx = 640.0
        middle_centers = []

        target_zone_name = self._center_return_flow.target_zone
        heading_zone = self._safe_zone_from_current_heading(now)
        for d in dets:
            if not isinstance(d, dict) or not isinstance(d.get('box'), list) or len(d['box']) != 4:
                continue
            cls = d.get('class_name')
            if cls in ('SAFE_RED', 'SAFE_BLUE') and cls != heading_zone:
                continue
            x1, y1, x2, y2 = map(float, d['box'])
            cx = (x1 + x2) / 2.0 * CAMERA_WIDTH / rw
            bottom = y2 / rh
            if cls == 'Center':
                center_visible = True
                center_cx = cx
                center_bottom = max(center_bottom, bottom)
            elif cls == 'SAFE_RED':
                safe_red_visible = True
                safe_red_cx = cx
                safe_red_box = (x1 * CAMERA_WIDTH / rw, x2 * CAMERA_WIDTH / rw)
                if target_zone_name == cls:
                    safe_visible = True
                    safe_cx = cx
            elif cls == 'SAFE_BLUE':
                safe_blue_visible = True
                safe_blue_cx = cx
                safe_blue_box = (x1 * CAMERA_WIDTH / rw, x2 * CAMERA_WIDTH / rw)
                if target_zone_name == cls:
                    safe_visible = True
                    safe_cx = cx
            elif cls == 'MIDDLE':
                middle_centers.append(cx)

        # MIDDLE is shared between the two areas. Do not let a divider seen
        # inside SAFE_BLUE satisfy a stale/manual SAFE_RED target (or vice versa).
        selected_zone = target_zone_name
        if selected_zone is None:
            if safe_red_visible and safe_blue_visible:
                selected_zone = 'SAFE_RED' if abs(safe_red_cx - 640.0) <= abs(safe_blue_cx - 640.0) else 'SAFE_BLUE'
            elif safe_red_visible:
                selected_zone = 'SAFE_RED'
            elif safe_blue_visible:
                selected_zone = 'SAFE_BLUE'
        selected_box = safe_red_box if selected_zone == 'SAFE_RED' else safe_blue_box if selected_zone == 'SAFE_BLUE' else None
        if selected_box is not None:
            associated_middle = [cx for cx in middle_centers if selected_box[0] <= cx <= selected_box[1]]
            if associated_middle:
                middle_visible = True
                middle_cx = min(associated_middle, key=lambda value: abs(value - 640.0))

        obs = CenterReturnObservation(
            odom_ok=odom_ok,
            x=m.map_x_mm if odom_ok else 1500.0,
            y=m.map_y_mm if odom_ok else 1500.0,
            yaw_deg=m.map_yaw_deg if odom_ok else 0.0,
            vision_ok=vision_ok,
            sequence=self._vision_seq,
            center_visible=center_visible,
            center_cx=center_cx,
            center_bottom=center_bottom,
            safe_visible=safe_visible,
            safe_cx=safe_cx,
            safe_red_visible=safe_red_visible,
            safe_red_cx=safe_red_cx,
            safe_blue_visible=safe_blue_visible,
            safe_blue_cx=safe_blue_cx,
            middle_visible=middle_visible,
            middle_cx=middle_cx,
            relocalize_result=(self._last_relocalize_result[1]
                               if self._last_relocalize_result is not None else None),
        )

        forward, lateral, angular = self._configured_speed()
        kind, vx, vy, wz, msg = self._center_return_flow.step(
            now, obs, forward, lateral, angular, diagonal_speed=self._diagonal_speed())

        # 自动识别到的红/蓝区成为本次流程和后续送区的显式目标。
        if self._center_return_flow.target_zone in ('SAFE_RED', 'SAFE_BLUE'):
            if self._delivery_zone != self._center_return_flow.target_zone:
                self._delivery_zone = self._center_return_flow.target_zone
                self._delivery_zone_manual = False
                self._update_delivery_zone_buttons()

        if self._center_step_only and kind not in ('relocalize', 'done', 'fault', 'relocalize_skipped'):
            phase = self._center_return_flow.phase
            step_phase = self._center_step_phase
            allowed = {
                'SPIN_SEARCH': {'SPIN_SEARCH', 'CENTER_CONFIRM_ALIGN', 'CENTER_CONFIRM_HOLD',
                                'APPROACH_CENTER', 'CENTER_LOSS_WAIT', 'WAIT_CENTER_OVERSHOOT',
                                'CENTER_OVERSHOOT', 'WAIT_ALIGN_SAFE'},
                'VISUAL_CENTER': {'SPIN_SEARCH', 'ODOM_CENTER', 'CENTER_CONFIRM_ALIGN',
                                  'CENTER_CONFIRM_HOLD', 'APPROACH_CENTER',
                                  'CENTER_LOSS_WAIT', 'WAIT_CENTER_OVERSHOOT', 'CENTER_OVERSHOOT', 'WAIT_ALIGN_SAFE'},
                'ODOM_CENTER': {'ODOM_CENTER', 'CENTER_CONFIRM_ALIGN', 'CENTER_CONFIRM_HOLD',
                                'APPROACH_CENTER', 'CENTER_LOSS_WAIT', 'WAIT_CENTER_OVERSHOOT',
                                'CENTER_OVERSHOOT', 'WAIT_ALIGN_SAFE'},
                'APPROACH_CENTER': {'APPROACH_CENTER', 'CENTER_LOSS_WAIT', 'SPIN_SEARCH',
                                    'CENTER_CONFIRM_ALIGN', 'CENTER_CONFIRM_HOLD',
                                    'WAIT_CENTER_OVERSHOOT', 'CENTER_OVERSHOOT'},
                'ALIGN_SAFE': {'ALIGN_SAFE'},
                'RELOCALIZE': {'RELOCALIZE', 'RELOCALIZE_PENDING'},
            }.get(step_phase, {step_phase})
            if phase not in allowed:
                if kind != 'stop':
                    self._send_flow_stop()
                self.stop_all_actions(planned_stop=True)
                self.status_line.setText(f'分步完成：{msg}')
                return

        if kind == 'velocity':
            self.comm.send_frame(velocity_frame(self.comm.get_next_seq(), vx, vy, wz))
            self.status_line.setText(f'回中心点：{msg}')
        elif kind == 'stop':
            sent = self._send_flow_stop()
            if not sent:
                self.status_line.setText('停车帧未入发送队列；回中心阶段保留并重试')
                return
            if self._center_return_flow.phase == 'RELOCALIZE':
                self._center_relocalize_stop_time = now
                self._center_relocalize_stop_generation = self._motion_generation
            self.status_line.setText(f'回中心点：{msg}')
            if (self._center_step_only and self._center_step_phase == 'VISUAL_CENTER'
                    and self._center_return_flow.phase == 'WAIT_ALIGN_SAFE'):
                self.stop_all_actions(planned_stop=True, send_stop=False)
                self.status_line.setText(f'分步完成：已回到中心（{msg}）；可继续状态 4 送区步骤')
                return
        elif kind == 'wait':
            self.status_line.setText(f'回中心点：{msg}')
        elif kind == 'relocalize':
            target_yaw = 270.0 if self._center_return_flow.target_zone == 'SAFE_BLUE' else 90.0
            try:
                if self._center_relocalize_stop_time is None:
                    stopped = self._send_flow_stop()
                    if not stopped:
                        self.status_line.setText('重定位前停车帧未入队；保留阶段并重试')
                        return
                    self._center_relocalize_stop_time = now
                    self._center_relocalize_stop_generation = self._motion_generation
                    self.status_line.setText('已请求停车；收到新鲜空闲反馈后立即重定位')
                    return
                fresh_idle = (
                    self._motion_generation > self._center_relocalize_stop_generation
                    and self._motion_ready()
                )
                if not fresh_idle:
                    self.status_line.setText('等待底盘新鲜空闲反馈后重定位')
                    return
                seq = self.comm.get_next_relocalize_seq()
                frame = relocalize_frame(seq, 1500, 1500, int(target_yaw * 1000))
                sent = self.comm.send_frame(frame)
            except Exception as exc:
                self.status_line.setText(f'重定位请求发送失败：{exc}')
                return
            if not sent:
                self.status_line.setText('重定位请求未入发送队列；保留阶段并重试')
                return
            self._last_relocalize_result = None
            self._center_relocalize_frame = frame
            self._center_relocalize_last_sent_at = now
            self._center_relocalize_attempts = 1
            self._center_return_flow.mark_relocalize_sent(seq, now)
            self.status_line.setText(f'已发送一次重定位请求（SEQ {seq}），等待 STM32 确认')
        elif kind == 'retry_relocalize':
            flow = self._center_return_flow
            if flow is None:
                return
            if self._center_relocalize_attempts >= RELOCALIZE_ACK_RETRY_MAX:
                flow.mark_relocalize_retry(now, 2.0)
                self._stop_after_delivery_fault('回中心重定位未收到匹配回执')
                return
            frame = self._center_relocalize_frame
            if frame is None:
                flow.mark_relocalize_retry(now, 1.5)
                self.status_line.setText('重定位帧尚未保存；保持步骤并等待重试')
                return
            sent = self.comm.send_frame(frame)
            flow.mark_relocalize_retry(now, 1.5)
            self._center_relocalize_last_sent_at = now
            if sent:
                self._center_relocalize_attempts += 1
                self.status_line.setText(
                    f'未收到重定位回执，原 SEQ 重发（{self._center_relocalize_attempts}/'
                    f'{RELOCALIZE_ACK_RETRY_MAX}）')
            else:
                self.status_line.setText('重定位重试帧暂未入发送队列；保留当前阶段')
        elif kind == 'done':
            target_zone = self._center_return_flow.target_zone
            target_yaw = 270.0 if target_zone == 'SAFE_BLUE' else 90.0
            if self.delivery_map:
                try:
                    self.delivery_map.set_relocalized_pose(1500.0, 1500.0, target_yaw)
                except (AttributeError, ValueError) as exc:
                    self._stop_after_delivery_fault(f'回中心重定位后地图更新失败：{exc}')
                    return
            if self._center_return_flow.relocalize_seq is None:
                self.stop_all_actions(planned_stop=True)
                self.status_line.setText('回中心点流程完成')
                return
            if self._green_search_resume_mode in ('GREEN', 'ANY', 'MATERIAL'):
                self._resume_green_search_after_center()
                return
            chained = getattr(self, '_center_chained_delivery', False)
            held_item = getattr(self, '_held_item_class', 'GREEN')
            target_type = 'CASUALTY' if held_item == 'ORANGE' else 'MATERIAL'

            if chained:
                self.action_timer.stop()
                self._center_return_flow = None
                self._center_chained_delivery = False
                self._center_step_only = False
                self._center_step_phase = None
                self._action_cmd = ''
                self._start_delivery(phase='ALIGN', target_type=target_type, step_only=False,
                                     preserve_state7=self._state7_running)
                if self._delivery_flow is not None:
                    self.status_line.setText(f'收到 STM32 重定位成功回执，开始送安全区流程（{target_type}）')
                else:
                    self.status_line.setText('重定位成功并已更新中心地图位置；送区流程未能启动，请检查当前状态')
            else:
                self.stop_all_actions(planned_stop=True)
                self.status_line.setText(f'收到 STM32 重定位成功回执：中心 (1500, 1500)，航向 {target_yaw:.0f}°')
        elif kind == 'fault':
            self._stop_after_delivery_fault(f'回中心点故障：{msg}')
        elif kind == 'relocalize_skipped':
            if self._green_search_resume_mode in ('GREEN', 'ANY', 'MATERIAL'):
                self._resume_green_search_after_center()
                return
            chained = getattr(self, '_center_chained_delivery', False)
            if chained:
                held_item = getattr(self, '_held_item_class', 'GREEN')
                target_type = 'CASUALTY' if held_item == 'ORANGE' else 'MATERIAL'
                self.action_timer.stop()
                self._center_return_flow = None
                self._center_chained_delivery = False
                self._center_step_only = False
                self._center_step_phase = None
                self._action_cmd = ''
                self._start_delivery(phase='ALIGN', target_type=target_type, step_only=False,
                                     preserve_state7=self._state7_running)
                if self._delivery_flow is not None:
                    self.status_line.setText(f'{msg}；地图未改，跳过重定位并继续视觉送区（{target_type}）')
                else:
                    self.status_line.setText(f'{msg}；地图未改，送区未能启动：{self.status_line.text()}')
            else:
                self.stop_all_actions(planned_stop=True)
                self.status_line.setText(f'{msg}；地图保持原值，流程结束')

    def _choose_delivery_zone(self, zone):
        if (self._state8_change_pending or self._state8_status.get('state') in ('RUNNING', 'ARMING')):
            self.status_line.setText('RDK正在启动或运行，请先停止再切换送区目标')
            return
        if self._delivery_flow is not None or self._center_return_flow is not None:
            self.status_line.setText('送安全区运行中，请先停止再切换目标')
            return
        self._delivery_zone = zone
        self._delivery_zone_manual = True
        self._safe_lock_box = None
        self.target_valid = False
        self._update_delivery_zone_buttons()
        suffix = '；同步本地参数后应用新送区并从头开始' if self.current_state_id == 8 else ''
        self.status_line.setText('已选择' + ('红色' if zone == 'SAFE_RED' else '蓝色') + '安全区' + suffix)

    def _update_delivery_zone_buttons(self):
        zone = self._delivery_zone
        red_selected = zone == 'SAFE_RED'
        blue_selected = zone == 'SAFE_BLUE'
        if getattr(self, 'safe_red_btn', None) is not None:
            self.safe_red_btn.setStyleSheet(
                'background-color:#FECACA;color:#991B1B;border:3px solid #991B1B;font-weight:bold;'
                if red_selected else
                'background-color:#FEE2E2;color:#991B1B;border:1px solid #FCA5A5;font-weight:bold;')
        if getattr(self, 'safe_blue_btn', None) is not None:
            self.safe_blue_btn.setStyleSheet(
                'background-color:#BFDBFE;color:#1E3A8A;border:3px solid #1E3A8A;font-weight:bold;'
                if blue_selected else
                'background-color:#DBEAFE;color:#1E3A8A;border:1px solid #93C5FD;font-weight:bold;')
        description = ('未选择（状态4请先选择；状态5可自动识别）' if zone is None else
                       f'当前目标：{"红色" if red_selected else "蓝色"}安全区'
                       + ('（手选）' if self._delivery_zone_manual else '（视觉自动）'))
        selection_label = getattr(self, 'delivery_zone_selection_label', None)
        if selection_label is not None:
            selection_label.setText(description)
            selection_label.setStyleSheet('color:#1F3446;font-weight:bold;')
        for label in (getattr(self, 'delivery_zone_label4', None), getattr(self, 'delivery_zone_label5', None)):
            if label is not None:
                label.setText(description + '；可用上方红/蓝按钮切换')

    def _infer_visible_delivery_zone(self):
        """Return a unique fresh safe-zone class from the current detections."""
        if time.monotonic() >= getattr(self, '_vision_healthy_until', 0.0):
            return None
        zone = self._safe_zone_from_current_heading()
        if zone is not None and any(isinstance(d, dict) and d.get('class_name') == zone
                                    for d in (getattr(self, '_latest_detections', []) or [])):
            return zone
        return None

    def _own_delivery_zone(self):
        """Honor an explicit delivery selection before inferring from the start pose."""
        if self._delivery_zone_manual and self._delivery_zone in ('SAFE_RED', 'SAFE_BLUE'):
            return self._delivery_zone
        zone_id = getattr(self.delivery_map, 'active_zone_id', None)
        if zone_id in (1, 2):
            return 'SAFE_RED'
        if zone_id in (3, 4):
            return 'SAFE_BLUE'
        departure = getattr(self, '_departure_relocalize_target', None)
        if isinstance(departure, (tuple, list)) and len(departure) >= 2:
            if departure[1] > 1500:
                return 'SAFE_RED'
            if departure[1] < 1500:
                return 'SAFE_BLUE'
        m = self.delivery_map
        if m is not None and math.isfinite(m.map_y_mm):
            if m.map_y_mm > 1500:
                return 'SAFE_RED'
            if m.map_y_mm < 1500:
                return 'SAFE_BLUE'
        if self._delivery_zone in ('SAFE_RED', 'SAFE_BLUE'):
            return self._delivery_zone
        return None

    def _delivery_unload_step(self, *, first):
        if self._held_item_class == 'ORANGE' or self._held_green_count >= 2:
            return 'RELEASE' if first else 'PUSH'
        return 'PUSH' if first else 'RELEASE_AFTER_PUSH'

    def _start_state6_delivery(self, phase=None, alignment_mode=None,
                               correction_enabled=None, preserve_state7=False):
        # QPushButton.clicked emits a bool; never interpret it as the optional phase.
        if isinstance(phase, bool):
            phase = None
        if phase in ('UNLOAD_FIRST', 'UNLOAD_SECOND'):
            phase = self._delivery_unload_step(first=phase == 'UNLOAD_FIRST')
        manual_zone = (self._delivery_zone_manual
                       and self._delivery_zone in ('SAFE_RED', 'SAFE_BLUE'))
        zone = self._delivery_zone if manual_zone else self._own_delivery_zone()
        if zone is None:
            self.status_line.setText('无法判断己方半场；请先选择1～4号出发区或设置红/蓝安全区')
            return
        target_type = ('CASUALTY' if getattr(self, '_held_item_class', 'GREEN') == 'ORANGE'
                       else 'MATERIAL')
        center_x, center_y = OWN_HALF_CENTER_MM[zone]
        alignment_mode = alignment_mode or self.state6_alignment_combo.currentData()
        if correction_enabled is None:
            correction_enabled = self.state6_correction_check.isChecked()
        correction_enabled = bool(correction_enabled)
        item_name = '伤员' if target_type == 'CASUALTY' else '物资'
        phase_labels = {
            'HOME_HEADING': '原地按航向面向己方安全区',
            'CENTER': '里程计平移到中心与己方场地底边的中点',
            'FACE': '按航向转向并视觉对准安全区中心',
            'SQUARE': '视觉校正车身与安全区',
            'SHIFT': '物资左移12 cm / 伤员右移11 cm',
            'APPROACH': '视觉逼近安全区停车线',
            'FINAL_ALIGN': '最终视觉对准',
            'RELEASE': '大张爪',
            'RELEASE_AFTER_PUSH': '物资到线后张爪',
            'PUSH': '视觉前推物块入区',
            'EXIT': f'退出安全区并转向{SafeDeliveryFlow.EXIT_TURN_DEG:g}°',
        }
        selected_phase = phase or 'HOME_HEADING'
        previous_flow = self._delivery_flow
        self._start_delivery(phase=selected_phase, target_type=target_type,
                             step_only=phase is not None,
                             zone_override=zone, center_target=(center_x, center_y),
                             center_tolerance_mm=OWN_HALF_CENTER_TOLERANCE_MM,
                             lateral_shift_mm=SafeDeliveryFlow.LATERAL_SHIFT_MM[target_type],
                             vision_alignment_mode=alignment_mode,
                             vision_correction_enabled=correction_enabled,
                             preserve_state7=preserve_state7)
        if self._delivery_flow is not None and self._delivery_flow is not previous_flow:
            self._delivery_zone = zone
            self._delivery_zone_manual = manual_zone
            self._update_delivery_zone_buttons()
            if phase is not None:
                self.status_line.setText(
                    f'状态6分步已启动：{phase_labels.get(phase, phase)}；'
                    f'完成当前阶段后停车，请手动点击下一步')
                return
            alignment_name = {
                'PURPLE_EDGE': '紫色安全区弧线', 'MIDDLE_BLACK': 'MIDDLE 黑线',
                'FUSED': 'MIDDLE 优先融合',
            }.get(alignment_mode, '视觉')
            self.status_line.setText(
                f'状态6：准备前往己方半场中心 ({center_x:.0f}, {center_y:.0f}) mm 并面向'
                f'{("红" if zone == "SAFE_RED" else "蓝")}区；之后使用'
                f'{alignment_name}校正'
                f'{("开启" if correction_enabled else "关闭，跳过第3步")}'
                f'{("物资左移" if target_type == "MATERIAL" else "伤员右移")}{SafeDeliveryFlow.LATERAL_SHIFT_MM[target_type] / 10:g} cm后继续送区')

    def _start_delivery(self, phase=None, target_type=None, step_only=None,
                        zone_override=None, center_target=None, center_tolerance_mm=None,
                        lateral_shift_mm=None, vision_alignment_mode=None,
                        vision_correction_enabled=True, preserve_state7=False):
        if step_only is None:
            step_only = phase is not None
        debug_phase = phase if step_only else None
        if phase == 'TURN_SAFE':
            phase = 'FACE'
            debug_phase = 'FACE'
        flow_phase = 'REVERSE' if phase == 'EXIT' else phase
        vision_phases = ('FACE', 'SQUARE', 'ALIGN', 'APPROACH', 'FINAL_ALIGN')
        if not self._can_start_action(require_vision=phase is None or phase in vision_phases,
                                      allow_busy=True):
            return
        if self.action_timer.isActive():
            self.status_line.setText('请先停止当前动作')
            return
        detected_zone = self._infer_visible_delivery_zone()
        if zone_override in ('SAFE_RED', 'SAFE_BLUE'):
            zone = zone_override
        elif self._delivery_zone_manual:
            zone = self._delivery_zone
        else:
            zone = detected_zone or self._delivery_zone
            if detected_zone is not None and detected_zone != self._delivery_zone:
                self._delivery_zone = detected_zone
                self._update_delivery_zone_buttons()
        if not zone:
            self.status_line.setText('请先点击红/蓝安全区按钮选择送区目标')
            return
        if phase == 'RELEASE_AFTER_PUSH' and step_only and self._manual_material_stop_zone != zone:
            self.status_line.setText('请先完成当前安全区的物资夹持推进，再停车张爪')
            return
        if phase not in ('PUSH', 'RELEASE', 'RELEASE_AFTER_PUSH'):
            if not self.delivery_map or not self.delivery_map.is_anchored or not self.delivery_map.has_received_pose:
                self.status_line.setText('请先对齐出发区和车头方向，等待有效里程计')
                return
        forward, lateral, angular = self._configured_speed()
        if min(forward, lateral, angular, self._diagonal_speed()) <= 0:
            self.status_line.setText('请先把前后、平移、斜移和旋转速度设为大于 0')
            return
        if target_type is None:
            held = getattr(self, '_held_item_class', 'GREEN')
            target_type = 'CASUALTY' if held == 'ORANGE' else 'MATERIAL'
        if phase is None:
            self._start_return_center(target_zone=zone, chained_delivery=True,
                                      phase='SPIN_SEARCH', step_only=False,
                                      preserve_state7=preserve_state7)
            return
        initially_busy = self.packed_action_busy() or not self._motion_ready()
        if not initially_busy:
            self.stop_all_actions(planned_stop=True, send_stop=phase not in ('RELEASE', 'RELEASE_AFTER_PUSH'),
                                  preserve_state7=preserve_state7)
        vision_pid = self.vision_pid_check.isChecked()
        base = Path(os.environ.get('LOCALAPPDATA', str(Path.home() / 'AppData' / 'Local')))
        pid_tuning, profile_error = DeliveryPIDTuning.read(base / 'LocalizationConsole' / 'safe_delivery_pid.json', zone=zone)
        self._log_flow_event('delivery_pid_profile', zone=zone, entry=phase, error=profile_error,
                             pid_enabled=vision_pid, parallel_square=self.parallel_square_check.isChecked(),
                             **vars(pid_tuning))
        self._delivery_pid_sample_at = 0.0
        self._delivery_flow = SafeDeliveryFlow(
            zone, time.monotonic(), target_type=target_type,
            center_target=center_target if center_target is not None else (1500.0, 1500.0),
            center_tolerance_mm=center_tolerance_mm, lateral_shift_mm=lateral_shift_mm,
            vision_alignment_mode=vision_alignment_mode,
            vision_correction_enabled=vision_correction_enabled,
            vision_pid=vision_pid, pid_tuning=pid_tuning,
            square_step_only=debug_phase == 'SQUARE',
            parallel_square=self.parallel_square_check.isChecked(), held_green_count=self._held_green_count,
            push_speed_mm_s=self._push_speed_provider(),
            start_with_heading=flow_phase == 'HOME_HEADING' and debug_phase is None,
            recheck_first_green=(preserve_state7 and self._state7_completed_deliveries == 0
                                 and self._held_item_class == 'GREEN' and self._held_green_count == 1))
        self._delivery_flow.phase = flow_phase or 'CENTER'
        self._delivery_flow.fault_recovery_enabled = (debug_phase is None and self._recovery_hold_confirmed)
        self._log_flow_event('delivery_started', zone=zone, target_type=target_type,
                             held_green_count=self._held_green_count,
                             push_speed_mm_s=self._delivery_flow.push_speed_mm_s,
                             release_after_push=self._delivery_flow.release_after_push)
        self._delivery_debug_phase = debug_phase
        self._delivery_camera_up_set = False
        self._delivery_busy_retry_count = 0
        self._delivery_retry_not_before = 0.0
        self._delivery_release_stop_seq = None
        self._delivery_relocalize_state = None
        self._delivery_relocalize_pose = None
        self._delivery_relocalize_seq = None
        self._delivery_relocalize_sent_at = None
        self._delivery_stage = 'queue_wait' if initially_busy else 'start_wait'
        self._delivery_stop_generation = self._motion_generation
        self._delivery_wait_started = time.monotonic()
        self._safe_lock_box = None
        self.action_timer.start(50)
        shift_cm = self._delivery_flow.lateral_shift_mm / 10.0
        type_str = (f'伤员区(偏右{shift_cm:g}cm)' if target_type == 'CASUALTY'
                    else f'物资区(偏左{shift_cm:g}cm)')
        prefix = '当前动作结束后继续，' if initially_busy else ''
        unload_order = ('夹持推进，停车后释放' if self._delivery_flow.release_after_push
                        else '大张爪，后退 5 cm，再视觉前推')
        push_line = f'安全区上沿{SafeDeliveryFlow.PUSH_SAFE_TOP_STOP_FRACTION*100:.1f}%'
        self.status_line.setText(
            f'{prefix}送安全区：目标 [{zone}]，类型 [{type_str}]；{unload_order}，'
            f'横移后逼近固定 {SafeDeliveryFlow.APPROACH_SPEED_MM_S:g} mm/s，'
            f'{push_line}停车，最终推进 {self._delivery_flow.push_speed_mm_s:g} mm/s')

    def _start_delivery_inspection(self):
        """Inspect a held item with the same multi-frame compliance vote used by the green flow."""
        if not self._can_start_action(require_vision=True):
            return
        if self.action_timer.isActive():
            self.status_line.setText('请先停止当前动作')
            return
        self._prepare_flow_start()
        now = time.monotonic()
        self._target_flow_mode = 'ANY'
        self._green_flow = self._new_green_flow(now)
        self._begin_green_inspection(now, allow_recovery=False)
        if self._green_stage == 'inspect_down_wait':
            self.action_timer.start(50)

    def _start_macro_sequence(self, macro_id: str) -> None:
        """Start auto-run macro for the current state."""
        modes = {'S2_MACRO': 'GREEN', 'S3_ORANGE_MACRO': 'ORANGE',
                 'S3_BLACK_MACRO': 'BLACK', 'S3_ANY_MACRO': 'ANY', 'S3_MATERIAL_MACRO': 'MATERIAL'}
        if macro_id in modes:
            mode = modes[macro_id]
            if self.action_timer.isActive():
                self.status_line.setText('已有自动流程运行，完成或停止后再启动')
                return
            self._target_flow_mode = mode
            mode_desc = f'找{block_target_label(mode, self._allow_black)}'
            if self.manual_motion_active():
                self.status_line.setText(f"请先松开手动方向键，再开始{mode_desc}")
                return
            if not self.comm.is_connected:
                self.status_line.setText(f"未连接底盘，无法开始{mode_desc}")
                return
            if time.monotonic() >= self._vision_healthy_until:
                self.status_line.setText("视觉数据不可用，请确认 YOLO 正在运行")
                return
            if self._image_size != (1280, 720):
                self.status_line.setText('当前画面尺寸与 1280×720 标定数据不一致')
                return
            busy = self.packed_action_busy() or not self._motion_ready()
            if not busy:
                # The controller is already confirmed idle; only clear stale
                # PC-side flow state. Sending STOP here starts a new braking
                # window, so the first close-claw action can be rejected BUSY.
                self.stop_all_actions(planned_stop=True, send_stop=False, preserve_state7=self._state7_running)
            self._target_flow_mode = mode
            self._green_lock_box = None
            self._green_tracker.reset()
            self._held_single_green = False
            self._held_grab_distance = None
            self._green_capture_was_dense = False
            self._held_item_class = 'GREEN' if mode == 'GREEN' else None
            self._recovery_hold_confirmed = False
            self._held_green_count = 0
            self._green_model = None
            self._green_model_target = None
            self._green_capture_step_only = False
            self._green_capture_target_class = None
            self._green_capture_open_action = ACTION_GRIPPER_OPEN_SMALL
            self._green_flow = self._new_green_flow(time.monotonic())
            self._green_stage = 'close_request'
            self._green_stage_started = time.monotonic()
            self._green_stop_generation = self._motion_generation
            self._green_busy_retry_count = 0
            self._green_retry_not_before = 0.0
            self._green_samples = []
            self._green_sample_seq = None
            self._green_scatter_done_for_lock = False
            self._green_scatter_lock_until = 0.0
            self._green_search_lap.reset()
            self._action_cmd = "S2_GREEN_FLOW" if self._target_flow_mode == 'GREEN' else "S3_ANY_FLOW"
            self._is_macro_running = True
            self.action_timer.start(50)
            self.status_line.setText(
                f"{mode_desc}：当前动作结束后自动准备爪子" if busy
                else f"{mode_desc}：等待底盘空闲后准备爪子；参数待实测"
            )
            return
        if self.packed_action_busy():
            self.status_line.setText('打包动作尚未结束或状态未知')
            return
        self.stop_all_actions(planned_stop=True)
        self.status_line.setText("一键流程尚未完成真实联调，请使用分步操作")
        return

    def _on_action_timer_tick(self) -> None:
        try:
            self._tick_active_flow()
        except Exception as exc:
            self._stop_after_delivery_fault(f'PC 自动流程异常：{type(exc).__name__}: {exc}')

    def _tick_active_flow(self) -> None:
        now = time.monotonic()
        pending = self._packed_pending
        if pending != getattr(self, '_watched_packed_pending', None):
            self._watched_packed_pending, self._watched_packed_at = pending, now
        elif pending is not None and now - self._watched_packed_at >= 15.0:
            if self._queue_flow_fault(now, '未收到匹配的底盘动作完成及空闲回执'):
                return
        if self._search_fault_return is not None:
            self._search_fault_return_tick(now)
            return
        if not self.comm.is_connected:
            if (self._scatter_stage is not None or self._center_return_flow is not None
                    or self._delivery_flow is not None or self._green_flow is not None):
                self.status_line.setText('RDK 通信暂断：保留自动流程与当前阶段，连接恢复后继续')
            else:
                self.stop_all_actions(planned_stop=True, send_stop=False)
                self.status_line.setText('底盘连接断开；当前手动动作已解除')
            return
        if self._scatter_stage is not None:
            self._scatter_tick(time.monotonic())
            return
        if self._center_return_flow is not None:
            self._return_center_tick(time.monotonic())
            return
        if self._delivery_flow is not None:
            self._delivery_tick(time.monotonic())
            return
        if self._green_flow is not None:
            now = time.monotonic()
            if self._green_stage in ('search_camera_stop', 'search_camera_send', 'search_camera_wait'):
                self._green_search_camera_tick(now)
                return
            if self._green_stage == 'vision' and self._green_flow.phase == 'WAIT_FINAL_ALIGN':
                if not self._green_alignment_stop_ready(now):
                    return
            if self._green_stage in ('recovery_open_request', 'recovery_open_wait',
                                     'recovery_move_request', 'recovery_move_wait',
                                     'recovery_close_request', 'recovery_close_wait'):
                self._green_recovery_tick(now)
                return
            if self._green_stage in ('close_request', 'close_wait', 'capture_open_request',
                                     'capture_open_wait', 'capture_request', 'capture_drive_wait',
                                     'orange_small_open_request', 'orange_small_open_wait',
                                     'capture_close_request', 'capture_wait'):
                self._green_action_tick(now)
                return
            if self._green_stage in ('capture_turn_start', 'capture_turn', 'capture_turn_idle',
                                     'search_escape_start', 'search_escape', 'search_escape_idle'):
                self._green_capture_turn_tick(now)
                return
            if self._green_stage == 'dense_move_wait':
                self._green_dense_tick(now)
                return
            if self._green_stage in ('inspect_down_wait', 'inspect_settle', 'inspect_vote', 'inspect_up_wait'):
                self._green_inspection_tick(now)
                return
            healthy = now < self._vision_healthy_until
            allowed_classes = block_target_classes(self._target_flow_mode, self._allow_black)
            visible = (self.target_valid and self.target_class in allowed_classes
                       and now - self._vision_updated <= VISION_MAX_AGE_MS / 1000.0)
            if self._image_size != (1280, 720):
                healthy = False
            profile = None
            scene = self._dense_scene
            if (healthy and visible and self._target_flow_mode != 'GREEN' and self._current_target_box
                    and scene and scene[0] == self._vision_seq):
                profile = capture_group_profile(self._current_target_box, *scene[1:], self.target_class,
                                                allow_black=self._allow_black or self._target_flow_mode == 'MATERIAL')
            group = bool(profile and profile['eligible'])
            error_x = ((profile['center_x'] - scene[2] * .5) * 1280.0 / scene[2]
                       if group else self.error_x)
            bottom = profile['bottom_fraction'] if group else self.target_bottom_fraction
            zones = safe_boxes(self._latest_detections)
            blocked = any(isinstance(d, dict) and d.get('class_name') in allowed_classes
                          and target_in_safe_zone(d, zones) for d in self._latest_detections)
            obs = GreenObservation(healthy, visible, self._vision_seq, error_x, bottom, group, blocked)
            forward, lateral, angular = self._configured_speed()
            previous_phase = self._green_flow.phase
            action, vx, vy, wz, message = self._green_flow.step(now, obs, forward, lateral, angular)
            if previous_phase == 'APPROACH' and (now >= getattr(self, '_block_approach_log_at', 0.)
                                                  or previous_phase != self._green_flow.phase):
                self._block_approach_log_at = now + .25
                self._log_flow_event('block_approach', sequence=obs.sequence, error_px=obs.error_x,
                                     bottom=obs.y_fraction, group=obs.group, target=self.target_class,
                                     target_confidence=self._current_target_confidence if visible else None,
                                     visible=obs.healthy and obs.visible, correcting=self._green_flow.correcting,
                                     pid=self._green_flow.approach_pid is not None, vx=vx, wz=wz, decision=action)
            if action == 'escape':
                seq = self._send_planned_stop()
                self._green_capture_stop_seq = seq
                self._green_stop_generation = self._motion_generation
                self._green_stage = 'search_escape_start'
                self._green_stage_started = now
                self.status_line.setText(message)
                return
            if self._green_search_turn_guard(now, action == 'velocity' and not (vx or vy) and bool(wz)):
                return
            if not visible and healthy and self._excluded_green_count and self._target_flow_mode != 'ORANGE':
                message = '已排除安全区内绿块；继续搜索区外目标'
            if previous_phase == 'MEASURE' and self._green_flow.phase == 'SEARCH':
                self._green_samples = []
                self._green_sample_seq = None
            if action == 'velocity':
                if not self.comm.send_frame(velocity_frame(self.comm.get_next_seq(), vx, vy, wz)):
                    self.status_line.setText('速度帧暂未入队；保留当前找块步骤并重发'); return
            elif action == 'stop':
                if (self._green_flow.phase == 'WAIT_FINAL_ALIGN'
                        and self._camera_target_ddeg != int(round(self.camera_preset('block') * 10))):
                    self._begin_search_camera_switch(now, 'block', resume_final_align=True)
                    return
                align_stop_seq = self._send_planned_stop()
                if align_stop_seq is None:
                    self.status_line.setText('停车帧暂未入队；保留当前找块步骤并重试'); return
                if self._green_flow.phase == 'WAIT_FINAL_ALIGN':
                    self._green_align_stop_seq = align_stop_seq
                    self._green_stop_generation = self._motion_generation
                if self._green_flow.phase == 'MEASURE':
                    self._green_stage_started = now
                    self._green_stop_generation = self._motion_generation
                    self._green_samples = []
                    self._dense_votes = []
                    self._green_sample_seq = self._vision_seq
            elif action == 'measure':
                self._green_measure_tick(now, obs, profile)
                return
            elif action in ('done', 'fault'):
                if action == 'fault' and self._retry_search(now, message):
                    return
                if action == 'fault':
                    self._record_local_fault(message)
                self.stop_all_actions(planned_stop=True)
            self.status_line.setText(message)
            return

        if not self.comm.is_connected:
            self.stop_all_actions(planned_stop=True)
            self.status_line.setText("底盘连接不可用，动作已停止")
            return
        # 2. 持续自转搜寻模式 (无超时限制，持续旋转直到主动停下或在宏中锁定目标)
        if self.is_continuous_spin:
            now = time.monotonic()
            if now >= self._vision_healthy_until:
                if self._continuous_spin_vision_lost_since is None:
                    self._continuous_spin_vision_lost_since = now
                    self._send_flow_stop()
                    self.status_line.setText('视觉数据暂时过期：自转搜索保留，停车复判0.5秒')
                    return
                missing_for = now - self._continuous_spin_vision_lost_since
                if missing_for < VISION_LOSS_HOLD_S:
                    self.status_line.setText(f'视觉数据过期复判中（{missing_for:.1f}/0.5秒）')
                    return
                self.status_line.setText('视觉持续丢失：继续原地旋转搜索，目标恢复后自动停止')
            else:
                self._continuous_spin_vision_lost_since = None
            if (self.target_valid and now - self._vision_updated <= VISION_MAX_AGE_MS / 1000.0
                    and now < self._vision_healthy_until):
                target_class = self.target_class
                self.stop_all_actions(planned_stop=True)
                self.status_line.setText(f"已发现 {target_class}，停止旋转；请确认画面后进行对准")
                return
            seq = self.comm.get_next_seq()
            _, _, angular = self._configured_speed()
            raw = velocity_frame(seq, 0, 0, angular if self._active_wz > 0 else -angular)
            self._send_step_frame(raw)
            return

        if self.is_closed_loop_align or self.is_closed_loop_approach:
            now = time.monotonic()
            target_fresh = (self.target_valid and
                            now - self._vision_updated <= VISION_MAX_AGE_MS / 1000.0)
            if not target_fresh:
                self._manual_vision_pid.reset()
            if self._closed_loop_searching:
                if target_fresh:
                    self._closed_loop_searching = False
                    self._closed_loop_target_missing_since = None
                    self.align_settle_count = self.near_settle_count = 0
                    self.status_line.setText('重新发现视觉目标，恢复当前闭环步骤')
                else:
                    _, _, angular = self._configured_speed()
                    wz = angular if self.error_x >= 0 else -angular
                    if not self.comm.send_frame(velocity_frame(self.comm.get_next_seq(), 0, 0, wz)):
                        self.status_line.setText('目标搜索速度帧暂不可用；保留闭环阶段并等待重发'); return
                    self.status_line.setText('目标已确认丢失，继续原地旋转搜索')
                    return
            elif not target_fresh:
                if self._closed_loop_target_missing_since is None:
                    self._closed_loop_target_missing_since = now
                    if not self._send_flow_stop():
                        self.status_line.setText('视觉丢失停车帧暂未入队；保留闭环阶段并复判'); return
                    self.status_line.setText('视觉目标刚丢失，停车复判0.5秒')
                    return
                missing_for = now - self._closed_loop_target_missing_since
                if missing_for < 0.5:
                    self.status_line.setText(f'视觉目标丢失复判中（{missing_for:.1f}/0.5秒）')
                    return
                self._closed_loop_searching = True
                self.align_settle_count = self.near_settle_count = 0
                _, _, angular = self._configured_speed()
                wz = angular if self.error_x >= 0 else -angular
                if not self.comm.send_frame(velocity_frame(self.comm.get_next_seq(), 0, 0, wz)):
                    self.status_line.setText('目标搜索速度帧暂不可用；保留闭环阶段并等待重发'); return
                self.status_line.setText('视觉目标确认丢失，继续原地旋转搜索')
                return
            else:
                self._closed_loop_target_missing_since = None

        # 3. 闭环居中对准模式 (以画面正中央 X=640 为基准，死区 ±50 px)
        if self.is_closed_loop_align:
            self._tick_closed_loop_align()
            return

        # 4. 闭环逼近停车位模式
        if self.is_closed_loop_approach:
            self._tick_closed_loop_approach()
            return

        # 5. 普通定时定长动作
        if self._action_remaining_ticks > 0:
            self._action_remaining_ticks -= 1
            seq = self.comm.get_next_seq()
            forward, lateral, angular = self._configured_speed()
            vx = (1 if self._active_vx > 0 else -1 if self._active_vx < 0 else 0) * forward
            vy = (1 if self._active_vy > 0 else -1 if self._active_vy < 0 else 0) * lateral
            wz = (1 if self._active_wz > 0 else -1 if self._active_wz < 0 else 0) * angular
            raw = velocity_frame(seq, vx, vy, wz)
            self._send_step_frame(raw)
        else:
            self.stop_all_actions(planned_stop=True)
            self.status_line.setText(f"子动作 [{self.active_action_name}] 顺利完成，底盘刹车停止")


    def _finish_delivery_push_relocalization(self, message):
        step_only = self._delivery_debug_phase in ('PUSH', 'RELEASE_AFTER_PUSH')
        self._delivery_relocalize_state = None
        self._delivery_relocalize_pose = None
        self._delivery_relocalize_seq = None
        self._delivery_relocalize_sent_at = None
        self._delivery_relocalize_frame = None
        self._delivery_relocalize_attempts = 0
        self._held_single_green = False
        if step_only:
            self.stop_all_actions(planned_stop=True, send_stop=False)
            self.status_line.setText(f'分步完成：推物块停车重定位：{message}')
            return
        if self._delivery_flow is not None:
            self._delivery_flow.phase = 'REVERSE'
            self._delivery_stage = 'run'
            self._delivery_post_idle_since = None
        self.status_line.setText(f'{message}；继续退出安全区')

    def _begin_delivery_post_stop(self, now):
        if not self._send_flow_stop():
            self.status_line.setText('停车帧未入发送队列；保留送区步骤并重试')
            return
        self._delivery_stop_generation = self._motion_generation
        self._delivery_wait_started = now
        self._delivery_post_idle_since = None
        flow = self._delivery_flow
        self._delivery_relocalize_pose = DELIVERY_PUSH_RELOCALIZE_POSES.get((flow.zone, flow.target_type))
        self._delivery_relocalize_seq = None
        self._delivery_relocalize_sent_at = None
        self._delivery_relocalize_frame = None
        self._delivery_relocalize_attempts = 0
        self._delivery_relocalize_state = 'WAIT_IDLE'

    def _delivery_push_relocalize_tick(self, now):
        if self._delivery_relocalize_state == 'WAIT_IDLE':
            idle = (self._motion_generation > self._delivery_stop_generation and self._last_motion_feedback
                    and now - self._last_motion_feedback[0] < .5
                    and self._last_motion_feedback[1].get('state') == 0)
            if not idle:
                self._delivery_post_idle_since = None
                self.status_line.setText('推物块停车后等待新鲜 IDLE 回报')
                return

            pose = self._delivery_relocalize_pose
            if pose is None:
                self._finish_delivery_push_relocalization('安全区或物块通道无对应地图点；地图保持原值')
                return
            seq = self.comm.get_next_relocalize_seq()
            try:
                frame = relocalize_frame(seq, pose[0], pose[1], pose[2])
                self._last_relocalize_result = None
                sent = self.comm.send_frame(frame)
            except Exception as exc:
                self._stop_after_delivery_fault(f'推送重定位请求构造失败：{exc}')
                return
            if not sent:
                self.status_line.setText('重定位帧暂未入队；保留当前重定位步骤并重试')
                return
            self._delivery_relocalize_seq = seq
            self._delivery_relocalize_sent_at = now
            self._delivery_relocalize_frame = frame
            self._delivery_relocalize_attempts = 1
            self._delivery_relocalize_state = 'WAIT_ACK'
            self.status_line.setText(
                f'已发送推物块停车重定位 SEQ {seq}：({pose[0]}, {pose[1]}) mm，等待 STM32 0x85 回执')
            return

        if self._delivery_relocalize_state != 'WAIT_ACK':
            self._stop_after_delivery_fault('推送重定位状态异常')
            return

        result = self._last_relocalize_result
        if (result is not None and result[0] >= self._delivery_relocalize_sent_at
                and result[1].get('command_seq') == self._delivery_relocalize_seq):
            data = result[1]
            try:
                status = int(data.get('status', -1))
                reason = int(data.get('reason', -1))
            except (TypeError, ValueError):
                status, reason = -1, -1
            if status != 0:
                self._stop_after_delivery_fault(f'STM32 拒绝推送停车点重定位 status={status}, reason={reason}')
                return
            pose = self._delivery_relocalize_pose
            try:
                if self.delivery_map is None:
                    raise ValueError('地图尚未初始化')
                self.delivery_map.set_relocalized_pose(pose[0], pose[1], pose[2] / 1000.0)
            except (AttributeError, TypeError, ValueError) as exc:
                self._stop_after_delivery_fault(f'推送重定位后地图更新失败：{exc}')
                return
            self._finish_delivery_push_relocalization(
                f'重定位成功并更新地图到 ({pose[0]}, {pose[1]})，航向 {pose[2] / 1000.0:.0f}°')
            return

        if now - self._delivery_relocalize_sent_at >= DELIVERY_PUSH_RELOCALIZE_ACK_TIMEOUT_S:
            self._delivery_relocalize_sent_at = now
            if (self._delivery_relocalize_attempts < RELOCALIZE_ACK_RETRY_MAX
                    and self._delivery_relocalize_frame is not None):
                if self.comm.send_frame(self._delivery_relocalize_frame):
                    self._delivery_relocalize_attempts += 1
                    self.status_line.setText(
                        f'未收到推物块停车重定位回执，原 SEQ 重发 '
                        f'({self._delivery_relocalize_attempts}/{RELOCALIZE_ACK_RETRY_MAX})')
                else:
                    self.status_line.setText('重定位重试帧暂未入发送队列；步骤保留')
            else:
                self._stop_after_delivery_fault('推送停车点重定位未收到匹配回执')
            return
        self.status_line.setText(
            f'等待推物块停车重定位回执 SEQ {self._delivery_relocalize_seq}（收到成功回执后更新地图）')

    def _delivery_square_relocalize_tick(self, now):
        """Pause before SHIFT / GREEN_RECHECK until the stopped chassis adopts the anchor."""
        state = self._delivery_relocalize_state
        pose = self._delivery_relocalize_pose
        if state == 'SQUARE_STOP':
            if now - self._delivery_wait_started >= SQUARE_RELOCALIZE_CONFIRM_S:
                self._square_fault(now, '方正后重定位未收到匹配停车回执')
                return
            seq = self._delivery_shift_stop_seq
            if seq is None:
                self._delivery_shift_stop_seq = self._send_planned_stop()
                self._delivery_stop_generation = self._motion_generation
                return
            last = self._last_motion_feedback
            if not (last and self._motion_generation > self._delivery_stop_generation
                    and now - last[0] <= .5 and last[1].get('state') == 0
                    and last[1].get('command_seq') == seq):
                return
            seq = self.comm.get_next_relocalize_seq()
            frame = relocalize_frame(seq, *pose)
            self._last_relocalize_result = None
            if not self.comm.send_frame(frame):
                return
            self._delivery_relocalize_seq = seq
            self._delivery_relocalize_frame = frame
            self._delivery_relocalize_sent_at = now
            self._delivery_relocalize_attempts = 1
            self._delivery_relocalize_state = 'SQUARE_ACK'
            self.status_line.setText(f'视觉方正后重定位已发送 SEQ {seq}，等待 STM32 回执')
            self._log_flow_event('delivery_square_relocalize_sent', seq=seq, pose=pose)
            return
        if state == 'SQUARE_ACK':
            result = self._last_relocalize_result
            if result and result[0] >= self._delivery_relocalize_sent_at and result[1].get('command_seq') == self._delivery_relocalize_seq:
                if result[1].get('status') != 0:
                    message = f"STM32 拒绝方正后重定位：原因 {result[1].get('reason')}"
                    self._square_fault(now, message)
                    return
                self._delivery_wait_started = result[0]
                self._delivery_relocalize_state = 'SQUARE_ODOM'
                self.status_line.setText('方正重定位已收到回执，等待场地里程计更新')
            elif now - self._delivery_relocalize_sent_at >= DELIVERY_PUSH_RELOCALIZE_ACK_TIMEOUT_S:
                if self._delivery_relocalize_attempts >= RELOCALIZE_ACK_RETRY_MAX:
                    self._square_fault(now, '方正后重定位未收到匹配回执')
                else:
                    self._delivery_relocalize_sent_at = now
                    if self.comm.send_frame(self._delivery_relocalize_frame):
                        self._delivery_relocalize_attempts += 1
                    elif now - self._delivery_wait_started >= SQUARE_RELOCALIZE_CONFIRM_S + RELOCALIZE_ACK_RETRY_MAX * DELIVERY_PUSH_RELOCALIZE_ACK_TIMEOUT_S:
                        self._square_fault(now, '方正后重定位重发未入发送队列')
            return
        last = self._last_odom_feedback
        if (last and last[0] > self._delivery_wait_started and now - last[0] <= .5
                and square_relocalized_odom(last[1], pose)):
            try:
                self.delivery_map.set_relocalized_pose(pose[0], pose[1], pose[2] / 1000.0)
            except (AttributeError, TypeError, ValueError) as exc:
                self._square_fault(now, f'方正后 STM32 已重定位，但地图更新失败：{exc}')
                return
            self._delivery_relocalize_state = self._delivery_relocalize_pose = self._delivery_relocalize_seq = None
            self._delivery_relocalize_sent_at = self._delivery_relocalize_frame = None
            self._delivery_relocalize_attempts = 0
            self._delivery_shift_stop_seq = None
            self._log_flow_event('delivery_square_relocalized', pose=pose, next_phase=self._delivery_flow.phase)
            message = f'方正后已重定位到 ({pose[0]}, {pose[1]}) mm，航向 {pose[2]/1000:.0f}°'
            if self._delivery_debug_phase == 'SQUARE':
                self.stop_all_actions(planned_stop=True, send_stop=False)
                message = '分步完成：' + message
            self.status_line.setText(message)
        elif now - self._delivery_wait_started >= SQUARE_RELOCALIZE_CONFIRM_S:
            self._square_fault(now, '方正后重定位回执成功，但里程计未确认新坐标')

    def _delivery_tick(self, now):
        if not self.comm.is_connected:
            self.status_line.setText('RDK 通信暂断：保留送区阶段，恢复连接后继续'); return
        if self._delivery_stage == 'release_stop':
            self._stop_before_delivery_release()
            return
        if self._delivery_stage == 'release_idle':
            last = self._last_motion_feedback
            if (not last or now-last[0] > .5 or self._motion_generation <= self._delivery_stop_generation
                    or last[1].get('state') != 0 or last[1].get('command_seq') != self._delivery_release_stop_seq):
                self.status_line.setText('等待张爪前的停车指令确认空闲（0x81）')
                return
            stop_sent_at = next((stamp for stamp, kind, seq in reversed(self._recent_motion_tx)
                                 if kind == 0x10 and seq == self._delivery_release_stop_seq
                                 and stamp >= self._delivery_wait_started), None)
            if stop_sent_at is None or now < stop_sent_at + DELIVERY_RELEASE_STOP_MIN_S:
                self.status_line.setText('停车确认空闲，等待张爪前的最短50毫秒间隔')
                return
            self._delivery_stage = 'run'
        if now < self._delivery_retry_not_before:
            self.status_line.setText('送安全区：等待短暂互斥退避后继续')
            return
        recovery_stop_at = self._delivery_flow.fault_recovery_stop_at
        if ((recovery_stop_at is not None or self._delivery_flow.phase == 'FAULT_RETURN')
                and self._state8_status.get('local_control_active')):
            self._stop_after_delivery_fault('故障恢复已取消：RDK 正在本地接管', send_stop=False, recover=False)
            return
        if (recovery_stop_at is not None and self._delivery_stage in ('shift_stop_request', 'shift_idle')
                and now - recovery_stop_at >= self._delivery_flow.FAULT_STOP_ACK_TIMEOUT_S):
            self._stop_after_delivery_fault('故障恢复未收到匹配的空闲回执')
            return
        if self._delivery_stage == 'shift_stop_request':
            self._request_delivery_shift_stop()
            return
        if self._delivery_stage == 'shift_idle':
            last = self._last_motion_feedback
            if (self._motion_generation <= self._delivery_stop_generation or not last
                    or now - last[0] > .5 or last[1].get('state') != 0
                    or last[1].get('command_seq') != self._delivery_shift_stop_seq):
                self.status_line.setText('等待底盘确认空闲，再执行下一步')
                return
            self._delivery_stage = 'run'
            self._delivery_shift_stop_seq = None
            if recovery_stop_at is not None:
                self._delivery_flow.fault_recovery_stop_at = None
                if self._delivery_flow.phase == 'WAIT_HEADING':
                    self._latest_local_fault = dict(self._latest_local_fault, result='已回中心，继续原趟送区')
                    self._show_latest_fault('PC', self._latest_local_fault)
                    self._log_flow_event('delivery_fault_resumed', attempt=self._delivery_flow.fault_recovery_count,
                                         item=self._held_item_class, round=self._state7_completed_deliveries + 1)
        if self._delivery_stage in ('start_wait','queue_wait','finish_wait'):
            if (self._motion_generation > self._delivery_stop_generation and self._last_motion_feedback
                    and now-self._last_motion_feedback[0] < .5
                    and self._packed_pending is None and self._motion_ready()):
                if self._delivery_stage == 'finish_wait':
                    continue_state7 = bool(self._state7_running and self._state7_stage in
                                            ('DELIVERY_VISUAL', 'DELIVERY_ODOM'))
                    self.action_timer.stop()
                    self.stop_all_actions(planned_stop=True, send_stop=False, preserve_state7=continue_state7)
                    if continue_state7:
                        self._state7_delivery_completed()
                    else:
                        self.status_line.setText('送安全区流程完成，底盘已报告空闲')
                else:
                    self._delivery_stage='run'
            else:
                message = ('送安全区已排队' if self._delivery_stage == 'queue_wait'
                           else '送安全区等待底盘状态')
                self.status_line.setText(f'{message}：流程保留，等待当前动作结束及底盘空闲反馈')
            return
        if self._delivery_stage in ('release_wait', 'backoff_wait'):
            backing = self._delivery_stage == 'backoff_wait'
            flow = self._delivery_flow
            expected = self._move_expected if backing else self._green_expected
            last = self._packed_feedback
            data = last[1] if last else {}
            matches = (data.get('command_seq'), data.get('action_id')) == expected
            complete = self._packed_completed(expected)
            action = '定距后退' if backing else '张爪'
            if complete or (matches and data.get('status') == 2 and self._packed_pending is None):
                self._delivery_stage = 'run'
                if flow.phase in flow.PUSH_RECOVERY_PACKED_NEXT:
                    flow.push_recovery_packed_completed()
                elif backing and flow.phase == 'PRE_PUSH_BACKOFF':
                    if self._delivery_debug_phase == 'RELEASE':
                        self.stop_all_actions(planned_stop=True)
                        self.status_line.setText('分步完成：大张爪并后退 5 cm，下一步视觉前推')
                    else:
                        flow.start_push_after_release(now)
                        self.status_line.setText('后退 5 cm 完成，等待新画面后推进')
                elif backing and flow.phase == 'GREEN_REJECT_BACKOFF':
                    flow.phase = 'GREEN_REJECT_DONE'
                elif flow.phase == 'GREEN_REJECT_OPEN':
                    flow.phase = 'GREEN_REJECT_BACKOFF'
                elif flow.phase == 'RELEASE_AFTER_PUSH':
                    flow.phase = 'POST_STOP'
                    self._begin_delivery_post_stop(now)
                elif flow.phase == 'RELEASE':
                    flow.phase = 'PRE_PUSH_BACKOFF'
                    self.status_line.setText('大张爪完成，准备定距后退 5 cm')
                else:
                    self._stop_after_delivery_fault('送区动作回执与当前步骤不匹配')
                return
            if matches and data.get('status') in (3, 4):
                if self._is_packed_busy_rejection(data):
                    if self._clear_idle_busy_rejection(expected, data):
                        self._delivery_busy_retry_count += 1
                        self._delivery_stage = 'run'
                        self._delivery_retry_not_before = now + min(1.0, .25 * self._delivery_busy_retry_count)
                        self.status_line.setText(f'{action}收到 BUSY；保留当前步骤并退避重试')
                        return
                    self.status_line.setText(f'{action}暂忙，等待当前动作释放')
                    return
                self._stop_after_delivery_fault(f"{action}失败（{data.get('reason_text', '未知原因')}）",
                                                recover=data.get('reason') != 1)
                return
            if now - self._green_stage_started > 15:
                self.status_line.setText(f'等待{action}完成回执；保留当前步骤')
            return
        if self._delivery_relocalize_state is not None:
            if self._delivery_relocalize_state.startswith('SQUARE_'):
                self._delivery_square_relocalize_tick(now)
                return
            self._delivery_push_relocalize_tick(now)
            return
        m=self.delivery_map
        odom_ok=(m is not None and m.is_anchored and m.has_received_pose and m.pose_valid
                 and self._last_odom_feedback is not None and now-self._last_odom_feedback[0] <= .5
                 and self._last_odom_feedback[1].get('valid'))
        flow = self._delivery_flow
        lab_ready_at = float('inf')
        profile = self._delivery_lab_profile
        if profile is not None and profile[:2] == (flow, self.vision_host):
            lab_ready_at = profile[3]
        if (flow.phase.removeprefix('WAIT_') == 'SQUARE' and flow.vision_correction_enabled
                and flow.vision_alignment_mode in VISION_ALIGNMENT_MODES
                and not math.isfinite(lab_ready_at)):
            if self._delivery_lab_error:
                self.status_line.setText(f'等待 RDK 送区 LAB 参数同步（{self._delivery_lab_error}）')
            else:
                self.status_line.setText('等待 RDK 送区 LAB 参数同步')
            return
        snapshot = self._delivery_vision_snapshot
        data, result_age = {}, float('inf')
        if snapshot is not None and snapshot[0] == self.vision_host:
            _, data, result_time = snapshot
            result_age = now - result_time
        obs, _ = flow.observe_vision(
            data, result_age, odom_ok=bool(odom_ok),
            x=m.map_x_mm if m else 0.0, y=m.map_y_mm if m else 0.0,
            yaw_deg=m.map_yaw_deg if m else 0.0, lab_ready_at=lab_ready_at,
            inspection_frame=self._roi_latest if flow.phase == 'GREEN_RECHECK' else None,
            inspection_camera_state=(self._inspection_camera_state
                                     if flow.phase in ('GREEN_RECHECK', 'GREEN_RECHECK_UP') else None),
        )
        visible = obs.visible
        forward,lateral,angular=self._configured_speed()
        if flow.phase.removeprefix('WAIT_') in ('HOME_HEADING', 'CENTER', 'CENTER_APPROACH', 'FACE', 'SQUARE',
                                                'ALIGN', 'APPROACH', 'FINAL_ALIGN') and not self._delivery_camera_up_set:
            self.switch_camera_preset('up')
            self._delivery_camera_up_set = True
        before=self._delivery_flow.phase
        guard_before = self._delivery_flow.square_osc_until
        push_frame_before = self._delivery_flow.push_last_sequence
        center_first_before = flow.center_first
        arrived_before = flow.safe_return_arrived
        approach_loss_before = (flow.approach_loss_status or {}).get('state')
        kind,vx,vy,wz,message=self._delivery_flow.step(
            now, obs, forward, lateral, angular, diagonal_speed=self._diagonal_speed())
        loss = flow.approach_loss_status
        if loss and loss['state'] != approach_loss_before:
            self._log_flow_event('delivery_approach_loss', zone=flow.zone, target_type=flow.target_type,
                                 before=before, sequence=obs.sequence, vx=vx, decision=kind, **loss)
        if ('SAFE_REACQUIRE' in (before, flow.phase)
                and (before != flow.phase or arrived_before != flow.safe_return_arrived)):
            self._log_flow_event('delivery_safe_reacquire', zone=flow.zone, before=before, phase=flow.phase,
                                 safe_candidates=obs.safe_box_candidates, visible=obs.visible, vision_ok=obs.vision_ok,
                                 x_mm=obs.x, y_mm=obs.y, yaw_deg=obs.yaw_deg, heading_ok=obs.safe_heading_ok,
                                 sequence=obs.sequence, wz=wz, decision=kind, detail=message)
        if center_first_before is None and flow.center_first is not None:
            self._log_flow_event('delivery_order_selected', zone=flow.zone, center_first=flow.center_first,
                                 x_mm=obs.x, y_mm=obs.y)
        if (before in ('HOME_HEADING', 'WAIT_CENTER', 'CENTER', 'WAIT_CENTER_APPROACH', 'CENTER_APPROACH')
                and flow.phase in ('CENTER_APPROACH', 'WAIT_CENTER', 'WAIT_SQUARE', 'WAIT_FACE')
                and (before != flow.phase or kind == 'stop')):
            self._log_flow_event('delivery_vision_handoff', zone=flow.zone, phase_from=before,
                                 phase_to=flow.phase, x_mm=obs.x, y_mm=obs.y, yaw_deg=obs.yaw_deg,
                                 safe_area_fraction=obs.safe_box_area_fraction, safe_top_fraction=obs.safe_top_fraction,
                                 detection_sequence=obs.sequence, frame_age_ms=obs.detection_age_ms, detail=message)
        if ((self._delivery_flow.aim_pid is not None or self._delivery_flow.parallel_square)
                and before in ('FACE', 'ZONE_ALIGN', 'SQUARE', 'ALIGN', 'APPROACH', 'FINAL_ALIGN')
                and (now >= self._delivery_pid_sample_at or self._delivery_flow.phase != before)):
            self._delivery_pid_sample_at = now + .25
            self._log_flow_event('delivery_pid_sample', zone=self._delivery_flow.zone, phase=before,
                                 next_phase=self._delivery_flow.phase,
                                 source=(self._delivery_flow.square_feature_source if before == 'SQUARE'
                                         else self._delivery_flow.aim_source),
                                 detection_sequence=obs.sequence, line_sequence=obs.line_feature_sequence,
                                 line_age_ms=obs.line_age_ms, detection_frame_age_ms=obs.detection_age_ms, decision=kind,
                                 vx=vx, vy=vy, wz=wz, yaw=obs.yaw_deg, detail=message)
        if before == 'SQUARE' and guard_before != self._delivery_flow.square_osc_until:
            self._log_flow_event('delivery_square_guard', zone=self._delivery_flow.zone,
                                 target_type=self._delivery_flow.target_type,
                                 active=self._delivery_flow.square_osc_until is not None,
                                 duration_s=self._delivery_flow.square_osc_duration,
                                 decision=kind, wz=wz, detail=message)
        if before in ('PUSH', 'PUSH_LOSS_WAIT') and (
                before != flow.phase or flow.push_last_sequence != push_frame_before):
            event = 'delivery_push_decision' if before != flow.phase else 'delivery_push_observation'
            self._log_flow_event(event, zone=self._delivery_flow.zone,
                                 target_type=self._delivery_flow.target_type,
                                 before=before, phase=self._delivery_flow.phase,
                                 sequence=obs.sequence, decision=kind, detail=message,
                                 safe_top_fraction=obs.safe_top_fraction,
                                 middle_top_fraction=obs.middle_top_fraction, detection_frame_age_ms=obs.detection_age_ms,
                                 missing_frames=flow.push_missing_frames, **(flow.push_projection or {}))
        if flow.phase == 'CENTER_APPROACH' and visible and flow.center_vision_aim is not None:
            self.set_target_pos(flow.center_vision_aim[1] * CAMERA_WIDTH, obs.cy * CAMERA_HEIGHT, flow.zone, True)
        elif before in ('ALIGN', 'APPROACH', 'FINAL_ALIGN') and visible and self._delivery_flow.aim_fraction is not None:
            self.set_target_pos(self._delivery_flow.aim_fraction*CAMERA_WIDTH, obs.cy*CAMERA_HEIGHT, flow.zone, True)
        elif before == 'SQUARE' and visible:
            source = self._delivery_flow.square_feature_source
            square_target_x = {
                'MIDDLE_BLACK': obs.middle_black_center_x,
                'SAFE_BLACK': obs.safe_black_center_x,
                'PURPLE_EDGE': obs.purple_edge_center_x,
            }.get(source)
            if square_target_x is not None:
                self.set_target_pos(square_target_x * CAMERA_WIDTH, obs.cy*CAMERA_HEIGHT, flow.zone, True)
        debug=getattr(self, '_delivery_debug_phase', None)
        after=self._delivery_flow.phase
        pose = square_relocalization_pose(flow, before, kind)
        if pose is not None and flow.square_relocalize_rejected:
            if not flow.fault_return_pose_ok(obs):
                self._stop_after_delivery_fault('再次方正后缺少可信场地里程计')
                return
            self._log_flow_event('delivery_square_relocalize_skipped', reason='rejected_this_delivery')
            # Continue into the normal square-completion STOP/IDLE barrier.
        elif pose is not None:
            self._delivery_relocalize_pose = pose
            self._delivery_relocalize_state = 'SQUARE_STOP'
            self._delivery_wait_started = now
            self._delivery_shift_stop_seq = self._send_planned_stop()
            self._delivery_stop_generation = self._motion_generation
            self.status_line.setText('视觉方正完成；确认停车后按己方安全区中心重定位')
            return
        target_recovery = after == 'SAFE_REACQUIRE'
        if debug == 'FACE':
            # State 6 step 3 searches for and centers the safe zone; optional
            # squaring starts only after that visual centering phase.
            expected_handoff = ('WAIT_SQUARE' if self._delivery_flow.vision_correction_enabled
                                else 'SHIFT')
            finished = before == 'ZONE_ALIGN' and after == expected_handoff and kind == 'stop'
        elif debug == 'CENTER':
            finished = kind == 'stop' and after in ('WAIT_HEADING', 'WAIT_CENTER_APPROACH', 'WAIT_SQUARE', 'WAIT_FACE')
        else:
            finished = (debug in ('HOME_HEADING', 'SQUARE', 'ALIGN', 'SHIFT', 'APPROACH', 'FINAL_ALIGN')
                        and before == debug and after != before and not target_recovery)
        finished = finished or (debug == 'EXIT' and kind == 'done')
        if finished:
            if debug == 'SQUARE' and after == 'SHIFT':
                message = '第4步结束，已停车。点击第5步执行物资左移12 cm / 伤员右移11 cm。'
            self.stop_all_actions(planned_stop=True);self.status_line.setText('分步完成：'+message);return
        if kind=='velocity':
            if not self.comm.send_frame(velocity_frame(self.comm.get_next_seq(),vx,vy,wz)):
                self.status_line.setText('速度帧未入发送队列；保留送区步骤并等待下一周期重发');return
        elif kind=='stop':
            if before == 'FAULT_RETURN' and after == 'WAIT_HEADING':
                self._request_delivery_shift_stop()
                self.status_line.setText(message)
                return
            if (after in ('SHIFT', 'WAIT_CENTER', 'WAIT_HEADING', 'WAIT_CENTER_APPROACH', 'WAIT_PUSH',
                          'WAIT_SQUARE', 'WAIT_FINAL_ALIGN', 'GREEN_RECHECK', 'GREEN_REJECT_OPEN', 'SAFE_REACQUIRE',
                          'PUSH_RECOVERY_BACKOFF', 'PUSH_RECOVERY_OPEN')
                    or (before == 'CENTER_APPROACH' and flow.center_vision_still is not None)
                    or (flow.approach_loss_stopped and after == 'APPROACH')
                    or (before == 'SHIFT' and after == 'WAIT_APPROACH')
                    or (before in ('CENTER', 'CENTER_APPROACH', 'WAIT_CENTER_APPROACH', 'SAFE_REACQUIRE')
                        and after == 'WAIT_FACE')):
                self._request_delivery_shift_stop()
                self.status_line.setText('等待底盘确认空闲，再执行下一步')
                return
            if after == 'WAIT_RELEASE_AFTER_PUSH' and debug == 'PUSH':
                zone = self._delivery_flow.zone
                self.stop_all_actions(planned_stop=True)
                self._manual_material_stop_zone = zone
                self.status_line.setText('分步完成：夹持推进已到停车线，下一步停车张爪')
                return
            if after in ('WAIT_RELEASE', 'WAIT_RELEASE_AFTER_PUSH'):
                self._stop_before_delivery_release()
                return
            if after == 'POST_STOP':
                self._begin_delivery_post_stop(now)
                return
            if not self._send_flow_stop():
                self.status_line.setText('停车帧未入发送队列；保留送区步骤并重试')
                return
            if after == 'DONE':
                self._delivery_stage = 'finish_wait'
                self._delivery_wait_started = now
                self._delivery_stop_generation = self._motion_generation
        elif kind == 'post_wait':
            self._begin_delivery_post_stop(now)
            return
        elif kind == 'release':
            if self._delivery_release_stop_seq is None:
                self._stop_before_delivery_release()
                return
            if self._green_send_action(ACTION_GRIPPER_OPEN_BIG, 0, now):
                self._delivery_stage = 'release_wait'
                if after == 'RELEASE_AFTER_PUSH':
                    message = '等张爪完成回执后退出安全区'
                else:
                    message = '等大张爪完成回执后定距后退 5 cm'
        elif kind == 'pre_push_backoff':
            if not self._send_move_distance(flow.PRE_PUSH_BACKOFF_MM, 1800, -vx, now):
                return
            self._green_stage_started = now
            self._delivery_stage = 'backoff_wait'
        elif kind in ('green_camera_down', 'green_camera_up'):
            down = kind == 'green_camera_down'
            if not self._inspection_send_camera(down, now):
                return
            flow.green_recheck_camera_sent(now, down=down,
                settle_s=self.inspection_settle_spin.value() if down else CAMERA_UP_SETTLE_S,
                vote_s=self.inspection_vote_spin.value())
            if not down:
                result, counts = flow.green_recheck_result
                self._log_flow_event('delivery_green_recheck', result=result, counts=counts,
                                     frames=flow.green_recheck_frames)
        elif kind == 'green_reject_open':
            if self._green_send_action(ACTION_GRIPPER_OPEN_SMALL, 0, now):
                self._delivery_stage = 'release_wait'
        elif kind == 'green_reject_backoff':
            if not self._send_move_distance(flow.GREEN_REJECT_BACKOFF_MM, 1800, -vx, now):
                return
            self._green_stage_started = now
            self._delivery_stage = 'backoff_wait'
        elif kind == 'push_recovery_action':
            action = ACTION_GRIPPER_OPEN_BIG if flow.phase == 'PUSH_RECOVERY_OPEN' else 8
            if self._green_send_action(action, 0, now):
                self._delivery_stage = 'release_wait'
        elif kind == 'push_recovery_move':
            if not self._send_move_distance(flow.PUSH_RECOVERY_MOVES_MM[flow.phase], 1800, -vx, now):
                return
            self._green_stage_started = now
            self._delivery_stage = 'backoff_wait'
        elif kind == 'retry_delivery_search':
            mode = self._held_search_mode
            self.stop_all_actions(planned_stop=True, send_stop=False, preserve_state7=True)
            self._held_item_class = None
            self._held_green_count = 0
            self._held_single_green = False
            self._log_flow_event('delivery_push_retry', mode=mode, round=self._state7_completed_deliveries + 1)
            self._state7_start_macro(mode)
            return
        elif kind == 'retry_green':
            self.stop_all_actions(planned_stop=True, send_stop=False, preserve_state7=True)
            self._log_flow_event('delivery_green_retry', round=self._state7_completed_deliveries + 1)
            self._state7_start_macro('GREEN')
            return
        elif kind == 'recover':
            if not self._retry_held_delivery(now, message):
                self._stop_after_delivery_fault(message + '；未满足自动恢复条件')
            return
        elif kind == 'fault':
            if not self._retry_held_delivery(now, message):
                self._stop_after_delivery_fault(message)
            return
        elif kind=='done':
            continue_state7 = bool(self._state7_running and self._state7_stage in
                                   ('DELIVERY_VISUAL', 'DELIVERY_ODOM'))
            self.stop_all_actions(planned_stop=True, send_stop=False, preserve_state7=continue_state7)
            if continue_state7:
                self._state7_delivery_completed()
            else:
                self.status_line.setText(message)
            return
        self.status_line.setText(message)

    def _fault_return_pose(self, now):
        m, odom = self.delivery_map, self._last_odom_feedback
        if (self.comm.is_connected and not self._state8_status.get('local_control_active')
                and not self.comm.remote_control_owner and self._packed_pending is None
                and m is not None and m.is_anchored and m.has_received_pose and m.pose_valid
                and odom and odom[1].get('valid') and 0 <= now - odom[0] <= .5
                and 0 <= m.map_x_mm <= 3000 and 0 <= m.map_y_mm <= 3000 and math.isfinite(m.map_yaw_deg)):
            return m

    def _retry_search(self, now, message):
        if self._green_flow is None or self._green_capture_step_only or self._recovery_hold_confirmed:
            return False
        return self._queue_flow_fault(now, message)

    def _owns_fault_motion(self):
        return not (self.comm.remote_control_owner or self._state8_status.get('local_control_active'))

    def _queue_flow_fault(self, now, message, *, field_required=False):
        if not self._owns_fault_motion():
            return False
        r = self._search_fault_return
        if r is None:
            flow = self._delivery_flow
            if not (self._state7_running or (flow is not None and self._delivery_debug_phase is None)
                    or (self._green_flow is not None and not self._green_capture_step_only)
                    or (self._scatter_stage is not None and self._scatter_mode == 'all')
                    or (self._center_return_flow is not None and not self._center_step_only)):
                return False
            mode = (self._held_search_mode if flow is not None else
                    self._green_search_resume_mode or self._target_flow_mode)
            if mode not in ('GREEN', 'ORANGE', 'BLACK', 'ANY', 'MATERIAL'):
                mode = 'GREEN'
            outcome = 'scatter' if self._scatter_stage not in (None, 'sprint_idle', 'sprint_stop') else 'search'
            if flow is not None:
                outcome = flow.fault_resume_checkpoint(self._recovery_hold_confirmed,
                                                       release_inflight=self._delivery_stage == 'release_wait')
            elif self._center_chained_delivery and self._recovery_hold_confirmed:
                outcome = 'start_delivery'
            zone = flow.zone if flow is not None else self._own_delivery_zone()
            r = self._search_fault_return = dict(zone=zone, mode=mode, outcome=outcome,
                message=str(message), preserve_state7=self._state7_running, field_required=field_required)
            self._record_local_fault(message, '等待停车与有效里程计，之后回中心续跑')
            self._log_flow_event('flow_fault_checkpoint', outcome=outcome, mode=mode,
                                 item=self._held_item_class, round=self._state7_completed_deliveries + 1)
            backoff = now
        else:
            backoff = now + 1.0
            self._log_flow_event('fault_center_retry', reason=str(message), outcome=r['outcome'])
        # STOP supersedes an in-flight command. Do not replay an uncertain claw action.
        self._packed_pending = self._packed_late_terminal_expected = None
        self._packed_ack = self._packed_terminal = False
        self._delivery_relocalize_state = None
        self._recent_motion_tx.clear()
        seq = self._send_planned_stop() if self.comm.is_connected else None
        r.update(seq=seq, generation=self._motion_generation, stop_at=now,
                 stage='stop', start=now, backoff=backoff)
        self.status_line.setText('故障恢复：等待底盘确认停车与有效场地里程计')
        return True

    def _search_fault_return_tick(self, now):
        r = self._search_fault_return
        if not self._owns_fault_motion():
            self._stop_after_delivery_fault('故障恢复取消：控制权已切换', send_stop=False, recover=False)
            return
        if not self.comm.is_connected:
            return
        m = self._fault_return_pose(now)
        if r['field_required'] and (not self._last_odom_feedback
                                    or self._last_odom_feedback[1].get('flags', 0) & 5 != 5):
            m = None
        if r['stage'] != 'drive':
            last = self._last_motion_feedback
            if not (r['seq'] is not None and last and self._motion_generation > r['generation']
                    and 0 <= now - last[0] <= .5 and last[1].get('state') == 0
                    and last[1].get('command_seq') == r['seq']):
                if now - r['stop_at'] >= (.2 if r['seq'] is None else SafeDeliveryFlow.FAULT_STOP_ACK_TIMEOUT_S):
                    r.update(seq=self._send_planned_stop(), stop_at=now, generation=self._motion_generation)
                return
            r['zone'] = r['zone'] or self._own_delivery_zone()
            if m is None or r['zone'] not in OWN_HALF_CENTER_MM or now < r['backoff']:
                self.status_line.setText('故障恢复：底盘已停，等待可用的场地里程计')
                return
            if r['stage'] == 'arrived':
                cx, cy = OWN_HALF_CENTER_MM[r['zone']]
                if math.hypot(cx - m.map_x_mm, cy - m.map_y_mm) <= SafeDeliveryFlow.CENTER_TOLERANCE_MM:
                    self._resume_flow_fault(now, r)
                    return
            r.update(stage='drive', start=now)
            self._record_local_fault(r['message'], '正在回中心续跑')
        if m is None or now - r['start'] >= SafeDeliveryFlow.FAULT_RECOVERY_TIMEOUT_S:
            self._queue_flow_fault(now, '回中心途中里程计无效或超时')
            return
        forward, lateral, _ = self._configured_speed()
        remaining, vx, vy = SafeDeliveryFlow.odom_fault_return_velocity(
            r['zone'], m.map_x_mm, m.map_y_mm, m.map_yaw_deg, forward, lateral, self._diagonal_speed())
        if remaining <= SafeDeliveryFlow.CENTER_TOLERANCE_MM:
            r.update(seq=self._send_planned_stop(), generation=self._motion_generation, stage='arrived', stop_at=now)
        elif vx or vy:
            if self._send_step_frame(velocity_frame(self.comm.get_next_seq(), vx, vy, 0)):
                self.status_line.setText(f'故障后用里程计回己方中心，剩余 {remaining:.0f} mm')
        else:
            self._queue_flow_fault(now, '故障后回中心速度不可用')

    def _resume_flow_fault(self, now, r):
        outcome, mode, preserve = r['outcome'], r['mode'], r['preserve_state7']
        if outcome == 'delivery':
            self._delivery_flow.resume_delivery_at_fault_center(now)
            self._delivery_stage = 'run'
            self._delivery_retry_not_before = 0.0
            self._delivery_release_stop_seq = None
            result = '已回中心，继续原趟送区'
        else:
            if now < r.get('resume_after', 0):
                return
            self.stop_all_actions(planned_stop=True, send_stop=False, preserve_state7=preserve)
            if preserve:
                self._state7_running = True
            if outcome == 'start_delivery':
                self._start_state6_delivery(preserve_state7=preserve)
                result = '已回中心，继续原趟送区'
            elif outcome == 'scatter':
                self._start_scatter('search_only')
                if self._scatter_stage is not None:
                    self._scatter_mode = 'all'
                    if self._scatter_stage == 'wait_initial_idle':
                        self._scatter_stage = 'face_diagonal'
                result = '已回中心，继续找群撞散'
            else:
                if outcome == 'next_round' and preserve:
                    if 'next_mode' not in r:
                        self._state7_completed_deliveries += 1
                        r['next_mode'] = competition_search_mode(self._state7_completed_deliveries, self._allow_black,
                                                                 material_only=self._material_only)
                    mode = r['next_mode']
                if preserve:
                    self._state7_start_macro(mode)
                else:
                    self._start_macro_sequence({'GREEN': 'S2_MACRO', 'ORANGE': 'S3_ORANGE_MACRO',
                        'BLACK': 'S3_BLACK_MACRO', 'ANY': 'S3_ANY_MACRO', 'MATERIAL': 'S3_MATERIAL_MACRO'}[mode])
                result = '已回中心，开始下一趟' if outcome == 'next_round' and preserve else '已回中心，继续找块'
            if not self.action_timer.isActive():
                self._search_fault_return = r
                r['resume_after'] = now + 1.0
                self.action_timer.start(50)
                return
        self._search_fault_return = None
        self._record_local_fault(r['message'], result)
        self._log_flow_event('flow_fault_resumed', outcome=outcome, mode=mode,
                             round=self._state7_completed_deliveries + 1)

    def _square_fault(self, now, message):
        last = self._last_odom_feedback
        self._log_flow_event('delivery_square_relocalize_unconfirmed', stage=self._delivery_relocalize_state,
                             detail=message, odom=last[1] if last else None)
        if self._delivery_flow is not None:
            self._delivery_flow.square_relocalize_rejected = True
        if not self._queue_flow_fault(now, message, field_required=True):
            self._stop_after_delivery_fault(message, recover=False)

    def _retry_held_delivery(self, now, message, *, square_rejected=False):
        flow, m = self._delivery_flow, self.delivery_map
        odom = self._last_odom_feedback
        if (not self._recovery_hold_confirmed or not self._held_item_class or flow is None
                or not flow.can_retry_held_delivery() or not self.comm.is_connected
                or self._packed_pending is not None
                or (self._delivery_relocalize_state is not None and not square_rejected)
                or self._state8_status.get('local_control_active') or self.comm.remote_control_owner
                or m is None or not (m.is_anchored and m.has_received_pose and m.pose_valid)
                or not odom or not odom[1].get('valid') or not 0 <= now - odom[0] <= .5
                or not (0 <= m.map_x_mm <= 3000 and 0 <= m.map_y_mm <= 3000
                        and math.isfinite(m.map_yaw_deg))):
            return False
        phase = flow.phase
        if square_rejected:
            flow.square_relocalize_rejected = True
            self._delivery_relocalize_state = self._delivery_relocalize_pose = self._delivery_relocalize_seq = None
            self._delivery_relocalize_sent_at = self._delivery_relocalize_frame = None
            self._delivery_relocalize_attempts = 0
        flow.begin_fault_return(now)
        self._record_local_fault(message, '正在回中心续跑')
        self._log_flow_event('delivery_fault_retry', phase=phase, attempt=flow.fault_recovery_count,
                             item=self._held_item_class, round=self._state7_completed_deliveries + 1,
                             x_mm=m.map_x_mm, y_mm=m.map_y_mm, yaw_deg=m.map_yaw_deg)
        self._request_delivery_shift_stop()
        self.status_line.setText(message + '；等待底盘空闲后回己方中心')
        return True

    def _stop_after_delivery_fault(self, message, *, send_stop=True, recover=True):
        if recover and self._queue_flow_fault(time.monotonic(), message):
            return
        self._record_local_fault(message)
        self._recovery_hold_confirmed = False
        self.stop_all_actions(planned_stop=True, send_stop=send_stop)
        self.status_line.setText(message)

    def _log_flow_event(self, event, **fields):
        """Keep decision evidence that cannot be recovered from UART frames."""
        try:
            base = Path(os.environ.get('LOCALAPPDATA', str(Path.home() / 'AppData' / 'Local')))
            base = base / 'LocalizationConsole' / 'logs'
            base.mkdir(parents=True, exist_ok=True)
            now = datetime.now().astimezone()
            path = base / ('flow_' + now.strftime('%Y%m%d') + '.jsonl')
            record = {'time': now.isoformat(timespec='milliseconds'), 'event': event, **fields}
            with path.open('a', encoding='utf-8') as file:
                file.write(json.dumps(record, ensure_ascii=False, separators=(',', ':')) + '\n')
        except OSError:
            pass

    def _green_alignment_stop_ready(self, now):
        seq = self._green_align_stop_seq
        if seq is None:
            seq = self._send_planned_stop()
            if seq is not None:
                self._green_align_stop_seq = seq
                self._green_stop_generation = self._motion_generation
            return False
        last = self._last_motion_feedback
        if (not last or now-last[0] > .5
                or self._motion_generation <= self._green_stop_generation
                or last[1].get('state') != 0 or last[1].get('command_seq') != seq):
            self.status_line.setText('等待停车确认后开始物块二次对准')
            return False
        self._green_align_stop_seq = None
        return True

    def _green_action_wait_reason(self, now):
        if self._packed_pending is not None:
            return '前一个动作尚未结束'
        if not self._motion_ready():
            return '等待底盘空闲反馈（0x81）'
        if not self._last_odom_feedback or now-self._last_odom_feedback[0] > 1.0:
            return '等待里程计反馈（0x80）'
        if not self._last_odom_feedback[1].get('valid'):
            return '里程计反馈无效'
        return ''

    def _stop_before_delivery_release(self) -> None:
        self._delivery_wait_started = time.monotonic()
        seq = self._send_planned_stop()
        if seq is None:
            self._delivery_stage = 'release_stop'
            self.status_line.setText('张爪前停车帧未入队，保留步骤等待重发')
            return
        self._delivery_release_stop_seq = seq
        self._delivery_stop_generation = self._motion_generation
        self._delivery_stage = 'release_idle'
        self.status_line.setText('已发送张爪前停车指令，等待底盘空闲')

    def _send_flow_stop(self) -> bool:
        return self._send_planned_stop() is not None

    def _request_delivery_shift_stop(self) -> None:
        seq = self._send_planned_stop()
        self._delivery_stage = 'shift_stop_request' if seq is None else 'shift_idle'
        if seq is not None:
            self._delivery_shift_stop_seq = seq
            self._delivery_stop_generation = self._motion_generation

    def _send_planned_stop(self) -> int | None:
        """Register before enqueueing; preserve repeated telemetry across stages."""
        seq = self.comm.get_next_seq()
        now = time.monotonic()
        self._flow_stop_ack_deadlines = {
            pending_seq: deadline
            for pending_seq, deadline in self._flow_stop_ack_deadlines.items()
            if deadline >= now
        }
        self._flow_stop_ack_deadlines[seq] = now + 5.0
        if not self.comm.send_frame(stop_frame(seq)):
            self._flow_stop_ack_deadlines.pop(seq, None)
            return None
        return seq

    def _prepare_flow_start(self, **kwargs) -> None:
        """Do not create a braking window when STM32 is already idle."""
        idle = self._motion_ready()
        self.stop_all_actions(planned_stop=True, send_stop=False, **kwargs)
        if not idle:
            self._send_flow_stop()

    def _send_move_distance(self, distance_mm, direction_ddeg, speed_mm_s, now):
        if self._green_action_wait_reason(now):
            return False
        seq=self.comm.get_next_seq()
        if (self._last_action_feedback and
                (self._last_action_feedback[1].get('command_seq'), self._last_action_feedback[1].get('action_id')) == (seq, 9)):
            seq=self.comm.get_next_seq()
        raw=move_distance_frame(seq, distance_mm, direction_ddeg, speed_mm_s)
        self._packed_pending=(seq,9)
        self._packed_late_terminal_expected = None
        self._packed_feedback = None
        self._packed_ack=self._packed_terminal=False
        if not self.comm.send_frame(raw):
            self._packed_pending=None
            self.status_line.setText('定距帧暂未入队；保留步骤，通信恢复后重试')
            return False
        self._move_expected=(seq,9)
        self._move_deadline=now+max(5.0,1.5*distance_mm/speed_mm_s+3.0)+2.0
        return True

    def request_move_distance(self, distance_mm, direction_ddeg, speed_mm_s):
        if not self._can_start_action():
            return
        if self.action_timer.isActive():
            self.status_line.setText('请先停止当前动作')
            return
        now=time.monotonic()
        reason=self._green_action_wait_reason(now)
        if reason:
            self.status_line.setText('无法开始定距平移：'+reason)
            return
        try:
            if self._send_move_distance(distance_mm, direction_ddeg, speed_mm_s, now):
                seq=self._move_expected[0]
                deadline=self._move_deadline
                self.status_line.setText(f'定距平移已发送：{distance_mm} mm，方向 {direction_ddeg/10:g}°，{speed_mm_s} mm/s；等待反馈')
                QTimer.singleShot(2000, lambda: self._packed_timeout(seq, 9))
                QTimer.singleShot(round((deadline-now)*1000), lambda: self._manual_move_timeout(seq, deadline))
        except ValueError as exc:
            self.status_line.setText(f'定距参数无效：{exc}')

    def _manual_move_timeout(self, seq, deadline):
        if self._packed_pending == (seq, 9) and self._move_deadline == deadline:
            # A missing PC-side completion report is not proof that the STM32
            # motion failed. Do not inject a STOP or clear the command/flow;
            # the finite move has its own controller timeout and late 0x82
            # feedback can still settle this pending command.
            self.status_line.setText('定距移动反馈延迟：保留原命令和步骤等待底盘回报；需要停车请手动 STOP')

    def _green_send_action(self, action_id, arg_mm, now):
        if self._green_action_wait_reason(now):
            return False
        seq = self.comm.get_next_seq()
        if (self._last_action_feedback and self._last_action_feedback[1].get('command_seq') == seq and
                self._last_action_feedback[1].get('action_id') == action_id):
            seq = self.comm.get_next_seq()
        self._packed_pending = (seq, action_id)
        self._packed_late_terminal_expected = None
        self._packed_feedback = None
        self._packed_ack = self._packed_terminal = False
        if not self.comm.send_frame(action_frame(seq, action_id, arg_mm)):
            self._packed_pending = None
            self._green_expected = None
            self.status_line.setText('一次性动作帧暂未入队；保留请求阶段，通信恢复后重试')
            return False
        self._green_expected = (seq, action_id)
        self._recovery_hold_confirmed = False
        self._green_stage_started = now
        return True

    def _green_action_tick(self, now):
        if now < self._green_retry_not_before:
            self.status_line.setText('等待控制器空闲后重试本步骤')
            return
        if self._green_stage == 'close_request':
            # Wait for a fresh idle or completed-action state before closing.
            if (self._motion_generation > self._green_stop_generation
                    and self._packed_pending is None and self._motion_ready()
                    and self._green_send_action(8, 0, now)):
                self._green_stage = 'close_wait'
                self.status_line.setText('已发送闭合爪子动作，等待完成')
            elif self._green_flow is not None:
                reason = self._green_action_wait_reason(now) or '等待停车后的新反馈（0x81）'
                self.status_line.setText(f'找绿准备：{reason}')
            return
        if self._green_stage == 'capture_open_request':
            if (self._motion_generation > self._green_stop_generation and self._motion_ready()
                    and self._packed_pending is None
                    and self._green_send_action(self._green_capture_open_action, 0, now)):
                self._green_stage = 'capture_open_wait'
                open_name = ('大张爪' if self._green_capture_open_action == ACTION_GRIPPER_OPEN_BIG
                             else '小张爪')
                self.status_line.setText(f'已发送{open_name}动作，等待完成后抓捕')
            else:
                self.status_line.setText('等待新鲜底盘空闲反馈；张爪步骤保留')
            return
        if self._green_stage == 'capture_request':
            if self._green_grab_distance is None:
                self._stop_after_delivery_fault('抓捕重试缺少已确认距离')
                return
            speed, _, _ = self._configured_speed()
            if speed <= 0:
                self.status_line.setText('抓取直行速度为 0；调整前后速度后继续')
                return
            if self._send_move_distance(self._green_grab_distance, 0, speed, now):
                self._green_stage = 'capture_drive_wait'
                self._green_stage_started = now
                self.status_line.setText(f'已发送抓取直行 {self._green_grab_distance} mm，等待完成')
            return
        if self._green_stage == 'orange_small_open_request':
            if self._green_send_action(ACTION_GRIPPER_OPEN_SMALL, 0, now):
                self._green_stage = 'orange_small_open_wait'
                self.status_line.setText('橙块定距冲刺已完成，等待小张爪确认后左摆30°')
            return
        if self._green_stage == 'capture_close_request':
            if self._green_send_action(8, 0, now):
                self._green_stage = 'capture_wait'
                self.status_line.setText('已发送抓取合爪，等待完成后检视')
            else:
                reason = self._green_action_wait_reason(now)
                if reason:
                    self.status_line.setText(f'抓取合爪等待：{reason}')
            return
        expected = self._move_expected if self._green_stage == 'capture_drive_wait' else self._green_expected
        last = self._packed_feedback
        if last and expected:
            data = last[1]
            if (data.get('command_seq'), data.get('action_id')) == expected:
                if data.get('status') in (3, 4):
                    reason = data.get('reason_text', '')
                    if self._is_packed_busy_rejection(data):
                        if not self._clear_idle_busy_rejection(expected, data):
                            self.status_line.setText('找块步骤收到 BUSY 拒绝；等待当前控制 owner 释放')
                            return
                        self._green_busy_retry_count += 1
                        self._green_stage = {'close_wait': 'close_request',
                                             'capture_open_wait': 'capture_open_request',
                                             'capture_drive_wait': 'capture_request',
                                             'orange_small_open_wait': 'orange_small_open_request',
                                             'capture_wait': 'capture_close_request'}[self._green_stage]
                        self._green_stop_generation = self._motion_generation - 1
                        self._green_stage_started = now
                        self._green_retry_not_before = now + min(1.0, .25 * self._green_busy_retry_count)
                        self.status_line.setText(f'找块步骤收到 BUSY；保留当前步骤并退避重试（第 {self._green_busy_retry_count} 次）')
                        return
                    self._stop_after_delivery_fault(f'电控动作失败或取消：{reason}', recover=data.get('reason') != 1)
                    return
                if data.get('status') == 2 and self._packed_pending is None:
                    if self._green_stage == 'close_wait':
                        self._green_busy_retry_count = 0
                        self._green_flow = self._new_green_flow(now)
                        self._green_stage = 'vision'
                        self.status_line.setText('爪子姿态已完成，开始视觉搜索')
                    elif self._green_stage == 'capture_open_wait':
                        self._green_busy_retry_count = 0
                        self._green_stage = 'capture_request'
                        self._green_stage_started = now
                        open_name = ('大张爪' if self._green_capture_open_action == ACTION_GRIPPER_OPEN_BIG
                                     else '小张爪')
                        self.status_line.setText(f'{open_name}完成，准备定距直行')
                    elif self._green_stage == 'capture_drive_wait':
                        self._green_busy_retry_count = 0
                        self._green_stage_started = now
                        if self._green_capture_target_class == 'ORANGE':
                            self._green_stage = 'orange_small_open_request'
                            self.status_line.setText('橙块定距冲刺完成，准备小张爪')
                        else:
                            self._green_stage = 'capture_close_request'
                    elif self._green_stage == 'orange_small_open_wait':
                        self._green_busy_retry_count = 0
                        self._green_stage_started = now
                        self._green_stage = 'capture_turn_start'
                        self.status_line.setText('橙块小张爪完成，准备左摆30°')
                    elif self._green_stage == 'capture_wait' and self._green_capture_step_only:
                        self._green_busy_retry_count = 0
                        self._held_grab_distance = self._green_grab_distance
                        self._held_item_class = self._green_capture_target_class or self.target_class
                        self._held_search_mode = self._target_flow_mode
                        capture_mode = self._target_flow_mode
                        self._green_capture_step_only = False
                        self.stop_all_actions(planned_stop=True)
                        self._target_flow_mode = capture_mode
                        self.status_line.setText('抓捕动作完成；下一步可低头检视物块')
                    else:
                        self._green_busy_retry_count = 0
                        self._held_grab_distance = self._green_grab_distance
                        self._held_item_class = self._green_capture_target_class or self.target_class
                        self._begin_green_inspection(now)
                    return
        if now - self._green_stage_started > 15:
            self.status_line.setText('等待电控动作回执；保留当前步骤，不重复发送一次性动作')

    def _green_capture_turn_tick(self, now):
        stage = self._green_stage
        escape = stage.startswith('search_escape')
        start_stage, turn_stage, idle_stage = (('search_escape_start', 'search_escape', 'search_escape_idle')
                                             if escape else ('capture_turn_start', 'capture_turn', 'capture_turn_idle'))
        label = '找块脱困顺时针90°' if escape else '橙块左转30°'
        odom = self._last_odom_feedback
        yaw = (odom[1]['yaw_deg'] if odom and odom[0] > self._green_stage_started
               and now - odom[0] <= .5 and odom[1].get('valid') else None)
        if stage == start_stage:
            if escape and self._green_capture_stop_seq is None:
                self._green_capture_stop_seq = self._send_planned_stop()
                self._green_stop_generation = self._motion_generation
                self._green_stage_started = now
                return
            last = self._last_motion_feedback
            escape_idle = (not escape or (last and now - last[0] <= .5
                           and self._motion_generation > self._green_stop_generation
                           and last[1].get('state') == 0
                           and last[1].get('command_seq') == self._green_capture_stop_seq))
            if yaw is not None and escape_idle and not self._green_action_wait_reason(now):
                angular = self._configured_speed()[2]
                if angular <= 0:
                    self.status_line.setText('橙块左转速度为 0；调整旋转速度后继续')
                    return
                self._green_capture_turn = (SearchEscapeTurn if escape else OrangeCaptureTurn)(now, yaw, angular)
                self._green_stage = turn_stage
                return
            if now - self._green_stage_started <= 5.0:
                return
            message = '橙块左转等待有效里程计或底盘空闲超时'
        elif stage == turn_stage:
            if yaw is not None and now <= self._green_capture_turn.deadline:
                wz = self._green_capture_turn.velocity(yaw)
                if wz:
                    if self.comm.send_frame(velocity_frame(self.comm.get_next_seq(), 0, 0, wz)):
                        self.status_line.setText(f'{label}，剩余 {self._green_capture_turn.error(yaw):+.1f}°')
                    return
                seq = self._send_planned_stop()
                if seq is not None:
                    self._green_capture_stop_seq = seq
                    self._green_stop_generation = self._motion_generation
                    self._green_stage_started = now
                    self._green_stage = idle_stage
                    self.status_line.setText('橙块左转结束，等待底盘确认停车')
                return
            message = '橙块左转超时或里程计失效'
        else:
            last = self._last_motion_feedback
            if (yaw is not None and last and now - last[0] <= .5
                    and self._motion_generation > self._green_stop_generation
                    and last[1].get('state') == 0
                    and last[1].get('command_seq') == self._green_capture_stop_seq):
                error = self._green_capture_turn.error(yaw)
                if self._green_capture_turn.idle_confirmed_at is None:
                    self._green_capture_turn.idle_confirmed_at = now
                    return
                if now < self._green_capture_turn.idle_confirmed_at + .12 or odom[0] <= self._green_capture_turn.idle_confirmed_at:
                    return
                if abs(error) <= ORANGE_TURN_TOLERANCE_DEG:
                    if escape:
                        self._begin_search_camera_switch(now, 'up')
                    else:
                        self._green_stage = 'capture_close_request'
                    return
                if self._green_capture_turn.correct_after_stop(now, yaw):
                    self._green_stage = turn_stage
                    self.status_line.setText(f'{label}停车误差 {error:+.2f}°，自动补正')
                    return
                message = f'橙块转向停车后的航向误差 {error:+.1f}° 超限'
            elif now - self._green_stage_started <= 5.0:
                return
            else:
                message = '橙块左转停车确认超时'
        message = f'{label}：{message}'
        if not self._retry_search(now, message):
            self._record_local_fault(message)
            self.stop_all_actions(planned_stop=True)
            self.status_line.setText(message + '，流程已停止')

    def _green_measure_tick(self, now, obs, profile):
        box = self._current_target_box
        orientation = ('竖放' if self.target_class == 'ORANGE' and box is not None
                       and (float(box[3]) - float(box[1])) > (float(box[2]) - float(box[0])) else '横放')
        model_key = (self.target_class, orientation)
        if self._green_model is None or self._green_model_target != model_key:
            try:
                model, orientation = self._target_distance_model(self.target_class, box)
            except DistanceCalibrationError as exc:
                self.status_line.setText(f'{self.target_class}标定数据不可用；测距步骤保留：{exc}'); return
            self._green_model = model
            self._green_model_target = (self.target_class, orientation)
            self._green_samples = []
            self._green_sample_seq = None
            self._dense_votes = []
        if now - self._green_stage_started > 8 and len(self._green_samples) < 5:
            self.status_line.setText(f'继续采集新视觉帧（{len(self._green_samples)}/5）；流程保留')
        if abs(obs.error_x) > (GROUP_ALIGNMENT_PX if obs.group else GreenFlow.ALIGN_PX):
            if self._green_capture_step_only:
                self._green_samples = []
                self._green_sample_seq = obs.sequence
                self._green_flow.phase = 'FINAL_ALIGN'
                self._green_flow.aligned = 0
                self._green_flow.last_seq = obs.sequence
                self.status_line.setText('测距时目标偏离中心；自动回到视觉对准，随后继续测距'); return
            self._green_samples = []
            self._green_sample_seq = obs.sequence
            self._green_flow.phase = 'FINAL_ALIGN'
            self._green_flow.aligned = 0
            self._green_flow.last_seq = obs.sequence
            self.status_line.setText(f'测距时目标偏离 {obs.error_x:+.0f}px，正在重新对准')
            return
        scene = self._dense_scene
        if obs.sequence is None or not scene or scene[0] != obs.sequence or self._current_target_box is None:
            self._dense_votes.clear()
            self.status_line.setText('本帧缺少匹配的密集判断数据；等待下一帧重算')
            return
        if obs.sequence != self._green_sample_seq:
            self._green_sample_seq = obs.sequence
            try:
                allow_same_green = self._target_flow_mode in ('ANY', 'MATERIAL')
                dense = dense_neighbor(self._current_target_box, scene[1], scene[2], scene[3],
                                       target_class=self.target_class, allow_same_green=allow_same_green)
                open_action = ACTION_GRIPPER_OPEN_SMALL
                if profile and profile['count'] > 1:
                    dense = not profile['eligible']
                    if profile['eligible']:
                        open_action = ACTION_GRIPPER_OPEN_BIG
            except (TypeError, ValueError):
                self._dense_votes.clear()
                self.status_line.setText('本帧密集判断数据无效；等待下一帧重算')
                return
            vote = (dense, open_action, tuple(sorted(profile['classes'].items())) if obs.group else ())
            if self._dense_votes and self._dense_votes[-1][2] != vote[2]:
                self._green_samples.clear()
            self._log_flow_event('block_measure_sample', sequence=obs.sequence, target=self.target_class,
                                 target_confidence=self._current_target_confidence,
                                 bottom=obs.y_fraction, group=obs.group)
            self._green_samples.append(obs.y_fraction * 100)
            self._dense_votes = (self._dense_votes + [vote])[-2:]
        if len(self._green_samples) < 5:
            self.status_line.setText(f'停车测距采样中 {len(self._green_samples)}/5')
            return
        try:
            bottom = statistics.median(self._green_samples[-5:])
            predicted_distance = self._green_model.estimate(bottom)
            raw_distance = round(predicted_distance)
            orange = self.target_class == 'ORANGE'
            multiplier = ORANGE_GRAB_DISTANCE_MULTIPLIER if orange else GRAB_DISTANCE_MULTIPLIER
            distance = round(predicted_distance * multiplier)
            range_note = '（超出标定范围，采用最近标定距离）' if not self._green_model.points[0][0] <= bottom <= self._green_model.points[-1][0] else ''
        except DistanceCalibrationError as exc:
            self.status_line.setText(f'测距数据暂不可用；当前步骤保留：{exc}'); return
        if len(self._dense_votes) < 2 or self._dense_votes[0] != self._dense_votes[1]:
            self.status_line.setText('密集判断等待两个一致的新帧')
            return
        dense, open_action, _group_classes = self._dense_votes[-1]
        retry_target = (self._green_retry_scatter_class is not None
                        and self._green_retry_scatter_class == self.target_class)
        if dense and retry_target:
            scatter_distance = round(predicted_distance * DENSE_SCATTER_DISTANCE_MULTIPLIER)
            if not 20 <= scatter_distance <= 2000:
                self.status_line.setText('打散预测距离超出电控范围，等待新视觉数据')
                return
            speed, _, _ = self._configured_speed()
            scatter_speed = max(1, round(speed * 0.60)) if speed > 0 else 0
            if scatter_speed <= 0:
                self.status_line.setText('密集冲刺速度为 0；保留打散步骤，调整速度后继续'); return
            if (self._motion_generation > self._green_stop_generation
                    and self._send_move_distance(scatter_distance, 0, scatter_speed, now)):
                self._green_scatter_done_for_lock = True
                self._green_scatter_lock_until = float('inf')
                self._green_stage = 'dense_move_wait'
                self._log_flow_event('capture_plan', sequence=self._vision_seq, target=self.target_class,
                                     target_confidence=self._current_target_confidence, dense=True,
                                     decision='scatter', predicted_mm=raw_distance, scatter_mm=scatter_distance)
                self._green_stage_started = now
                self.status_line.setText(
                    f'上次抓错且复判仍密集，前冲 {scatter_distance} mm 打散一次'
                    f'（估距 {raw_distance} mm × {DENSE_SCATTER_DISTANCE_MULTIPLIER:g}，速度 {scatter_speed} mm/s）')
            else:
                self.status_line.setText('密集冲刺等待停车及电控空闲反馈')
            return
        if not 20 <= distance <= 2000:
            self.status_line.setText('测距数据暂不可用；当前步骤保留：估算行程不在电控允许范围')
            return
        if orange:
            open_action = ACTION_GRIPPER_OPEN_BIG
        elif dense:
            open_action = ACTION_GRIPPER_OPEN_SMALL
        self._green_grab_distance = distance
        self._green_capture_target_class = self.target_class
        self._green_capture_open_action = open_action
        if (self._motion_generation > self._green_stop_generation
                and self._green_send_action(open_action, 0, now)):
            self._green_retry_scatter_class = None
            self._green_capture_was_dense = dense
            self._log_flow_event('capture_plan', sequence=self._vision_seq, target=self.target_class,
                                 target_confidence=self._current_target_confidence, dense=dense,
                                 decision='grab', predicted_mm=raw_distance, grab_mm=distance,
                                 distance_multiplier=multiplier)
            self._green_stage = 'capture_open_wait'
            open_name = '大张爪' if open_action == ACTION_GRIPPER_OPEN_BIG else '小张爪'
            dense_note = ('；目标密集，先直接抓' if dense else
                          '；复判不密集，直接抓取' if retry_target else '')
            self.status_line.setText(
                f'下沿 {bottom:.1f}% → 当前估距 {raw_distance} mm × {multiplier:g} '
                f'= 抓取行程 {distance} mm{range_note}{dense_note}；先执行{open_name}，再抓捕')
        elif self._green_flow is not None:
            reason = (self._green_action_wait_reason(now) if self._motion_generation > self._green_stop_generation
                      else '等待停车后的新反馈（0x81）')
            self.status_line.setText(f'测距 5/5：{distance} mm；{reason or "等待电控反馈"}')

    def _green_dense_tick(self, now):
        expected = self._move_expected
        last = self._packed_feedback
        if last and expected:
            data = last[1]
            if (data.get('command_seq'), data.get('action_id')) == expected:
                if data.get('status') in (3, 4):
                    if self._clear_idle_busy_rejection(expected, data):
                        self._green_stage = 'vision'
                        self._green_flow.phase = 'MEASURE'
                        self._green_stop_generation = self._motion_generation - 1
                        self._green_scatter_done_for_lock = False
                        self._green_scatter_lock_until = 0.0
                        self._green_samples = []
                        self._green_sample_seq = self._vision_seq
                        self._dense_votes = []
                        self.status_line.setText('打散暂忙未执行，等待新帧重新测距')
                        return
                    if not self._is_packed_busy_rejection(data):
                        self._stop_after_delivery_fault('电控报告密集前冲失败', recover=data.get('reason') != 1)
                    return
                if data.get('status') == 2 and self._packed_pending is None:
                    self._green_retry_scatter_class = None
                    self.target_valid = False
                    self._green_flow = self._new_green_flow(now)
                    self._green_stage = 'vision'
                    self._green_scatter_lock_until = now + 0.75
                    self._green_tracker.current_observation = False
                    self._green_samples = []
                    self._green_sample_seq = None
                    self._dense_votes = []
                    self.status_line.setText('密集目标前冲完成；保留原目标并重新对准，随后抓取')
                    return
        deadline = self._move_deadline
        if now > deadline:
            self.status_line.setText('密集前冲仍等待匹配完成回执；步骤保留，未重复下发或清流程')

    def _inspection_send_camera(self, down, now):
        seq = self.set_camera_target(self.camera_preset(down) * 10)
        if seq is None:
            self.status_line.setText('相机命令暂未入队；保留抓后检视步骤并等待重发')
            return False
        self._inspection_camera_seq = seq
        self._inspection_camera_state = None
        self._green_stage_started = now
        return True

    def _begin_green_inspection(self, now, allow_recovery=None):
        # Recovery after an invalid inspection releases, backs away and reacquires.
        self._inspection_recovery_enabled = (self._green_stage == 'capture_wait'
                                             if allow_recovery is None else bool(allow_recovery))
        self._held_single_green = False
        self._held_green_count = 0
        self._inspection_result = None
        self._inspection_frames = []
        self._inspection_box_frames = []
        self._inspection_last_seq = None
        self._inspection_settle_s = self.inspection_settle_spin.value()
        self._inspection_vote_s = self.inspection_vote_spin.value()
        if self._inspection_send_camera(True, now):
            self._green_stage = 'inspect_down_wait'
            self.status_line.setText('正在低头检视爪内')

    def _start_green_inspection(self):
        if not self._can_start_action(require_vision=True):
            return
        if self.action_timer.isActive():
            self.status_line.setText('请先停止当前动作')
            return
        allow_recovery = self._held_grab_distance is not None
        target_mode = self._target_flow_mode
        self.stop_all_actions(planned_stop=True)
        self._target_flow_mode = target_mode
        self._green_flow = self._new_green_flow(time.monotonic())
        self._begin_green_inspection(time.monotonic(), allow_recovery=allow_recovery)
        if self._green_stage == 'inspect_down_wait':
            self.action_timer.start(50)

    def _green_inspection_tick(self, now):
        stage = self._green_stage
        timeout = max(10.0, self._inspection_settle_s + self._inspection_vote_s + 2.0)
        if now - self._green_stage_started > timeout:
            self.status_line.setText('抓后检视仍等待相机/新帧；步骤保留，不清除流程')
            return
        if stage in ('inspect_down_wait', 'inspect_up_wait'):
            if self._inspection_camera_state == 3:
                self._stop_after_delivery_fault('相机低头舵机失败')
                return
            if self._inspection_camera_state not in (1, 2):
                return
            if stage == 'inspect_down_wait':
                if now - self._green_stage_started < self._inspection_settle_s:
                    return
                self._inspection_vote_start = self._green_stage_started + self._inspection_settle_s
                self._inspection_vote_deadline = self._inspection_vote_start + self._inspection_vote_s
                self._green_stage = 'inspect_vote'
                self._inspection_last_seq = self._roi_latest[1] if self._roi_latest else None
                self.status_line.setText(f'低头稳定 {self._inspection_settle_s:.2f}s，开始 {self._inspection_vote_s:.2f}s 投票（无到位反馈）')
            else:
                if now - self._green_stage_started < CAMERA_UP_SETTLE_S:
                    return  # 32端没有舵机角度到位反馈，仅等待250ms机械稳定
                result, counts = self._inspection_result
                is_compliant = result == ('单绿块' if self._target_flow_mode == 'GREEN' else '合格物块')
                self._held_single_green = is_compliant
                if self._inspection_recovery_enabled and not is_compliant:
                    if result == '空':
                        self._green_retry_scatter_class = None
                        self._resume_green_search(now)
                        self.status_line.setText('抓空，抬头继续找物块')
                        return
                    self._green_retry_scatter_class = self._held_item_class if self._green_capture_was_dense else None
                    self._green_stage = 'recovery_open_request'
                    self._green_stage_started = now
                    self.status_line.setText(f'抓后检视不合格：{result}；准备张爪后退')
                    return
                if is_compliant:
                    self.switch_camera_preset('up')
                    g, k, b, o = counts
                    self._held_green_count = g
                    self._held_search_mode = self._target_flow_mode
                    self._recovery_hold_confirmed = True
                    if o > 0:
                        self._held_item_class = 'ORANGE'
                    elif k > 0:
                        self._held_item_class = 'BLACK'
                    else:
                        self._held_item_class = 'GREEN'

                    if self._state7_running:
                        if self._state7_stage == self._target_flow_mode:
                            self._state7_start_odom_delivery()
                        else:
                            self._state7_running = False
                            self._state7_stage = None
                            self.status_line.setText('状态7当前阶段与抓取流程不匹配，已退出循环')
                        return

                    if getattr(self, '_is_macro_running', False):
                        item_name = {'GREEN': '绿色物资', 'BLACK': '黑色物资', 'ORANGE': '伤员'}[
                            self._held_item_class]
                        self.action_timer.stop()
                        self._is_macro_running = False
                        self._action_cmd = ''
                        self._green_flow = None
                        self._green_stage = None
                        flow_name = '一键找绿流程' if self._target_flow_mode == 'GREEN' else '一键找任意物块流程'
                        next_step = ('未自动进入回中心或送安全区' if self._target_flow_mode == 'GREEN'
                                     else '类别已锁存；可手动点状态4送安全区')
                        self.status_line.setText(
                            f'抓后检视合格：{result}（绿/黑/蓝/橙={counts}）；{flow_name}完成，'
                            f'识别为{item_name}，已停止；{next_step}')
                        return
                    else:
                        self.action_timer.stop(); self._green_flow = None; self._green_stage = None
                        self.status_line.setText(f'抓后检视合格：{result}（绿/黑/蓝/橙={counts}）；已抬至抬头角度')
                        return
                if self._target_flow_mode in ('ANY', 'MATERIAL'):
                    self._held_item_class = None
                self.action_timer.stop(); self._green_flow = None; self._green_stage = None
                self.status_line.setText(f'抓后检视：{result}（绿/黑/蓝/橙={counts}）')
            return
        if self._inspection_camera_state == 3:
            self._stop_after_delivery_fault('抓后相机抬头舵机失败')
            return
        latest = self._roi_latest
        if (latest and self._inspection_vote_start <= latest[0] <= self._inspection_vote_deadline
                and now - latest[0] <= .75 and latest[1] != self._inspection_last_seq):
            self._inspection_last_seq = latest[1]
            self._inspection_frames.append(latest[2])
            self._inspection_box_frames.append({'sequence': latest[1], 'boxes': self._roi_latest_boxes})
        self.status_line.setText(f'爪内检视：{self._inspection_vote_s:.2f}s 投票，已采样 {len(self._inspection_frames)} 帧')
        violation = inspection_violation(self._inspection_frames, single_green=self._target_flow_mode == 'GREEN',
                                         single_orange=self._target_flow_mode == 'ORANGE', allow_black=self._allow_black,
                                         material_only=self._target_flow_mode == 'MATERIAL')
        if violation is not None or now >= self._inspection_vote_deadline:
            if violation is None and len(self._inspection_frames) < 3:
                self._inspection_vote_deadline = now + .15
                return
            if violation is not None:
                self._inspection_result = violation
            elif self._target_flow_mode != 'GREEN':
                self._inspection_result = vote_any_block_timed(
                    self._inspection_frames, allow_black=self._allow_black,
                    material_only=self._target_flow_mode == 'MATERIAL')
            else:
                self._inspection_result = vote_single_green_timed(self._inspection_frames)
            self._log_flow_event('capture_inspection', mode=self._target_flow_mode,
                                 result=self._inspection_result[0], counts=self._inspection_result[1],
                                 frames=list(self._inspection_frames), box_frames=list(self._inspection_box_frames),
                                 histogram=[{'counts': counts, 'votes': votes} for counts, votes in
                                            Counter(self._inspection_frames).most_common()],
                                 settle_s=self._inspection_settle_s, vote_s=self._inspection_vote_s,
                                 confidence=INSPECTION_CONFIDENCE, single_frame_veto=violation is not None)
            if self._inspection_send_camera(False, now):
                self._green_stage = 'inspect_up_wait'
                self.status_line.setText(f'爪内结果：{self._inspection_result[0]}；正在确认')

    def _green_recovery_tick(self, now):
        """Open the gripper, reverse, close the gripper, switch to block camera, and resume search."""
        stage = self._green_stage
        if stage in ('recovery_open_request', 'recovery_move_request', 'recovery_close_request'):
            if stage == 'recovery_open_request':
                if self._green_send_action(self._green_capture_open_action, 0, now):
                    self._green_stage = 'recovery_open_wait'
                    open_name = ('大张爪' if self._green_capture_open_action == ACTION_GRIPPER_OPEN_BIG
                                 else '小张爪')
                    self.status_line.setText(f'抓后结果不合格：已请求{open_name}，等待反馈')
            elif stage == 'recovery_close_request':
                if self._green_send_action(8, 0, now):
                    self._green_stage = 'recovery_close_wait'
                    self.status_line.setText('后退完成：已请求合爪，等待反馈')
            else:
                forward_speed, _, _ = self._configured_speed()
                if forward_speed <= 0:
                    self._stop_after_delivery_fault('张爪完成，但线速度为 0，未后退')
                    return
                if self._green_action_wait_reason(now):
                    return
                distance = GRAB_RECOVERY_REVERSE_MM
                if self._send_move_distance(distance, 1800, forward_speed, now):
                    self._green_stage = 'recovery_move_wait'
                    self.status_line.setText(f'张爪完成，后退 {distance} mm，速度 {forward_speed} mm/s')
                else:
                    self.status_line.setText('后退帧未入队；保留后退步骤并重试')
            return
        expected = self._green_expected if stage in ('recovery_open_wait', 'recovery_close_wait') else self._move_expected
        last = self._packed_feedback
        if last and expected:
            data = last[1]
            if (data.get('command_seq'), data.get('action_id')) == expected:
                if data.get('status') in (3, 4):
                    if self._is_packed_busy_rejection(data):
                        if self._clear_idle_busy_rejection(expected, data):
                            self._green_stage = stage.replace('_wait', '_request')
                            self.status_line.setText('抓后恢复暂忙未执行，等待空闲后重试')
                        return
                    self._stop_after_delivery_fault('抓后恢复动作失败', recover=data.get('reason') != 1)
                    return
                if data.get('status') == 2 and self._packed_pending is None:
                    if stage == 'recovery_open_wait':
                        self._green_stage = 'recovery_move_request'
                        self._green_stage_started = now
                        self.status_line.setText('张爪完成，准备后退')
                    elif stage == 'recovery_move_wait':
                        self._green_stage = 'recovery_close_request'
                        self._green_stage_started = now
                        self.status_line.setText('后退完成，准备合上爪子')
                    elif stage == 'recovery_close_wait':
                        self.switch_camera_preset('block')
                        self._resume_green_search(now)
                        mode_text = block_target_label(self._target_flow_mode, self._allow_black)
                        next_step = '重新对准后打散一次' if self._green_retry_scatter_class else f'继续寻找{mode_text}'
                        self.status_line.setText(f'后退20 cm并合爪完成，已切至物块角度；{next_step}')
                        return
        if now - self._green_stage_started > 15:
            self.status_line.setText('等待抓后张爪/后退回执；保留步骤，不提前进入下一动作')

    def _new_green_flow(self, now):
        return GreenFlow(now, vision_pid=self.vision_pid_check.isChecked(),
                         target_mode=self._target_flow_mode, allow_black=self._allow_black)

    def _resume_green_search(self, now):
        self._green_search_lap.reset()
        self._green_flow = self._new_green_flow(now)
        self._green_flow.phase = 'WAIT_SEARCH'
        self._green_flow.deadline = now + CAMERA_UP_SETTLE_S
        self._green_stage = 'vision'
        self.target_valid = False
        self._green_samples = []
        self._green_sample_seq = None
        self._dense_votes = []
        self._green_tracker.reset()
        self._held_single_green = False
        self._held_grab_distance = None
        self._held_item_class = None
        self._held_green_count = 0

    def _send_step_frame(self, frame: bytes) -> bool:
        if self.comm.send_frame(frame):
            return True
        self.status_line.setText("通信暂不可用：保留当前流程阶段，连接恢复后重试")
        return False

    def _visual_aim_wz(self, pid, error, limit, deadband):
        if self.vision_pid_check.isChecked():
            return pid.step(self._vision_updated, self._vision_seq, error, deadband, limit, minimum=12)
        pid.reset()
        return alignment_wz(error, limit, deadband)

    def _tick_closed_loop_align(self) -> None:
        """视觉闭环居中对准计算：error_x = target_x - 640，统一死区 ±50px。"""
        err_x = self.error_x
        abs_err = abs(err_x)

        # 居中判据：误差在统一视觉对准死区内。
        if abs_err <= ALIGN_DEADBAND_PX:
            self._manual_vision_pid.reset()
            if self._vision_seq != self._last_align_seq:
                self.align_settle_count += 1
                self._last_align_seq = self._vision_seq
            # 连续 2 帧确认居中稳定
            if self.align_settle_count >= ALIGN_SETTLE_FRAMES:
                self.stop_all_actions(planned_stop=True)
                self.status_line.setText(
                    f"对准成功！目标进入画面中央死区 (X={self.target_x:.1f}, error_x={err_x:+d}px <= ±{ALIGN_DEADBAND_PX:.0f}px)"
                )
                return
            else:
                # 已经进入死区，微刹车静止确认
                seq = self.comm.get_next_seq()
                raw = velocity_frame(seq, 0, 0, 0)
                self._send_step_frame(raw)
                return

        # 目标不在死区，重置稳定计数
        self.align_settle_count = 0

        # P 比例转向控制
        # 当目标在右侧时 (err_x > 0)，约定顺时针为正（实际方向须现场确认）；
        # 当目标在左侧时 (err_x < 0)，约定逆时针为负
        _, _, max_wz = self._configured_speed()
        wz_out = self._visual_aim_wz(self._manual_vision_pid, err_x, max_wz, GreenFlow.ALIGN_PX)

        seq = self.comm.get_next_seq()
        raw = velocity_frame(seq, 0, 0, wz_out)
        if not self._send_step_frame(raw):
            return
        self.status_line.setText(
            f"视觉居中对准中... 目标X={self.target_x:.1f} (error_x: {err_x:+d}px), 输出角速度 wz={wz_out}"
        )

    def _tick_closed_loop_approach(self) -> None:
        """视觉逼近停车位：检测框下沿到线后停车。"""
        # 停车线判据
        stop_y = getattr(self, "_stop_target_y", TARGET_NEAR_CENTER_Y)
        bottom_y = self.target_bottom_fraction * CAMERA_HEIGHT
        if self._vision_seq != self._approach_last_seq:
            self._approach_last_seq = self._vision_seq
            self.near_settle_count = self.near_settle_count + 1 if bottom_y >= stop_y else 0
            self._approach_error_frames = self._approach_error_frames + 1 if abs(self.error_x) > GreenFlow.REAIM_PX else 0
        if self.near_settle_count >= 1:
            self.stop_all_actions(planned_stop=True)
            self.status_line.setText(f"已抵达停车位：目标下沿 {self.target_bottom_fraction * 100:.1f}%，已刹车")
            return

        # 直行同时根据 error_x 微调偏航
        vx_out, _, max_wz = self._configured_speed()
        err_x = self.error_x
        if self._approach_error_frames >= 2:
            self._approach_correcting = True
        if self._approach_correcting and abs(err_x) <= GreenFlow.ALIGN_PX:
            self._approach_correcting = False
        if self._approach_correcting:
            wz_out = self._visual_aim_wz(self._manual_vision_pid, err_x, max_wz, GreenFlow.ALIGN_PX)
        else:
            self._manual_vision_pid.reset()
            wz_out = 0

        seq = self.comm.get_next_seq()
        raw = velocity_frame(seq, vx_out, 0, wz_out)
        if not self._send_step_frame(raw):
            return
        self.status_line.setText(
            f"逼近停车位：下沿 {self.target_bottom_fraction * 100:.1f}% / {stop_y / CAMERA_HEIGHT * 100:.1f}% (vx={vx_out}, wz={wz_out})"
        )

    def stop_all_actions(self, send_stop: bool = True, preserve_state7: bool = False,
                         preserve_search_resume: bool = False, planned_stop: bool = False) -> None:
        """Abort local flows; send a chassis STOP unless only detaching a rejected BUSY queue."""
        self._search_fault_return = None
        self._manual_vision_pid.reset()
        if not preserve_state7:
            self._state7_running = False
            self._state7_stage = None
        if not (preserve_search_resume or preserve_state7):
            self._green_search_resume_mode = None
            self._green_search_lap.reset()
        self._green_flow = None
        self._scatter_stage = None
        self._scatter_group = None
        self._scatter_filter_box = None
        self._scatter_miss_count = 0
        self._scatter_vision_lost_since = None
        self._scatter_detection_at = 0.0
        self._scatter_pending_group = None
        self._scatter_pending_frames = 0
        self._scatter_last_sequence = None
        self._scatter_sprint = None
        self._target_flow_mode = 'GREEN'
        self._green_stage = None
        self._green_model_target = None
        self._green_capture_step_only = False
        self._green_capture_target_class = None
        self._green_retry_scatter_class = None
        self._green_expected = None
        self._green_scatter_done_for_lock = False
        self._green_scatter_lock_until = 0.0
        self._inspection_camera_seq = None
        self._inspection_camera_state = None
        self._green_lock_box = None
        self._green_tracker.reset()
        self._delivery_flow = None
        self._delivery_lab_profile = None
        self._delivery_lab_error = None
        self._delivery_stage = None
        self._manual_material_stop_zone = None
        self._delivery_relocalize_state = None
        self._delivery_relocalize_pose = None
        self._delivery_relocalize_seq = None
        self._delivery_relocalize_sent_at = None
        self._center_return_flow = None
        self._center_chained_delivery = False
        self._center_step_only = False
        self._center_step_phase = None
        self._center_waiting_idle = False
        self._delivery_debug_phase = None
        self._is_macro_running = False
        self._move_expected = None
        self._packed_late_terminal_expected = None
        self._safe_lock_box = None
        self.action_timer.stop()
        # Preserve planned STOP records until their existing 5-second deadline:
        # a local phase change does not cancel already transmitted feedback.
        now = time.monotonic()
        self._flow_stop_ack_deadlines = {
            seq: deadline for seq, deadline in self._flow_stop_ack_deadlines.items()
            if deadline >= now
        }
        self._manual_action_wait = None
        self._manual_action_inflight = None
        self._action_remaining_ticks = 0
        self._action_cmd = ""
        self._active_vx = 0
        self._active_vy = 0
        self._active_wz = 0
        self.is_continuous_spin = False
        self._continuous_spin_vision_lost_since = None
        self.is_closed_loop_align = False
        self.is_closed_loop_approach = False
        self._closed_loop_target_missing_since = None
        self._closed_loop_searching = False
        self.align_settle_count = 0
        self.near_settle_count = 0
        self._last_align_seq = None

        # Reset spin buttons text and style
        if hasattr(self, "s1_spin_btn"):
            self.s1_spin_btn.setText("2. 旋转搜索绿块")
            self.s1_spin_btn.setStyleSheet("")
        if hasattr(self, "s3_spin_btn"):
            self.s3_spin_btn.setText("2. 旋转搜索任意物块")
            self.s3_spin_btn.setStyleSheet("")
        if hasattr(self, "s4_spin_btn"):
            self.s4_spin_btn.setText("1. 自转搜寻物块")
            self.s4_spin_btn.setStyleSheet("")
        if hasattr(self, "s5_spin_btn"):
            self.s5_spin_btn.setText("2. 自转搜寻安全区")
            self.s5_spin_btn.setStyleSheet("")

        if send_stop:
            # State 8 is an observer-only PC session: stop through RDK so the
            # PC TCP client cannot compete with the local command owner.
            if self.current_state_id == 8:
                self._request_state8('stop', {})
                self._confirmed_busy_rejection_seq = None
                self.status_line.setText('已请求 RDK 本地状态8停车')
            elif planned_stop:
                self._send_flow_stop()
            else:
                seq = self.comm.get_next_seq()
                self._flow_stop_ack_deadlines.pop(seq, None)
                self.comm.send_frame(stop_frame(seq))
            self._confirmed_busy_rejection_seq = None
            self.status_line.setText(f"当前状态: [{self.state_buttons[self.current_state_id].text()}] | 已停止刹车 (IDLE)")
        else:
            self.status_line.setText('上位机流程已暂停，未下发 STOP；底盘现有控制权保持不变')
