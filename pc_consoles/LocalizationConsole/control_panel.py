"""Interactive Command Control Panel for RDK-STM32 v0.2 (Classic Light Theme)."""

from __future__ import annotations

import math

from PySide6.QtCore import QPointF, QSettings, QTimer, Qt, Signal
from PySide6.QtGui import QColor, QFont, QKeyEvent, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from comm_client import CommClient
from motion_geometry import DEFAULT_DIAGONAL_SPEED_MM_S, DEFAULT_LATERAL_SPEED_MM_S
from protocol_v02 import (
    ACTION_GRIPPER_OPEN_BIG,
    ACTION_GRIPPER_OPEN_SMALL,
    reset_odom_frame,
    servo_frame,
    stop_frame,
    velocity_frame,
)
from safe_delivery_flow import SafeDeliveryFlow
from state_debugger import StateDebuggerWidget


class ControlPanel(QWidget):
    """Control panel exposing STOP, SET_VELOCITY, SET_SERVO and RESET_ODOM."""

    def __init__(self, comm: CommClient, parent: QWidget | None = None):
        super().__init__(parent)
        self.comm = comm
        self.parent_window = parent
        self.setFocusPolicy(Qt.StrongFocus)
        self._key_pressed_directions: set[str] = set()
        self._camera_pending_seq = None
        self._gripper_confirmed_action: int | None = None
        self._gripper_pending: tuple[int, int] | None = None
        self._camera_settings = QSettings('RescueRobot', 'LocalizationConsole')

        self._setup_ui()
        self.state_debugger.set_speed_provider(
            lambda: (self.forward_speed_spin.value(), self.lateral_speed_spin.value(),
                     self.angular_speed_spin.value(), self.diagonal_speed_spin.value()),
            push_speed_provider=self.push_speed_spin.value,
        )
        self.state_debugger.manual_motion_active = lambda: bool(self._key_pressed_directions)
        self.state_debugger.release_manual_motion = self._key_pressed_directions.clear
        self.state_debugger.delivery_map = getattr(self.parent_window, 'map_widget', None)
        self.state_debugger.camera_command = self._send_servo

        def _get_camera_preset(target):
            if target in ('block', '物块'):
                return self.cam_block_angle.value()
            elif target in (True, 'down', '低头'):
                return self.cam_down_angle.value()
            else:
                return self.cam_up_angle.value()

        self.state_debugger.camera_preset = _get_camera_preset
        self.state_debugger.cam_block_angle = self.cam_block_angle
        self.state_debugger.cam_down_angle = self.cam_down_angle
        self.state_debugger.cam_up_angle = self.cam_up_angle
        self.forward_speed_spin.valueChanged.connect(self.state_debugger.refresh_speed_display)
        self.lateral_speed_spin.valueChanged.connect(self.state_debugger.refresh_speed_display)
        self.diagonal_speed_spin.valueChanged.connect(self.state_debugger.refresh_speed_display)
        self.angular_speed_spin.valueChanged.connect(self.state_debugger.refresh_speed_display)
        self.push_speed_spin.valueChanged.connect(self.state_debugger.refresh_speed_display)
        self.forward_speed_spin.valueChanged.connect(lambda value: self._camera_settings.setValue('motion/forward_speed', value))
        self.lateral_speed_spin.valueChanged.connect(lambda value: self._camera_settings.setValue('motion/lateral_only_speed', value))
        self.diagonal_speed_spin.valueChanged.connect(lambda value: self._camera_settings.setValue('motion/diagonal_speed', value))
        self.angular_speed_spin.valueChanged.connect(lambda value: self._camera_settings.setValue('motion/angular_speed', value))
        self.push_speed_spin.valueChanged.connect(lambda value: self._camera_settings.setValue('motion/push_speed', value))
        self._setup_signals()
        self._setup_velocity_timer()

    def _setup_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(10)

        # Light / Crisp Card Style
        self.setStyleSheet(
            """
            QGroupBox {
                font-weight: bold;
                border: 1px solid #D2DFE8;
                border-radius: 8px;
                margin-top: 10px;
                padding-top: 10px;
                color: #1F3446;
                background-color: #FFFFFF;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 12px;
                padding: 0 4px;
                color: #1F3446;
                font-size: 13px;
                font-weight: bold;
            }
            QPushButton {
                background-color: #F4F8FB;
                border: 1px solid #D2DFE8;
                border-radius: 6px;
                padding: 6px 12px;
                color: #1F3446;
                font-size: 12px;
                font-weight: 500;
            }
            QPushButton:hover {
                background-color: #E2E8F0;
                border-color: #C6D6E1;
            }
            QPushButton:pressed {
                background-color: #D2DFE8;
            }
            QLineEdit, QSpinBox, QComboBox {
                background-color: #FFFFFF;
                border: 1px solid #D2DFE8;
                border-radius: 6px;
                padding: 4px 8px;
                color: #1F3446;
                font-size: 12px;
            }
            QLineEdit:focus, QSpinBox:focus, QComboBox:focus {
                border-color: #236A85;
            }
            QLabel {
                color: #1F3446;
                font-size: 12px;
            }
            """
        )

        # ================= 1. 连接与锚点配置 =================
        conn_box = QGroupBox("连接与出发区")
        conn_layout = QVBoxLayout(conn_box)

        row1 = QHBoxLayout()
        row1.addWidget(QLabel("IP:"))
        self.ip_input = QLineEdit("192.168.1.100")
        self.ip_input.setPlaceholderText("RDK IP")
        row1.addWidget(self.ip_input, 2)

        row1.addWidget(QLabel("端口:"))
        self.port_input = QSpinBox()
        self.port_input.setRange(1000, 65535)
        self.port_input.setValue(8768)
        row1.addWidget(self.port_input, 1)

        self.connect_btn = QPushButton("连接 RDK")
        self.connect_btn.setStyleSheet(
            "background-color: #236A85; color: white; font-weight: bold; border-radius: 6px; padding: 6px 12px;"
        )
        self.connect_btn.clicked.connect(self._toggle_connection)
        row1.addWidget(self.connect_btn, 1)
        conn_layout.addLayout(row1)

        row2 = QHBoxLayout()
        row2.addWidget(QLabel("出发区锚点:"))
        self.zone_combo = QComboBox()
        self.zone_combo.addItems([
            "1号出发区 (左上, 150, 2850)",
            "2号出发区 (右上, 2850, 2850)",
            "3号出发区 (左下, 150, 150)",
            "4号出发区 (右下, 2850, 150)",
            "5号场地中心 (中央, 1500, 1500)",
        ])
        row2.addWidget(self.zone_combo, 2)

        self.clear_traj_btn = QPushButton("清空轨迹")
        row2.addWidget(self.clear_traj_btn, 1)
        conn_layout.addLayout(row2)

        layout.addWidget(conn_box)

        # ================= 2. 0x10 急停按钮 (超大高亮红) =================
        self.stop_btn = QPushButton("紧急制动 STOP (Space)")
        self.stop_btn.setFixedHeight(45)
        self.stop_btn.setStyleSheet(
            "background-color: #DC2626; color: #FFFFFF; font-size: 15px; font-weight: bold; border-radius: 8px;"
        )
        self.stop_btn.clicked.connect(self.trigger_stop)
        layout.addWidget(self.stop_btn)

        # ================= 3. 双分页选项卡 =================
        self.tabs = QTabWidget()
        self.tabs.setStyleSheet(
            """
            QTabWidget::pane {
                border: 1px solid #D2DFE8;
                border-radius: 8px;
                background-color: #FFFFFF;
                top: -1px;
            }
            QTabBar::tab {
                background-color: #F1F5F9;
                border: 1px solid #D2DFE8;
                border-bottom: none;
                border-top-left-radius: 6px;
                border-top-right-radius: 6px;
                padding: 7px 14px;
                font-weight: bold;
                font-size: 12px;
                color: #475569;
                margin-right: 2px;
            }
            QTabBar::tab:selected {
                background-color: #FFFFFF;
                border-bottom: 2px solid #236A85;
                color: #236A85;
            }
            QTabBar::tab:hover {
                background-color: #E2E8F0;
            }
            QScrollArea {
                border: none;
                background-color: transparent;
            }
            """
        )

        # ----- Tab 1: 比赛状态机分步调试 (状态 1 ~ 8) -----
        self.state_debugger = StateDebuggerWidget(self.comm, self)
        self.tabs.addTab(self.state_debugger, "比赛状态机分步调试")

        # ----- Tab 2: 手动电控 -----
        manual_widget = QWidget()
        manual_layout = QVBoxLayout(manual_widget)
        manual_layout.setContentsMargins(4, 4, 4, 4)
        manual_layout.setSpacing(8)

        # 0x11 全向速度遥控
        vel_box = QGroupBox("0x11 全向移动 (支持 W/A/S/D 组合按住，空格刹车)")
        vel_layout = QVBoxLayout(vel_box)

        # Speed settings
        speed_row = QGridLayout()
        legacy_linear = self._camera_settings.value('motion/linear_speed', 100, type=int)
        speed_row.addWidget(QLabel("前后移动:"), 0, 0)
        self.forward_speed_spin = QSpinBox()
        self.forward_speed_spin.setRange(0, 32767)
        self.forward_speed_spin.setValue(
            self._camera_settings.value('motion/forward_speed', legacy_linear, type=int))
        self.forward_speed_spin.setSuffix(" mm/s")
        self.forward_speed_spin.setFixedWidth(118)
        speed_row.addWidget(self.forward_speed_spin, 0, 1)

        speed_row.addWidget(QLabel("平移:"), 0, 2)
        self.lateral_speed_spin = QSpinBox()
        self.lateral_speed_spin.setRange(0, 32767)
        self.lateral_speed_spin.setValue(
            self._camera_settings.value('motion/lateral_only_speed', DEFAULT_LATERAL_SPEED_MM_S, type=int))
        self.lateral_speed_spin.setSuffix(" mm/s")
        self.lateral_speed_spin.setFixedWidth(118)
        speed_row.addWidget(self.lateral_speed_spin, 0, 3)

        speed_row.addWidget(QLabel("斜移:"), 1, 2)
        self.diagonal_speed_spin = QSpinBox()
        self.diagonal_speed_spin.setRange(0, 32767)
        self.diagonal_speed_spin.setValue(
            self._camera_settings.value('motion/diagonal_speed', DEFAULT_DIAGONAL_SPEED_MM_S, type=int))
        self.diagonal_speed_spin.setSuffix(" mm/s")
        self.diagonal_speed_spin.setFixedWidth(118)
        speed_row.addWidget(self.diagonal_speed_spin, 1, 3)

        speed_row.addWidget(QLabel("旋转角速度:"), 1, 0)
        self.angular_speed_spin = QSpinBox()
        self.angular_speed_spin.setRange(0, 3276)
        self.angular_speed_spin.setValue(self._camera_settings.value('motion/angular_speed', 20, type=int))
        self.angular_speed_spin.setSuffix(" °/s")
        self.angular_speed_spin.setFixedWidth(105)
        speed_row.addWidget(self.angular_speed_spin, 1, 1)

        speed_row.addWidget(QLabel("最终推进:"), 2, 0)
        self.push_speed_spin = QSpinBox()
        self.push_speed_spin.setRange(1, SafeDeliveryFlow.MAX_PUSH_SPEED_MM_S)
        self.push_speed_spin.setValue(
            self._camera_settings.value('motion/push_speed', SafeDeliveryFlow.PUSH_SPEED_MM_S, type=int))
        self.push_speed_spin.setSuffix(" mm/s")
        self.push_speed_spin.setFixedWidth(118)
        self.push_speed_spin.setToolTip('用于物块最终推入安全区。RDK 状态8通过“同步本地参数”应用。')
        speed_row.addWidget(self.push_speed_spin, 2, 1)
        vel_layout.addLayout(speed_row)
        shared_note = QLabel("速度用于手动及状态调试；实际速度和可用范围由电控固件决定。")
        shared_note.setWordWrap(True)
        vel_layout.addWidget(shared_note)

        # Direction Pad Grid
        dpad_grid = QGridLayout()
        dpad_grid.setSpacing(6)

        btn_fl = QPushButton("↖ 左前")
        btn_f = QPushButton("↑ 前进 (W)")
        btn_fr = QPushButton("↗ 右前")
        btn_l = QPushButton("← 左移 (A)")
        btn_stop = QPushButton("● 刹车\n(Space)")
        btn_stop.setStyleSheet(
            "background-color: #FEE2E2; color: #DC2626; border: 1.5px solid #F87171; font-weight: bold; font-size: 11px;"
        )
        btn_r = QPushButton("右移 (D) →")
        btn_bl = QPushButton("↙ 左后")
        btn_b = QPushButton("↓ 后退 (S)")
        btn_br = QPushButton("↘ 右后")

        btn_rot_ccw = QPushButton("↺ 左转 (Q)")
        btn_rot_cw = QPushButton("↻ 右转 (E)")

        dpad_grid.addWidget(btn_fl, 0, 0)
        dpad_grid.addWidget(btn_f, 0, 1)
        dpad_grid.addWidget(btn_fr, 0, 2)
        dpad_grid.addWidget(btn_l, 1, 0)
        dpad_grid.addWidget(btn_stop, 1, 1)
        dpad_grid.addWidget(btn_r, 1, 2)
        dpad_grid.addWidget(btn_bl, 2, 0)
        dpad_grid.addWidget(btn_b, 2, 1)
        dpad_grid.addWidget(btn_br, 2, 2)

        rot_row = QHBoxLayout()
        rot_row.addWidget(btn_rot_ccw)
        rot_row.addWidget(btn_rot_cw)
        vel_layout.addLayout(dpad_grid)
        vel_layout.addLayout(rot_row)

        # Velocity Real-time Status Label
        self.vel_status_label = QLabel("当前速度: 静止 (支持 W+A 组合全向移动，空格刹车)")
        self.vel_status_label.setStyleSheet("color: #60798B; font-weight: 500; font-size: 11px; margin-top: 2px;")
        vel_layout.addWidget(self.vel_status_label)

        # Hook D-Pad mouse press & release for continuous hold-to-move
        self._bind_hold_btn(btn_f, "F")
        self._bind_hold_btn(btn_b, "B")
        self._bind_hold_btn(btn_l, "L")
        self._bind_hold_btn(btn_r, "R")
        self._bind_hold_btn(btn_fl, "FL")
        self._bind_hold_btn(btn_fr, "FR")
        self._bind_hold_btn(btn_bl, "BL")
        self._bind_hold_btn(btn_br, "BR")
        self._bind_hold_btn(btn_rot_ccw, "CCW")
        self._bind_hold_btn(btn_rot_cw, "CW")
        btn_stop.clicked.connect(self.trigger_stop)

        manual_layout.addWidget(vel_box)

        self.motion_status_label = QLabel("底盘状态: 空闲 (IDLE)")
        self.motion_status_label.setWordWrap(True)
        manual_layout.addWidget(self.motion_status_label)

        # 0x13 舵机与推料机构
        servo_box = QGroupBox("相机舵机与爪子开度")
        servo_layout = QVBoxLayout(servo_box)

        # Camera Pitch row (三种预设角度：物块角度、抬头角度、低头角度 + 临时角度)
        cam_row = QGridLayout()
        self.cam_block_btn = QPushButton("转至物块角度")
        self.cam_block_angle = QSpinBox()
        self.cam_block_angle.setRange(0, 180)
        self.cam_block_angle.setSuffix('°')
        self.cam_block_angle.setValue(self._camera_settings.value('camera/block_deg', 150, type=int))
        self.cam_block_angle.valueChanged.connect(lambda n: self._camera_settings.setValue('camera/block_deg', n))

        self.cam_up_btn = QPushButton("转至抬头角度")
        self.cam_up_angle = QSpinBox()
        self.cam_up_angle.setRange(0, 180)
        self.cam_up_angle.setSuffix('°')
        self.cam_up_angle.setValue(self._camera_settings.value('camera/up_deg', 112, type=int))
        self.cam_up_angle.valueChanged.connect(lambda n: self._camera_settings.setValue('camera/up_deg', n))

        self.cam_down_btn = QPushButton("转至低头角度")
        self.cam_down_angle = QSpinBox()
        self.cam_down_angle.setRange(0, 180)
        self.cam_down_angle.setSuffix('°')
        self.cam_down_angle.setValue(self._camera_settings.value('camera/down_deg', 158, type=int))
        self.cam_down_angle.valueChanged.connect(lambda n: self._camera_settings.setValue('camera/down_deg', n))

        self.cam_angle_spin = QSpinBox()
        self.cam_angle_spin.setRange(0, 180)
        self.cam_angle_spin.setValue(150)
        self.cam_angle_spin.setPrefix("临时: ")
        self.cam_angle_spin.setSuffix("°")
        self.cam_set_btn = QPushButton("设置")

        self.cam_block_btn.clicked.connect(lambda: self.state_debugger.set_camera_target(self.cam_block_angle.value() * 10))
        self.cam_up_btn.clicked.connect(lambda: self.state_debugger.set_camera_target(self.cam_up_angle.value() * 10))
        self.cam_down_btn.clicked.connect(lambda: self.state_debugger.set_camera_target(self.cam_down_angle.value() * 10))
        self.cam_set_btn.clicked.connect(lambda: self.state_debugger.set_camera_target(self.cam_angle_spin.value() * 10))

        cam_row.addWidget(self.cam_block_btn, 0, 0)
        cam_row.addWidget(self.cam_block_angle, 0, 1)
        cam_row.addWidget(self.cam_up_btn, 0, 2)
        cam_row.addWidget(self.cam_up_angle, 0, 3)

        cam_row.addWidget(self.cam_down_btn, 1, 0)
        cam_row.addWidget(self.cam_down_angle, 1, 1)
        cam_row.addWidget(self.cam_angle_spin, 1, 2)
        cam_row.addWidget(self.cam_set_btn, 1, 3)
        servo_layout.addLayout(cam_row)

        # Gripper pose selectors use the packed STM32 actions, not raw servo angles.
        mech_row = QHBoxLayout()
        mech_row.addWidget(QLabel("爪子开度:"))
        self.gripper_switch_group = QButtonGroup(self)
        self.gripper_switch_group.setExclusive(True)
        self.gripper_big_btn = QPushButton("大张爪")
        self.gripper_small_btn = QPushButton("小张爪")
        for button in (self.gripper_big_btn, self.gripper_small_btn):
            button.setCheckable(True)
            button.setMinimumHeight(34)
            button.setStyleSheet(
                "QPushButton { background:#F4F8FB; border:1px solid #C9D8E4; border-radius:6px; padding:5px 14px; }"
                "QPushButton:checked { background:#236A85; color:white; font-weight:bold; border:1px solid #1D5A72; }"
            )
            self.gripper_switch_group.addButton(button)
        self.gripper_big_btn.setToolTip("发送动作7：大张爪，舵机目标145°/45°")
        self.gripper_small_btn.setToolTip("发送动作14：小张爪，舵机目标155°/55°")
        self.gripper_big_btn.clicked.connect(
            lambda _checked=False: self._request_gripper_pose(ACTION_GRIPPER_OPEN_BIG))
        self.gripper_small_btn.clicked.connect(
            lambda _checked=False: self._request_gripper_pose(ACTION_GRIPPER_OPEN_SMALL))
        mech_row.addWidget(self.gripper_big_btn)
        mech_row.addWidget(self.gripper_small_btn)
        servo_layout.addLayout(mech_row)

        self.gripper_status_label = QLabel("爪子开度：未知（等待动作反馈）")
        self.gripper_status_label.setWordWrap(True)
        self.gripper_status_label.setStyleSheet("color:#60798B; font-size:10px;")
        servo_layout.addWidget(self.gripper_status_label)

        self.servo_status_label = QLabel("舵机状态: 摄像头[空闲/待标定] | 爪子通过动作7/14控制")
        self.servo_status_label.setStyleSheet("color: #60798B;")
        servo_layout.addWidget(self.servo_status_label)

        manual_layout.addWidget(servo_box)

        # 0x14 里程计归零
        bottom_row = QHBoxLayout()
        self.reset_odom_btn = QPushButton("0x14 里程计归零 (RESET_ODOM)")
        self.reset_odom_btn.setStyleSheet(
            "background-color: #4F46E5; color: white; font-weight: bold; height: 34px; border-radius: 6px;"
        )
        self.reset_odom_btn.clicked.connect(self._send_reset_odom)
        bottom_row.addWidget(self.reset_odom_btn)
        manual_layout.addLayout(bottom_row)

        manual_layout.addStretch()

        for label in manual_widget.findChildren(QLabel):
            label.setWordWrap(True)
        for button in manual_widget.findChildren(QPushButton):
            button.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        for group in manual_widget.findChildren(QGroupBox):
            group.setToolTip(group.title())
            group.setTitle(group.title().split(" (")[0])

        self.tabs.addTab(manual_widget, "底盘电控")

        extra = QWidget()
        extra_layout = QVBoxLayout(extra)
        extra_layout.setContentsMargins(8, 8, 8, 8)
        extra_layout.setSpacing(8)
        clear_box = QGroupBox('清障动作')
        clear_layout = QVBoxLayout(clear_box)
        clear_hint = QLabel('按 v0.6 发送参数 0，电控执行固定清障动作。')
        clear_hint.setWordWrap(True)
        clear_layout.addWidget(clear_hint)
        self.state_debugger._add_packed_button(clear_layout, 1, '执行清障（动作 1）')
        extra_layout.addWidget(clear_box)
        claw_box = QGroupBox('爪子姿态')
        claw_layout = QVBoxLayout(claw_box)
        claw_hint = QLabel('大张爪和小张爪开度开关位于“底盘电控”页；这里保留合爪动作。')
        claw_hint.setWordWrap(True)
        claw_layout.addWidget(claw_hint)
        self.state_debugger._add_packed_button(claw_layout, 8, '爪子合拢（动作 8）')
        extra_layout.addWidget(claw_box)
        move_box = QGroupBox('定距平移（0x17）')
        move_layout = QGridLayout(move_box)
        self.move_distance_spin = QSpinBox()
        self.move_distance_spin.setRange(1, 10000)
        self.move_distance_spin.setValue(300)
        self.move_distance_spin.setSuffix(' mm')
        self.move_direction_spin = QDoubleSpinBox()
        self.move_direction_spin.setRange(-180.0, 180.0)
        self.move_direction_spin.setDecimals(1)
        self.move_direction_spin.setSuffix('°')
        self.move_speed_spin = QSpinBox()
        self.move_speed_spin.setRange(1, 65535)
        self.move_speed_spin.setValue(150)
        self.move_speed_spin.setSuffix(' mm/s')
        move_layout.addWidget(QLabel('距离'), 0, 0)
        move_layout.addWidget(self.move_distance_spin, 0, 1)
        move_layout.addWidget(QLabel('方向'), 1, 0)
        move_layout.addWidget(self.move_direction_spin, 1, 1)
        move_layout.addWidget(QLabel('速度'), 2, 0)
        move_layout.addWidget(self.move_speed_spin, 2, 1)
        move_hint = QLabel('相对车头：0° 前进，+90° 右移，−90° 左移，±180° 后退。')
        move_hint.setWordWrap(True)
        move_layout.addWidget(move_hint, 3, 0, 1, 2)
        move_button = QPushButton('发送定距平移')
        move_button.clicked.connect(lambda: self.state_debugger.request_move_distance(
            self.move_distance_spin.value(), round(self.move_direction_spin.value()*10), self.move_speed_spin.value()))
        move_layout.addWidget(move_button, 4, 0, 1, 2)
        extra_layout.addWidget(move_box)
        extra_layout.addWidget(QLabel('动作反馈'))
        self.extra_status = QLabel('等待底盘连接及动作状态')
        self.extra_status.setWordWrap(True)
        extra_layout.addWidget(self.extra_status)
        extra_layout.addStretch()
        self.extra_status_timer = QTimer(self)
        self.extra_status_timer.timeout.connect(lambda: self.extra_status.setText(self.state_debugger.status_line.text()))
        self.extra_status_timer.start(150)
        self.tabs.addTab(extra, '额外动作')

        layout.addWidget(self.tabs, 1)

    def _setup_signals(self) -> None:
        self.comm.connected.connect(self._on_comm_connected)
        self.comm.motion_state_received.connect(self._on_motion_state)
        self.comm.servo_state_received.connect(self._on_servo_state)
        self.comm.action_state_received.connect(self._on_gripper_action_state)

    def _request_gripper_pose(self, action_id: int) -> None:
        previous_pending = self.state_debugger._packed_pending
        self.state_debugger._request_packed_action(action_id)
        pending = self.state_debugger._packed_pending
        if pending and pending != previous_pending and pending[1] == action_id:
            self._gripper_pending = pending
            self.gripper_status_label.setText(
                f"已发送{'大张爪' if action_id == ACTION_GRIPPER_OPEN_BIG else '小张爪'}，等待电控反馈")
            return
        self._set_gripper_switch(self._gripper_confirmed_action)
        self.gripper_status_label.setText(self.state_debugger.status_line.text())

    def _set_gripper_switch(self, action_id: int | None) -> None:
        self.gripper_switch_group.setExclusive(False)
        self.gripper_big_btn.setChecked(action_id == ACTION_GRIPPER_OPEN_BIG)
        self.gripper_small_btn.setChecked(action_id == ACTION_GRIPPER_OPEN_SMALL)
        self.gripper_switch_group.setExclusive(True)

    def _on_gripper_action_state(self, data: dict) -> None:
        action_id = data.get("action_id")
        if action_id not in (ACTION_GRIPPER_OPEN_BIG, ACTION_GRIPPER_OPEN_SMALL):
            return
        seq = data.get("command_seq")
        status = data.get("status")
        pending = (seq, action_id)
        name = "大张爪" if action_id == ACTION_GRIPPER_OPEN_BIG else "小张爪"
        if status == 1:
            self._gripper_pending = pending
            self._set_gripper_switch(action_id)
            self.gripper_status_label.setText(f"{name}动作执行中")
        elif status == 5:
            self._gripper_pending = pending
            self.gripper_status_label.setText(f"{name}请求已排队，等待底盘控制权释放")
        elif status == 2:
            self._gripper_pending = None
            self._gripper_confirmed_action = action_id
            self._set_gripper_switch(action_id)
            self.gripper_status_label.setText(f"爪子开度：{name}（收到完成回执）")
        elif status in (3, 4):
            if getattr(self, "_gripper_pending", None) == pending:
                self._gripper_pending = None
                self._set_gripper_switch(getattr(self, "_gripper_confirmed_action", None))
                self.gripper_status_label.setText(
                    f"{name}未完成：{data.get('reason_text', data.get('status_text', '电控反馈失败'))}")

    def _setup_velocity_timer(self) -> None:
        # ~33 Hz (30ms) periodic velocity sender for ultra-smooth driving
        self.vel_timer = QTimer(self)
        self.vel_timer.timeout.connect(self._velocity_tick)
        self.vel_timer.start(30)

    def _bind_hold_btn(self, btn: QPushButton, direction: str) -> None:
        btn.pressed.connect(lambda: self._on_btn_pressed(direction))
        btn.released.connect(lambda: self._on_btn_released(direction))

    def _on_btn_pressed(self, direction: str) -> None:
        if self.state_debugger.action_timer.isActive():
            self.state_debugger.stop_all_actions()
            self.state_debugger.status_line.setText("已请求停止原动作；按住方向键持续发送本次速度")
        self._key_pressed_directions.add(direction)
        self._velocity_tick()

    def _on_btn_released(self, direction: str) -> None:
        if direction not in self._key_pressed_directions:
            return
        self._key_pressed_directions.discard(direction)
        if not self._key_pressed_directions:
            self.trigger_stop()
        else:
            self._velocity_tick()

    def _toggle_connection(self) -> None:
        if self.comm.connection_requested:
            self.comm.disconnect_comm()
        else:
            ip = self.ip_input.text().strip()
            port = self.port_input.value()
            if hasattr(self, "state_debugger") and self.state_debugger is not None:
                self.state_debugger.vision_host = ip
            self.comm.connect_tcp(ip, port)

    def _on_comm_connected(self, ok: bool, msg: str) -> None:
        if ok:
            self.connect_btn.setText("断开连接")
            self.connect_btn.setStyleSheet(
                "background-color: #DC2626; color: white; font-weight: bold; border-radius: 6px; padding: 6px 12px;"
            )
        else:
            self._camera_pending_seq = None
            self._last_motion_failure = None
            self.connect_btn.setText("取消连接" if self.comm.connection_requested else "连接 RDK")
            self.connect_btn.setStyleSheet(
                "background-color: #236A85; color: white; font-weight: bold; border-radius: 6px; padding: 6px 12px;"
            )

    def _velocity_tick(self) -> None:
        if not self.comm.is_connected or not self._key_pressed_directions:
            return

        forward_spd = self.forward_speed_spin.value()
        lateral_spd = self.lateral_speed_spin.value()
        # 0.1 deg/s
        ang_spd = self.angular_speed_spin.value() * 10

        vx_dir = 0
        if "F" in self._key_pressed_directions:
            vx_dir += 1
        if "B" in self._key_pressed_directions:
            vx_dir -= 1

        vy_dir = 0
        if "R" in self._key_pressed_directions:
            vy_dir += 1
        if "L" in self._key_pressed_directions:
            vy_dir -= 1

        # Also support diagonal D-pad button clicks
        if "FL" in self._key_pressed_directions:
            vx_dir += 1
            vy_dir -= 1
        if "FR" in self._key_pressed_directions:
            vx_dir += 1
            vy_dir += 1
        if "BL" in self._key_pressed_directions:
            vx_dir -= 1
            vy_dir -= 1
        if "BR" in self._key_pressed_directions:
            vx_dir -= 1
            vy_dir += 1

        vx_dir = max(-1, min(1, vx_dir))
        vy_dir = max(-1, min(1, vy_dir))

        wz = 0
        if "CCW" in self._key_pressed_directions:
            wz -= ang_spd
        if "CW" in self._key_pressed_directions:
            wz += ang_spd

        # The diagonal setting is the magnitude of the two-axis velocity.
        if vx_dir and vy_dir:
            diagonal_component = round(self.diagonal_speed_spin.value() / math.sqrt(2.0))
            vx = int(vx_dir * diagonal_component)
            vy = int(vy_dir * diagonal_component)
        elif vx_dir:
            vx = int(vx_dir * forward_spd)
            vy = 0
        else:
            vx = 0
            vy = int(vy_dir * lateral_spd)

        # Direction text for UI display
        dir_name = ""
        if vx > 0 and vy < 0:
            dir_name = "左前 ↖"
        elif vx > 0 and vy > 0:
            dir_name = "右前 ↗"
        elif vx < 0 and vy < 0:
            dir_name = "左后 ↙"
        elif vx < 0 and vy > 0:
            dir_name = "右后 ↘"
        elif vx > 0:
            dir_name = "前进 ↑"
        elif vx < 0:
            dir_name = "后退 ↓"
        elif vy < 0:
            dir_name = "左移 ←"
        elif vy > 0:
            dir_name = "右移 →"

        if wz < 0:
            dir_name += " + 逆时针旋转 ↺"
        elif wz > 0:
            dir_name += " + 顺时针旋转 ↻"

        if not dir_name and wz == 0:
            dir_name = "静止"

        self.vel_status_label.setText(
            f"当前速度: {dir_name} (vx: {vx:+d} mm/s, vy: {vy:+d} mm/s, wz: {wz:+d})"
        )

        seq = self.comm.get_next_seq()
        raw = velocity_frame(seq, vx, vy, wz)
        self.comm.send_frame(raw)

    def trigger_stop(self) -> None:
        self._key_pressed_directions.clear()
        self._camera_pending_seq = None
        self.vel_status_label.setText("当前速度: 静止 (已触发刹车制动 STOP)")
        if self.state_debugger.current_state_id == 8:
            self.state_debugger.stop_all_actions()
            return
        if hasattr(self, "state_debugger") and self.state_debugger is not None:
            # The control panel sends the single STOP frame below; only clear
            # local automation here to avoid stop_all_actions sending another.
            self.state_debugger.stop_all_actions(send_stop=False)
        seq = self.comm.get_next_seq()
        raw = stop_frame(seq)
        self.state_debugger._flow_stop_ack_deadlines.pop(seq, None)
        self.comm.send_frame(raw)

    def _send_servo(self, servo_id: int, angle_ddeg: int, quiet: bool = False):
        if servo_id != 1 and self.state_debugger.packed_action_busy():
            self.servo_status_label.setText('打包动作执行中，舵机命令未发送')
            return None
        # 安全保护门控：电控端爪子/推料机构尚未标定，为防止舵机堵转烧毁，严禁发送机构动作指令
        if servo_id == 2:
            self.servo_status_label.setText("舵机状态: 爪子/推料未标定，已强制拦截不发（防烧保护生效）")
            self.servo_status_label.setStyleSheet("color: #DC2626; font-weight: bold;")
            return None

        seq = self.comm.get_next_seq()
        try:
            raw = servo_frame(seq, servo_id, angle_ddeg)
        except ValueError as exc:
            if not quiet:
                self.servo_status_label.setText(f"舵机命令未发送：{exc}")
            return None
        sent = self.comm.send_frame(raw)
        if sent:
            self._camera_pending_seq = seq
            if servo_id == 1:
                self.state_debugger.note_camera_target(angle_ddeg)
        if not quiet:
            self.servo_status_label.setText("相机目标已发送，等待电控反馈" if sent else "舵机命令未发送：连接不可用")
        return seq if sent else None

    def _send_reset_odom(self) -> None:
        if self.state_debugger.packed_action_busy():
            self.motion_status_label.setText('打包动作执行中，归零命令未发送')
            return
        seq = self.comm.get_next_seq()
        self._pending_reset_seq = seq
        if self.comm.send_frame(reset_odom_frame(seq)):
            self.motion_status_label.setText("归零命令已发送，等待底盘反馈")
            QTimer.singleShot(2000, lambda: self._expire_reset_feedback(seq))
        else:
            self._pending_reset_seq = None
            self.motion_status_label.setText("归零命令未发送：连接不可用")

    def _expire_reset_feedback(self, seq: int) -> None:
        if getattr(self, "_pending_reset_seq", None) == seq:
            self._pending_reset_seq = None
            self.motion_status_label.setText("归零反馈超时，地图未重置；请检查底盘状态")

    def _on_motion_state(self, data: dict) -> None:
        state_text = data.get("state_text", "")
        reason_text = data.get("reason_text", "")
        state = data.get("state", 0)
        reason = data.get("reason", 0)
        if (getattr(self, "_pending_reset_seq", None) is not None
                and data.get("command_seq") == self._pending_reset_seq):
            self._pending_reset_seq = None
            if state == 0 and data.get("reason", 0) == 0:
                if hasattr(self.parent_window, "map_widget"):
                    self.parent_window.map_widget.reset_anchor()
                    self.parent_window.map_widget.clear_trajectory()
                if hasattr(self.parent_window, "_log_text"):
                    self.parent_window._log_text("里程计归零收到成功状态，地图原点与轨迹已重置")
        # Preserve raw FAILED versus STOPPED. reason=STOP alone does not
        # identify who issued it or establish that a new STOP was received.
        if reason == 1:
            reason_text = "STOP（停止/取消原因）"
        if state == 5:
            self._last_motion_failure = (data.get('command_seq'), data.get('reason'), reason_text)
        elif state in (1, 2, 3):
            self._last_motion_failure = None
        color = "#10B981" if state == 3 else ("#236A85" if state in (1, 2) else "#60798B")
        if state == 5:
            color = "#DC2626"
        message = f"底盘状态: {state_text} (原因: {reason_text}，SEQ={data.get('command_seq')})"
        failure = getattr(self, '_last_motion_failure', None)
        if failure is not None and state != 5:
            message += f" | 最近失败: {failure[2]} (SEQ={failure[0]})"
        self.motion_status_label.setText(message)
        self.motion_status_label.setStyleSheet(f"color: {color}; font-weight: bold;")

    def _on_servo_state(self, data: dict) -> None:
        s_id = data.get("servo_id", 1)
        if s_id != 1:
            return
        name = "摄像头" if s_id == 1 else "机构"
        st = data.get("state_text", "")
        seq = data.get('command_seq')
        current_target = getattr(self.state_debugger, '_camera_target_ddeg', None)
        angle_for_seq = getattr(self.state_debugger, '_camera_command_angle_by_seq', {}).get(seq)
        if current_target is not None and angle_for_seq != current_target:
            return
        if self._camera_pending_seq is not None:
            if seq != self._camera_pending_seq and angle_for_seq != current_target:
                return
            state = data.get('state')
            if state in (2, 3) and seq == self._camera_pending_seq:
                self._camera_pending_seq = None
                if state == 3:
                    self.servo_status_label.setText('相机动作被电控拒绝或失败；请检查固件是否支持新协议')
                    return
        self.servo_status_label.setText(f"舵机状态: {name} -> {st}")

    # Keyboard navigation handling methods (called by global event filter and local events)
    def handle_key_press(self, event: QKeyEvent) -> bool:
        if event.isAutoRepeat():
            return False

        key = event.key()
        if self.state_debugger.action_timer.isActive() and key in (
            Qt.Key_W, Qt.Key_A, Qt.Key_S, Qt.Key_D, Qt.Key_Q, Qt.Key_E,
            Qt.Key_Up, Qt.Key_Down, Qt.Key_Left, Qt.Key_Right,
            Qt.Key_1, Qt.Key_2, Qt.Key_3, Qt.Key_4, Qt.Key_6, Qt.Key_7, Qt.Key_8, Qt.Key_9,
        ):
            self.state_debugger.stop_all_actions()
            self.state_debugger.status_line.setText("手动操作已中止自动流程；请松开后重新操作")
            return True
        if key in (Qt.Key_Space, Qt.Key_5):
            self.trigger_stop()
            return True
        if self.state_debugger.packed_action_busy():
            return True

        handled = True
        if key in (Qt.Key_W, Qt.Key_Up, Qt.Key_8):
            self._key_pressed_directions.add("F")
        elif key in (Qt.Key_S, Qt.Key_Down, Qt.Key_2):
            self._key_pressed_directions.add("B")
        elif key in (Qt.Key_A, Qt.Key_Left, Qt.Key_4):
            self._key_pressed_directions.add("L")
        elif key in (Qt.Key_D, Qt.Key_Right, Qt.Key_6):
            self._key_pressed_directions.add("R")
        elif key == Qt.Key_7:
            self._key_pressed_directions.add("FL")
        elif key == Qt.Key_9:
            self._key_pressed_directions.add("FR")
        elif key == Qt.Key_1:
            self._key_pressed_directions.add("BL")
        elif key == Qt.Key_3:
            self._key_pressed_directions.add("BR")
        elif key == Qt.Key_Q:
            self._key_pressed_directions.add("CCW")
        elif key == Qt.Key_E:
            self._key_pressed_directions.add("CW")
        else:
            handled = False

        if handled:
            self._velocity_tick()
            return True
        return False

    def handle_key_release(self, event: QKeyEvent) -> bool:
        if event.isAutoRepeat():
            return False

        key = event.key()
        if key in (Qt.Key_Space, Qt.Key_5):
            return True
        if self.state_debugger.packed_action_busy() and not self._key_pressed_directions:
            return True

        handled = True
        if key in (Qt.Key_W, Qt.Key_Up, Qt.Key_8):
            self._key_pressed_directions.discard("F")
        elif key in (Qt.Key_S, Qt.Key_Down, Qt.Key_2):
            self._key_pressed_directions.discard("B")
        elif key in (Qt.Key_A, Qt.Key_Left, Qt.Key_4):
            self._key_pressed_directions.discard("L")
        elif key in (Qt.Key_D, Qt.Key_Right, Qt.Key_6):
            self._key_pressed_directions.discard("R")
        elif key == Qt.Key_7:
            self._key_pressed_directions.discard("FL")
        elif key == Qt.Key_9:
            self._key_pressed_directions.discard("FR")
        elif key == Qt.Key_1:
            self._key_pressed_directions.discard("BL")
        elif key == Qt.Key_3:
            self._key_pressed_directions.discard("BR")
        elif key == Qt.Key_Q:
            self._key_pressed_directions.discard("CCW")
        elif key == Qt.Key_E:
            self._key_pressed_directions.discard("CW")
        else:
            handled = False

        if handled:
            if not self._key_pressed_directions:
                self.trigger_stop()
            else:
                self._velocity_tick()
            return True
        return False

    def keyPressEvent(self, event: QKeyEvent) -> None:  # noqa: N802
        if event.key() != Qt.Key_Space and self.parent_window._is_editing_widget(self.window().focusWidget()):
            event.accept()
            return
        if not self.handle_key_press(event):
            super().keyPressEvent(event)

    def keyReleaseEvent(self, event: QKeyEvent) -> None:  # noqa: N802
        if event.key() != Qt.Key_Space and self.parent_window._is_editing_widget(self.window().focusWidget()):
            event.accept()
            return
        if not self.handle_key_release(event):
            super().keyReleaseEvent(event)
