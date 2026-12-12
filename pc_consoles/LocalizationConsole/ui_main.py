"""Main Window for Localization & Control Console (Classic Light/White Theme)."""

from __future__ import annotations

import math
import time
from pathlib import Path

from PySide6.QtCore import QEvent, QTimer, Qt
from PySide6.QtGui import QFont, QIcon, QKeyEvent
from PySide6.QtWidgets import (
    QAbstractButton,
    QAbstractSpinBox,
    QAbstractSlider,
    QApplication,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QPlainTextEdit,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from comm_client import CommClient
from control_panel import ControlPanel
from map_widget import FIELD_SIZE_MM, START_ZONES, MapWidget
from protocol_v02 import relocalize_frame


class MainWindow(QMainWindow):
    """Integrated Localization & Control Station for RDK X5 - STM32."""

    def __init__(self):
        super().__init__()
        self.setWindowTitle("RDK–STM32 小车定位与控制台 (v0.6 联调)")
        self.resize(1440, 920)
        self.setMinimumSize(400, 300)

        icon_path = Path(__file__).parent / "app_icon.ico"
        if icon_path.exists():
            self.setWindowIcon(QIcon(str(icon_path)))

        # Core components
        self.comm = CommClient()
        self._ui_last_motion_feedback: tuple[float, dict] | None = None
        self._manual_relocalize_pending: dict | None = None
        self._manual_relocalize_timer = QTimer(self)
        self._manual_relocalize_timer.setSingleShot(True)
        self._manual_relocalize_timer.setInterval(2000)
        self._manual_relocalize_timer.timeout.connect(self._on_manual_relocalize_timeout)
        self._pose_auto_sync_timer = QTimer(self)
        self._pose_auto_sync_timer.setSingleShot(True)
        self._pose_auto_sync_timer.setInterval(500)
        self._pose_auto_sync_timer.timeout.connect(
            lambda: self._on_sync_pose_clicked(automatic=True)
        )

        self._setup_ui()
        self._setup_signals()

        # Install global key event filter so WASD and Space work anywhere in the window
        app = QApplication.instance()
        if app:
            app.installEventFilter(self)

    def _setup_ui(self) -> None:
        central = QWidget(self)
        central.setStyleSheet(
            """
            QWidget {
                background-color: #EDF3F7;
                color: #1F3446;
                font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Microsoft YaHei", sans-serif;
            }
            """
        )
        self.setCentralWidget(central)
        main_layout = QVBoxLayout(central)
        main_layout.setContentsMargins(14, 12, 14, 12)
        main_layout.setSpacing(10)

        # ================= 1. 顶部状态栏 =================
        top_widget = QWidget()
        top_bar = QHBoxLayout(top_widget)
        top_bar.setContentsMargins(0, 0, 0, 0)
        top_bar.setSpacing(12)

        app_title = QLabel("RDK–STM32 定位与控制台")
        app_title.setStyleSheet("font-size: 20px; font-weight: bold; color: #1F3446;")
        top_bar.addWidget(app_title)

        tag = QLabel("工创智能救援赛道 (3m×3m) · 轮式里程计闭环")
        tag.setStyleSheet("color: #60798B; font-size: 13px; margin-right: 15px;")
        top_bar.addWidget(tag)

        top_bar.addStretch()

        # Telemetry Display Pills
        self.status_pill = QLabel("未连接")
        self.status_pill.setStyleSheet(
            "background-color: #FDE8E8; color: #9B1C1C; border: 1px solid #F8B4B4; "
            "padding: 5px 12px; border-radius: 12px; font-weight: bold; font-size: 11px;"
        )
        top_bar.addWidget(self.status_pill)

        self.hz_label = QLabel("接收: 0.0 Hz")
        self.hz_label.setStyleSheet(
            "background-color: #FFFFFF; color: #236A85; border: 1px solid #D2DFE8; "
            "padding: 4px 10px; border-radius: 6px; font-family: Consolas, monospace; font-size: 12px; font-weight: 600;"
        )
        top_bar.addWidget(self.hz_label)

        self.local_pose_label = QLabel("局部: X: +0 | Y: +0 | +0.0°")
        self.local_pose_label.setStyleSheet(
            "background-color: #FFFFFF; color: #1F3446; border: 1px solid #D2DFE8; "
            "padding: 4px 10px; border-radius: 6px; font-family: Consolas, monospace; font-size: 12px; font-weight: 600;"
        )
        top_bar.addWidget(self.local_pose_label)

        self.map_pose_label = QLabel("全场: X: 150 | Y: 2850 | 0.0°")
        self.map_pose_label.setStyleSheet(
            "background-color: #FFFFFF; color: #0A5D40; border: 1px solid #A6E0B8; "
            "padding: 4px 10px; border-radius: 6px; font-family: Consolas, monospace; font-size: 12px; font-weight: bold;"
        )
        top_bar.addWidget(self.map_pose_label)

        top_scroll = QScrollArea()
        top_scroll.setWidgetResizable(True)
        top_scroll.setFrameShape(QFrame.NoFrame)
        top_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        top_scroll.setWidget(top_widget)
        top_scroll.setFixedHeight(top_widget.sizeHint().height() + 18)
        main_layout.addWidget(top_scroll)

        # ================= 2. 主体分割视图 (左侧地图卡片 + 出发区控制，右侧控制卡片) =================
        splitter = QSplitter(Qt.Horizontal)
        splitter.setStyleSheet(
            """
            QSplitter::handle {
                background-color: #D2DFE8;
                width: 4px;
            }
            """
        )

        # Left Container: Start Zone / Heading Card + Map Frame (LocalizationMonitor Layout)
        left_container = QWidget()
        left_layout = QVBoxLayout(left_container)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(8)

        # 2.1 Top Start Zone & Heading Selection Bar
        zone_card = QFrame()
        zone_card.setStyleSheet(
            """
            QFrame {
                background-color: #FFFFFF;
                border: 1px solid #D2DFE8;
                border-radius: 8px;
            }
            """
        )
        zc_layout = QVBoxLayout(zone_card)
        zc_layout.setContentsMargins(10, 8, 10, 8)
        zc_layout.setSpacing(6)

        # Row 1: Zone Radios + Heading Radios + Actions
        row1 = QHBoxLayout()
        row1.setSpacing(8)

        zone_title = QLabel("出发区:")
        zone_title.setStyleSheet("font-weight: bold; color: #60798B; font-size: 12px;")
        row1.addWidget(zone_title)

        self.zone_group = QButtonGroup(self)
        self.zone_radios: dict[int, QRadioButton] = {}
        zone_definitions = [
            (1, "1"),
            (2, "2"),
            (3, "3"),
            (4, "4"),
            (5, "中心点"),
        ]
        for zid, text in zone_definitions:
            rb = QRadioButton(text)
            rb.setCursor(Qt.PointingHandCursor)
            rb.setStyleSheet(
                """
                QRadioButton {
                    color: #1F3446;
                    font-size: 12px;
                    font-weight: 600;
                    padding: 2px 5px;
                }
                QRadioButton::indicator:checked {
                    background-color: #236A85;
                    border: 2px solid #FFFFFF;
                }
                """
            )
            if zid == 1:
                rb.setChecked(True)
            self.zone_group.addButton(rb, zid)
            self.zone_radios[zid] = rb
            row1.addWidget(rb)

        self.zone_group.buttonClicked.connect(self._on_zone_button_clicked)

        # Separator line
        sep1 = QFrame()
        sep1.setFrameShape(QFrame.VLine)
        sep1.setStyleSheet("color: #D2DFE8;")
        row1.addWidget(sep1)

        heading_title = QLabel("初始车头:")
        heading_title.setStyleSheet("font-weight: bold; color: #60798B; font-size: 12px;")
        row1.addWidget(heading_title)

        self.heading_group = QButtonGroup(self)
        self.heading_radios: dict[int, QRadioButton] = {}
        heading_definitions = [
            (0, "→ 0°", "0°，向右/东 (+X)"),
            (90, "↑ 90°", "90°，向上/北 (+Y)"),
            (180, "← 180°", "180°，向左/西 (-X)"),
            (270, "↓ 270°", "270°，向下/南 (-Y)"),
        ]
        for deg, text, tip in heading_definitions:
            rb = QRadioButton(text)
            rb.setToolTip(tip)
            rb.setCursor(Qt.PointingHandCursor)
            rb.setStyleSheet(
                """
                QRadioButton {
                    color: #1F3446;
                    font-size: 12px;
                    font-weight: 600;
                    padding: 2px 5px;
                }
                QRadioButton::indicator:checked {
                    background-color: #236A85;
                    border: 2px solid #FFFFFF;
                }
                """
            )
            if deg == 0:
                rb.setChecked(True)
            self.heading_group.addButton(rb, deg)
            self.heading_radios[deg] = rb
            row1.addWidget(rb)

        self.heading_group.buttonClicked.connect(self._on_heading_button_clicked)

        # Spinbox for fine-tuning angle
        self.heading_spin = QSpinBox()
        self.heading_spin.setRange(0, 359)
        self.heading_spin.setValue(0)
        self.heading_spin.setSuffix("°")
        self.heading_spin.setFixedWidth(56)
        self.heading_spin.setStyleSheet(
            "background-color: #FFFFFF; border: 1px solid #D2DFE8; border-radius: 4px; padding: 2px 4px; font-size: 11px;"
        )
        self.heading_spin.valueChanged.connect(self._on_heading_spin_changed)
        row1.addWidget(self.heading_spin)

        # Apply the selected field pose to STM32 through the existing 0x18 command.
        self.sync_pose_btn = QPushButton("同步车端")
        self.sync_pose_btn.setToolTip(
            "出发区/航向停止变化 0.5 秒后，若底盘空闲会自动通过 0x18 同步；也可点此立即同步。"
            "只更新场地位姿，不会让车身转向。"
        )
        self.sync_pose_btn.setStyleSheet(
            "background-color: #EAF4FF; border: 1px solid #93C5FD; border-radius: 4px; "
            "color: #1D4ED8; font-size: 11px; font-weight: bold; padding: 3px 8px;"
        )
        self.sync_pose_btn.clicked.connect(self._on_sync_pose_clicked)
        row1.addWidget(self.sync_pose_btn)

        # Separator line
        sep2 = QFrame()
        sep2.setFrameShape(QFrame.VLine)
        sep2.setStyleSheet("color: #D2DFE8;")
        row1.addWidget(sep2)

        # Trajectory display toggle
        self.show_traj_cb = QCheckBox("显示轨迹")
        self.show_traj_cb.setChecked(True)
        self.show_traj_cb.setStyleSheet("color: #1F3446; font-size: 11px; font-weight: 500;")
        self.show_traj_cb.toggled.connect(self._on_toggle_show_trajectory)
        row1.addWidget(self.show_traj_cb)

        # Re-anchor button
        self.reanchor_btn = QPushButton("对齐起点")
        self.reanchor_btn.setToolTip("只在本机重新锚定地图，不向 STM32 发送位置或航向命令")
        self.reanchor_btn.setStyleSheet(
            """
            QPushButton {
                background-color: #F0FDF4;
                border: 1px solid #86EFAC;
                border-radius: 4px;
                color: #166534;
                font-size: 11px;
                font-weight: bold;
                padding: 3px 8px;
            }
            QPushButton:hover {
                background-color: #DCFCE7;
            }
            """
        )
        self.reanchor_btn.clicked.connect(self._on_reanchor_clicked)
        row1.addWidget(self.reanchor_btn)

        # Clear trajectory button
        self.clear_traj_btn = QPushButton("清轨迹")
        self.clear_traj_btn.setStyleSheet(
            """
            QPushButton {
                background-color: #F8FAFC;
                border: 1px solid #C6D6E1;
                border-radius: 4px;
                color: #475569;
                font-size: 11px;
                padding: 3px 8px;
            }
            QPushButton:hover {
                background-color: #E2E8F0;
            }
            """
        )
        self.clear_traj_btn.clicked.connect(self._on_clear_trajectory_clicked)
        row1.addWidget(self.clear_traj_btn)

        row1.addStretch()
        zc_layout.addLayout(row1)

        # Row 2: Sub status info
        row2 = QHBoxLayout()
        self.anchor_status_label = QLabel("初始位姿：等待首帧并锚定至 1号区 · → 0°")
        self.anchor_status_label.setStyleSheet("color: #60798B; font-size: 11px;")
        row2.addWidget(self.anchor_status_label)

        self.pose_sync_status_label = QLabel("车端位姿：尚未同步")
        self.pose_sync_status_label.setStyleSheet("color: #60798B; font-size: 11px; font-weight: 600;")
        self.pose_sync_status_label.setToolTip(
            "车端位姿只有在发送 0x18 并收到匹配的 0x85 成功回执后才算同步。"
        )
        row2.addWidget(self.pose_sync_status_label)

        row2.addStretch()

        self.traj_info_label = QLabel("轨迹点: 0")
        self.traj_info_label.setStyleSheet("color: #60798B; font-size: 11px; font-family: Consolas, monospace;")
        row2.addWidget(self.traj_info_label)

        zc_layout.addLayout(row2)
        zone_scroll = QScrollArea()
        zone_scroll.setWidgetResizable(True)
        zone_scroll.setFrameShape(QFrame.NoFrame)
        zone_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        zone_scroll.setWidget(zone_card)
        zone_scroll.setFixedHeight(zone_card.sizeHint().height() + 18)
        left_layout.addWidget(zone_scroll)

        # 2.2 Map Card Frame
        map_frame = QFrame()
        map_frame.setStyleSheet(
            """
            QFrame {
                background-color: #FFFFFF;
                border: 1px solid #D2DFE8;
                border-radius: 10px;
            }
            """
        )
        map_layout = QVBoxLayout(map_frame)
        map_layout.setContentsMargins(6, 6, 6, 6)
        self.map_widget = MapWidget(map_frame)
        map_layout.addWidget(self.map_widget)
        left_layout.addWidget(map_frame, 1)

        splitter.addWidget(left_container)

        # Right: Control Panel
        self.ctrl_panel = ControlPanel(self.comm, self)
        self.ctrl_panel.clear_traj_btn.clicked.connect(self._on_clear_trajectory_clicked)
        self.ctrl_panel.zone_combo.currentIndexChanged.connect(self._on_zone_changed)
        control_scroll = QScrollArea()
        control_scroll.setWidgetResizable(True)
        control_scroll.setFrameShape(QFrame.NoFrame)
        control_scroll.setMinimumWidth(160)
        control_scroll.setWidget(self.ctrl_panel)
        splitter.addWidget(control_scroll)

        # Reserve space for the control panel and allow user adjustment.
        splitter.setChildrenCollapsible(False)
        splitter.setStretchFactor(0, 55)
        splitter.setStretchFactor(1, 45)
        splitter.setSizes([770, 630])
        main_layout.addWidget(splitter, 1)

        # ================= 3. 底部报文日志与快捷状态 =================
        log_frame = QFrame()
        log_frame.setStyleSheet(
            """
            QFrame {
                background-color: #FFFFFF;
                border: 1px solid #D2DFE8;
                border-radius: 8px;
            }
            """
        )
        log_layout = QVBoxLayout(log_frame)
        log_layout.setContentsMargins(10, 6, 10, 6)
        log_layout.setSpacing(6)

        log_hdr = QHBoxLayout()
        log_title = QLabel("HEX 通信报文监视器")
        log_title.setStyleSheet("color: #1F3446; font-size: 12px; font-weight: bold;")
        log_hdr.addWidget(log_title)

        self.log_count_label = QLabel("RX 0.0 帧/秒 | TX 0.0 帧/秒 | ODOM 0.0 Hz")
        self.log_count_label.setMinimumWidth(300)
        self.log_count_label.setSizePolicy(QSizePolicy.Minimum, QSizePolicy.Preferred)
        self.log_count_label.setToolTip("RX/TX 为通信帧总频率；ODOM 为 0x80 里程计帧频率，属于 RX 的子集。")
        self.log_count_label.setStyleSheet(
            "background-color: #EEF6FA; border: 1px solid #C8DCE7; border-radius: 4px; "
            "padding: 3px 8px; color: #1F6379; font-size: 11px; font-weight: bold;"
        )
        log_hdr.addWidget(self.log_count_label)

        log_hdr.addStretch()

        clear_log_btn = QPushButton("清空日志")
        clear_log_btn.setFixedHeight(24)
        clear_log_btn.setStyleSheet(
            """
            QPushButton {
                background-color: #F4F8FB;
                border: 1px solid #D2DFE8;
                border-radius: 4px;
                color: #1F3446;
                font-size: 11px;
                padding: 2px 10px;
            }
            QPushButton:hover {
                background-color: #E2E8F0;
            }
            """
        )
        clear_log_btn.clicked.connect(self._clear_logs)
        log_hdr.addWidget(clear_log_btn)

        log_layout.addLayout(log_hdr)

        self.log_edit = QPlainTextEdit()
        self.log_edit.setReadOnly(True)
        self.log_edit.setMaximumHeight(90)
        self.log_edit.setStyleSheet(
            """
            QPlainTextEdit {
                background-color: #101927;
                color: #D7E0EA;
                font-family: Consolas, monospace;
                font-size: 11px;
                border: 1px solid #D2DFE8;
                border-radius: 6px;
                padding: 4px;
            }
            """
        )
        self.tx_log_edit = QPlainTextEdit()
        self.tx_log_edit.setReadOnly(True)
        self.tx_log_edit.setMaximumHeight(90)
        self.tx_log_edit.setStyleSheet(self.log_edit.styleSheet())
        self.rx_log_box = QWidget()
        rx_layout = QVBoxLayout(self.rx_log_box)
        rx_layout.setContentsMargins(0, 0, 0, 0)
        rx_layout.addWidget(QLabel('RX 接收（状态变化）'))
        rx_layout.addWidget(self.log_edit)
        self.tx_log_box = QWidget()
        tx_layout = QVBoxLayout(self.tx_log_box)
        tx_layout.setContentsMargins(0, 0, 0, 0)
        tx_layout.addWidget(QLabel('TX 发送（命令变化）'))
        tx_layout.addWidget(self.tx_log_edit)
        log_columns = QHBoxLayout()
        log_columns.addWidget(self.rx_log_box)
        log_columns.addWidget(self.tx_log_box)
        log_layout.addLayout(log_columns)
        self.log_edit.hide()
        self.rx_log_box.hide()
        self.tx_log_box.hide()
        toggle_log = QPushButton('展开报文')
        def toggle_log_view():
            visible = self.log_edit.isHidden()
            self.log_edit.setVisible(visible)
            self.rx_log_box.setVisible(visible)
            self.tx_log_box.setVisible(visible)
            self.tx_log_edit.setVisible(visible)
            toggle_log.setText('收起报文' if visible else '展开报文')
        toggle_log.clicked.connect(toggle_log_view)
        log_hdr.insertWidget(0, toggle_log)

        main_layout.addWidget(log_frame)

    def _setup_signals(self) -> None:
        # Communication signals
        self.comm.connected.connect(self._on_connection_changed)
        self.comm.odom_received.connect(self._on_odom)
        self.comm.motion_state_received.connect(self._on_ui_motion_feedback)
        self.comm.relocalize_result_received.connect(self._on_manual_relocalize_result)
        self.comm.action_state_received.connect(self._on_gripper_action_state)
        self.comm.raw_packet_logged.connect(self._on_raw_packet)
        self.comm.stats_updated.connect(self._on_stats)

    def eventFilter(self, watched, event) -> bool:  # noqa: N802
        """Intercept global keyboard events across the entire window for driving and emergency stop."""
        if event.type() == QEvent.FocusIn and self._is_editing_widget(watched):
            if self.ctrl_panel._key_pressed_directions:
                self.ctrl_panel.trigger_stop()
        if event.type() == QEvent.KeyPress:
            if self._should_intercept_key(event):
                if self.ctrl_panel.handle_key_press(event):
                    return True
        elif event.type() == QEvent.KeyRelease:
            if self._should_intercept_key(event):
                if self.ctrl_panel.handle_key_release(event):
                    return True
        return super().eventFilter(watched, event)

    @staticmethod
    def _is_editing_widget(widget) -> bool:
        while widget is not None:
            if isinstance(widget, (QLineEdit, QPlainTextEdit, QAbstractSpinBox, QAbstractSlider, QComboBox)):
                return True
            widget = widget.parentWidget() if isinstance(widget, QWidget) else None
        return False

    def _should_intercept_key(self, event: QKeyEvent) -> bool:
        if event.key() == Qt.Key_Space:
            return True
        focused = QApplication.focusWidget()
        if QApplication.activeModalWidget() is not None:
            return False
        if self._is_editing_widget(focused):
            if event.key() == Qt.Key_Escape:
                focused.clearFocus()
                return True
            return False
        return event.key() in (
            Qt.Key_Space,
            Qt.Key_W, Qt.Key_S, Qt.Key_A, Qt.Key_D,
            Qt.Key_Up, Qt.Key_Down, Qt.Key_Left, Qt.Key_Right,
            Qt.Key_Q, Qt.Key_E,
            Qt.Key_1, Qt.Key_2, Qt.Key_3, Qt.Key_4, Qt.Key_5,
            Qt.Key_6, Qt.Key_7, Qt.Key_8, Qt.Key_9,
        )

    def _on_connection_changed(self, ok: bool, msg: str) -> None:
        self.map_widget.set_gripper_state("unknown")
        if ok:
            self.status_pill.setText("已连接")
            self.status_pill.setStyleSheet(
                "background-color: #E7F4EC; color: #1B7A42; border: 1px solid #A6E0B8; "
                "padding: 5px 12px; border-radius: 12px; font-weight: bold; font-size: 11px;"
            )
            self._log_text(f"{msg}")
        else:
            self._ui_last_motion_feedback = None
            self.ctrl_panel.state_debugger.clear_state8_start_pose()
            self._pose_auto_sync_timer.stop()
            self._manual_relocalize_timer.stop()
            self._manual_relocalize_pending = None
            self.sync_pose_btn.setEnabled(True)
            self.sync_pose_btn.setText("同步车端")
            self._set_pose_selection_enabled(True)
            self.pose_sync_status_label.setText("车端位姿：连接断开")
            self.status_pill.setText(msg if msg == "正在连接" else
                                     ("正在重连" if self.comm.connection_requested else "未连接"))
            self.hz_label.setText('接收: 0.0 Hz')
            self.log_count_label.setText('RX 0.0 帧/秒 | TX 0.0 帧/秒 | ODOM 0.0 Hz')
            self.status_pill.setStyleSheet(
                "background-color: #FDE8E8; color: #9B1C1C; border: 1px solid #F8B4B4; "
                "padding: 5px 12px; border-radius: 12px; font-weight: bold; font-size: 11px;"
            )
            self.map_widget.update_robot_pose(0, 0, 0, False)
            self._log_text(f"{msg}")

    def _on_ui_motion_feedback(self, data: dict) -> None:
        self._ui_last_motion_feedback = (time.monotonic(), data)

    def _on_sync_pose_clicked(self, automatic: bool = False) -> None:
        self._pose_auto_sync_timer.stop()
        if not self.comm.is_connected:
            self.pose_sync_status_label.setText("车端位姿：未连接")
            self._log_text("未发送位置同步：请先连接 RDK/STM32")
            return
        if self._manual_relocalize_pending is not None:
            self._log_text("位置同步仍在等待车端回执")
            return

        debugger = self.ctrl_panel.state_debugger
        if (debugger.action_timer.isActive()
                or debugger.packed_action_busy()
                or self.ctrl_panel._key_pressed_directions):
            self.pose_sync_status_label.setText("车端位姿：底盘忙，未同步")
            self._log_text("未发送位置同步：请先停止自动流程、底盘动作和手动运动")
            return

        motion = self._ui_last_motion_feedback
        if motion is None or time.monotonic() - motion[0] > 1.0:
            self.pose_sync_status_label.setText("车端位姿：未收到新鲜空闲状态")
            self._log_text("未发送位置同步：没有新鲜的底盘空闲状态回报")
            return
        motion_state = motion[1].get("state")
        if motion_state not in (0, 3):
            self.pose_sync_status_label.setText(f"车端位姿：底盘状态 {motion_state}，未同步")
            self._log_text(f"未发送位置同步：底盘状态 {motion_state} 尚未空闲")
            return

        zone_id = self.zone_group.checkedId()
        if zone_id not in START_ZONES:
            zone_id = 1
        zone = START_ZONES[zone_id]
        x_mm, y_mm = int(zone["x"]), int(zone["y"])
        yaw_deg = int(self.heading_spin.value()) % 360
        seq = self.comm.get_next_relocalize_seq()
        try:
            frame = relocalize_frame(seq, x_mm, y_mm, yaw_deg * 1000)
        except (TypeError, ValueError) as exc:
            self._log_text(f"位置同步参数无效：{exc}")
            return

        pending = {
            "seq": seq,
            "zone_id": zone_id,
            "x_mm": x_mm,
            "y_mm": y_mm,
            "yaw_deg": yaw_deg,
        }
        self._manual_relocalize_pending = pending
        if not self.comm.send_frame(frame):
            self._manual_relocalize_pending = None
            self.pose_sync_status_label.setText("车端位姿：发送失败")
            self._log_text("位置同步帧未进入发送队列；没有更改地图位姿")
            return

        debugger.clear_state8_start_pose()
        self.sync_pose_btn.setEnabled(False)
        self.sync_pose_btn.setText("等待车端回执…")
        self._set_pose_selection_enabled(False)
        self.pose_sync_status_label.setText("车端位姿：等待 0x85 回执")
        self._manual_relocalize_timer.start()
        source = "自动" if automatic else "手动"
        self._log_text(
            f"已{source}发送 0x18：出发区 {zone_id}，场地位姿 ({x_mm}, {y_mm}) mm / "
            f"航向 {yaw_deg}°；等待匹配的 0x85 回执"
        )

    def _on_manual_relocalize_result(self, data: dict) -> None:
        pending = self._manual_relocalize_pending
        if pending is None or int(data.get("command_seq", -1)) != pending["seq"]:
            return

        self._manual_relocalize_timer.stop()
        self._manual_relocalize_pending = None
        self.sync_pose_btn.setEnabled(True)
        self.sync_pose_btn.setText("同步车端")
        self._set_pose_selection_enabled(True)

        if int(data.get("status", 1)) == 0:
            self.ctrl_panel.state_debugger.prepare_departure_camera()
            try:
                self.map_widget.set_relocalized_pose(
                    pending["x_mm"], pending["y_mm"], pending["yaw_deg"],
                    zone_id=pending["zone_id"],
                )
            except (AttributeError, TypeError, ValueError) as exc:
                self._log_text(f"车端已确认 0x18，但地图位姿更新失败：{exc}")
                return
            zone_name = START_ZONES[pending["zone_id"]]["name"]
            heading = pending["yaw_deg"]
            self._set_anchor_status(
                f"STM32已确认同步至 {zone_name} · {self._heading_arrow(heading)} {heading}°",
                pending["zone_id"], heading,
            )
            self.pose_sync_status_label.setText("车端位姿：已确认同步")
            self.traj_info_label.setText(f"轨迹点: {len(self.map_widget.trajectory)}")
            self._log_text(
                f"STM32确认位置重定位成功：({pending['x_mm']}, {pending['y_mm']}) mm / "
                f"航向 {heading}°，epoch={data.get('epoch')}"
            )
            self.ctrl_panel.state_debugger.set_state8_start_pose(pending)
            return

        reason = int(data.get("reason", -1))
        reason_text = {
            4: "IMU或定位数据无效或过期",
            5: "底盘未静止或仍有运动占用",
            6: "坐标、航向或序号参数无效",
            7: "32端未启用场地重定位协议",
        }.get(reason, "未知原因")
        self.pose_sync_status_label.setText(f"位置同步被车端拒绝：{reason_text}")
        self._log_text(
            f"STM32拒绝位置同步：status={data.get('status')} reason={reason}（{reason_text}）；"
            "地图保留原位姿"
        )

    def _on_manual_relocalize_timeout(self) -> None:
        pending = self._manual_relocalize_pending
        if pending is None:
            return
        self._manual_relocalize_pending = None
        self.sync_pose_btn.setEnabled(True)
        self.sync_pose_btn.setText("同步车端")
        self._set_pose_selection_enabled(True)
        self.pose_sync_status_label.setText("车端位姿：回执超时，结果未知")
        self._log_text(
            f"位置同步等待 0x85 超时（SEQ={pending['seq']}）；车端是否应用未知，"
            "地图未更新，请先查看报文再决定是否重试"
        )

    def _set_pose_selection_enabled(self, enabled: bool) -> None:
        for button in self.zone_group.buttons():
            button.setEnabled(enabled)
        for button in self.heading_group.buttons():
            button.setEnabled(enabled)
        self.heading_spin.setEnabled(enabled)
        if hasattr(self, "ctrl_panel"):
            self.ctrl_panel.zone_combo.setEnabled(enabled)

    def _on_gripper_action_state(self, data: dict) -> None:
        # Action feedback is a commanded sequence, not a physical position sensor.
        action, status = data.get('action_id'), data.get('status')
        if action not in (4, 5, 7, 8, 14) or status not in (1, 2, 3, 4):
            return
        if status in (3, 4):
            state = 'unknown'
        elif action == 7:
            state = 'big_open'
        elif action == 14:
            state = 'small_open'
        elif action == 8 or status == 2:
            state = 'closed'
        else:
            state = 'unknown'  # Multi-stage capture/push has no reliable angle feedback.
        self.map_widget.set_gripper_state(state)

    def _on_odom(self, data: dict) -> None:
        """Handle 0x80 ODOM telemetry frame from STM32."""
        x = float(data.get("x_mm", 0.0))
        y = float(data.get("y_mm", 0.0))
        yaw = float(data.get("yaw_deg", 0.0))
        valid = bool(data.get("valid", False))

        if data.get("coordinate_frame_supported"):
            self.map_widget.set_odom_coordinate_mode(
                bool(data.get("field_global", False)), x, y, yaw, valid)

        # Update map widget
        self.map_widget.update_robot_pose(x, y, yaw, valid)

        # Update labels
        self.local_pose_label.setText(f"局部: X: {x:+.0f} | Y: {y:+.0f} | {yaw:+.1f}°")

        # Global field pose
        mx, my, myaw = self.map_widget.local_to_map(x, y, yaw)
        self.map_pose_label.setText(f"全场: X: {mx:.0f} | Y: {my:.0f} | {myaw:.1f}°")

        # Update trajectory point count
        self.traj_info_label.setText(f"轨迹点: {len(self.map_widget.trajectory)}")

        # Update anchor status label
        zone_info = START_ZONES.get(self.map_widget.active_zone_id, {})
        zname = zone_info.get("name", f"{self.map_widget.active_zone_id}号区")
        arrow = self._heading_arrow(self.map_widget.anchor_yaw_deg)
        status_text = f"初始位姿：已锚定至 {zname} · {arrow} {self.map_widget.anchor_yaw_deg:.0f}°"
        if not valid:
            status_text += " (IMU待确认)"
        self._set_anchor_status(status_text, self.map_widget.active_zone_id,
                                self.map_widget.anchor_yaw_deg)

    def _on_stats(self, hz: float, rx_cnt: float, tx_cnt: float) -> None:
        self.hz_label.setText(f"接收: {hz:.1f} Hz")
        self.log_count_label.setText(
            f"RX {rx_cnt:.1f} 帧/秒 | TX {tx_cnt:.1f} 帧/秒 | ODOM {hz:.1f} Hz"
        )

    def _on_zone_button_clicked(self, btn: QAbstractButton) -> None:
        zid = self.zone_group.id(btn)
        heading = float(self.heading_spin.value())
        self._sync_zone_and_heading(zid, heading, from_combo=False)

    def _on_heading_button_clicked(self, btn: QAbstractButton) -> None:
        deg = float(self.heading_group.id(btn))
        self.heading_spin.blockSignals(True)
        self.heading_spin.setValue(int(deg))
        self.heading_spin.blockSignals(False)
        zid = self.zone_group.checkedId()
        if zid < 1 or zid > 5:
            zid = 1
        self._sync_zone_and_heading(zid, deg, from_combo=False)

    def _on_heading_spin_changed(self, val: int) -> None:
        deg = float(val)
        self.heading_group.blockSignals(True)
        matched = False
        for r_deg, rb in self.heading_radios.items():
            if int(r_deg) == int(deg):
                rb.setChecked(True)
                matched = True
            else:
                rb.setChecked(False)
        if not matched:
            checked = self.heading_group.checkedButton()
            if checked:
                self.heading_group.setExclusive(False)
                checked.setChecked(False)
                self.heading_group.setExclusive(True)
        self.heading_group.blockSignals(False)
        zid = self.zone_group.checkedId()
        if zid < 1 or zid > 5:
            zid = 1
        self._sync_zone_and_heading(zid, deg, from_combo=False)

    def _sync_zone_and_heading(self, zone_id: int, heading_deg: float, from_combo: bool = False) -> None:
        if zone_id not in START_ZONES:
            zone_id = 1

        self.map_widget.set_start_zone_and_heading(zone_id, heading_deg)
        if self._manual_relocalize_pending is None:
            if hasattr(self, "ctrl_panel"):
                self.ctrl_panel.state_debugger.clear_state8_start_pose()
            self.pose_sync_status_label.setText("车端位姿：所选参数待同步")
            if self.comm.is_connected:
                self._pose_auto_sync_timer.start()

        # Sync combo in control panel
        if not from_combo and hasattr(self, "ctrl_panel"):
            self.ctrl_panel.zone_combo.blockSignals(True)
            self.ctrl_panel.zone_combo.setCurrentIndex(zone_id - 1)
            self.ctrl_panel.zone_combo.blockSignals(False)

        # Update anchor status label
        zone_info = START_ZONES.get(zone_id, {})
        zname = zone_info.get("name", f"{zone_id}号区")
        arrow = self._heading_arrow(heading_deg)
        if self.map_widget.is_anchored:
            status_text = f"初始位姿：已锚定至 {zname} · {arrow} {heading_deg:.0f}°"
        else:
            status_text = f"初始位姿：等待首帧并锚定至 {zname} · {arrow} {heading_deg:.0f}°"
        self._set_anchor_status(status_text, zone_id, heading_deg)

        # Global field pose label
        mx, my, myaw = self.map_widget.local_to_map(
            self.map_widget.local_x_mm, self.map_widget.local_y_mm, self.map_widget.local_yaw_deg
        )
        self.map_pose_label.setText(f"全场: X: {mx:.0f} | Y: {my:.0f} | {myaw:.1f}°")

    def _heading_arrow(self, deg: float) -> str:
        d = int(round(deg)) % 360
        if d == 0:
            return "→"
        if d == 90:
            return "↑"
        if d == 180:
            return "←"
        if d == 270:
            return "↓"
        return "↗"

    def _set_anchor_status(self, text: str, zone_id: int, heading_deg: float) -> None:
        warning = self._map_heading_boundary_warning(zone_id, heading_deg)
        if not self.map_widget._odom_coordinate_mode_known:
            mode_text = "坐标帧未确认（暂按局部ODOM绘图）"
        elif self.map_widget._global_odom_mode:
            mode_text = "场地全局ODOM"
        else:
            mode_text = "局部ODOM锚定"
        self.anchor_status_label.setText(
            text + f" · {mode_text}" + (f"  ⚠ {warning}" if warning else ""))
        if warning:
            self.anchor_status_label.setStyleSheet("color: #B45309; font-size: 11px; font-weight: bold;")
            self.anchor_status_label.setToolTip(
                f"{warning}。地图使用左下角为原点、X向右、Y向上；轨迹按当前选定出发区和航向换算。"
            )
        else:
            self.anchor_status_label.setStyleSheet("color: #60798B; font-size: 11px;")
            if not self.map_widget._odom_coordinate_mode_known:
                self.anchor_status_label.setToolTip(
                    "旧版0x80不携带局部/场地坐标标记；收到成功0x85或启用新ODOM帧标记后才能确定转换方式。"
                )
            else:
                self.anchor_status_label.setToolTip("")

    def _map_heading_boundary_warning(self, zone_id: int, heading_deg: float) -> str:
        """Warn when the selected start pose points beyond the 3 m field boundary."""
        zone = START_ZONES.get(zone_id)
        if (zone is None or zone_id == 5 or not self.map_widget._odom_coordinate_mode_known
                or self.map_widget._global_odom_mode
                or not math.isfinite(float(heading_deg))):
            return ""
        projected_x = float(zone["x"]) + 200.0 * math.cos(math.radians(heading_deg))
        projected_y = float(zone["y"]) + 200.0 * math.sin(math.radians(heading_deg))
        if not (0.0 <= projected_x <= FIELD_SIZE_MM and 0.0 <= projected_y <= FIELD_SIZE_MM):
            return (f"按此出发区/航向前进20cm会越界（约{projected_x:.0f}, {projected_y:.0f} mm）")
        return ""

    def _on_reanchor_clicked(self) -> None:
        self.map_widget.anchor_to_current()
        zid = self.map_widget.active_zone_id
        zname = START_ZONES.get(zid, {}).get("name", f"{zid}号区")
        heading = self.map_widget.anchor_yaw_deg
        arrow = self._heading_arrow(heading)
        self._set_anchor_status(f"初始位姿：已重新对齐至 {zname} · {arrow} {heading:.0f}°",
                                zid, heading)
        self._log_text(f"手动对齐位姿: 将当前位置重新对齐为 {zname} (朝向 {heading:.0f}°)")
        # Update map pose
        mx, my, myaw = self.map_widget.local_to_map(
            self.map_widget.local_x_mm, self.map_widget.local_y_mm, self.map_widget.local_yaw_deg
        )
        self.map_pose_label.setText(f"全场: X: {mx:.0f} | Y: {my:.0f} | {myaw:.1f}°")
        self.traj_info_label.setText(f"轨迹点: {len(self.map_widget.trajectory)}")

    def _on_clear_trajectory_clicked(self) -> None:
        self.map_widget.clear_trajectory()
        self.traj_info_label.setText(f"轨迹点: {len(self.map_widget.trajectory)}")
        self._log_text("地图轨迹已清空")

    def _on_toggle_show_trajectory(self, checked: bool) -> None:
        self.map_widget.set_show_trajectory(checked)

    def _on_zone_changed(self, index: int) -> None:
        zone_id = index + 1
        if zone_id in START_ZONES:
            # Sync radio buttons
            rb = self.zone_radios.get(zone_id)
            if rb:
                self.zone_group.blockSignals(True)
                rb.setChecked(True)
                self.zone_group.blockSignals(False)
            heading = float(self.heading_spin.value())
            self._sync_zone_and_heading(zone_id, heading, from_combo=True)
            self._log_text(f"出发区切换为 {START_ZONES[zone_id]['name']}")

    def _on_raw_packet(self, direction: str, hex_str: str) -> None:
        now_str = time.strftime("%H:%M:%S")
        prefix = "[RX]" if direction == "RX" else "[TX]"
        line = f"[{now_str}] {prefix} {hex_str}"
        if direction == 'TX':
            self.tx_log_edit.appendPlainText(line)
            if self.tx_log_edit.blockCount() > 200:
                cursor = self.tx_log_edit.textCursor()
                cursor.movePosition(cursor.MoveOperation.Start)
                cursor.movePosition(cursor.MoveOperation.Down, cursor.MoveMode.KeepAnchor, 50)
                cursor.removeSelectedText()
        else:
            self._log_text(line)

    def _log_text(self, text: str) -> None:
        self.log_edit.appendPlainText(text)
        # Limit lines
        if self.log_edit.blockCount() > 200:
            cursor = self.log_edit.textCursor()
            cursor.movePosition(cursor.MoveOperation.Start)
            cursor.movePosition(cursor.MoveOperation.Down, cursor.MoveMode.KeepAnchor, 50)
            cursor.removeSelectedText()

    def _clear_logs(self) -> None:
        self.log_edit.clear()
        self.tx_log_edit.clear()

    def closeEvent(self, event) -> None:  # noqa: N802
        self.comm.disconnect_comm()
        event.accept()
