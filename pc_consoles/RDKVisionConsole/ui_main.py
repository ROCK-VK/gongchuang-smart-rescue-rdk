"""Modern, high-performance PySide6 GUI for RDK X5 Vision Console."""

from __future__ import annotations

from collections import deque
import json
import os
from pathlib import Path
import time
from typing import Any

from PySide6.QtCore import QObject, QPropertyAnimation, QRunnable, Qt, QThreadPool, QTimer, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QIcon, QImage, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QButtonGroup,
    QComboBox,
    QFrame,
    QGraphicsOpacityEffect,
    QHBoxLayout,
    QGridLayout,
    QGroupBox,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from api_client import RdkApiClient
from config import load_settings, save_settings
from recorder import VideoRecorder
from stream_receiver import StreamReceiverThread
from video_canvas import VideoCanvas
from target_highlight import current_flow_status, selected_detection
from lab_processing import DEFAULT_LAB_RANGES, extract_features, normalize_ranges

import cv2
import numpy as np


class WorkerSignals(QObject):
    finished = Signal(str, object, str)  # tag, result, error_str


class ApiWorker(QRunnable):
    def __init__(self, tag: str, fn, *args, **kwargs):
        super().__init__()
        self.tag = tag
        self.fn = fn
        self.args = args
        self.kwargs = kwargs
        self.signals = WorkerSignals()

    def run(self) -> None:
        try:
            res = self.fn(*self.args, **self.kwargs)
            self.signals.finished.emit(self.tag, res, "")
        except Exception as exc:
            self.signals.finished.emit(self.tag, None, str(exc))


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("RDK X5 Vision Console · USB 摄像头 (1280×720 MJPEG)")
        self.resize(1280, 850)
        self.setMinimumSize(400, 300)

        icon_path = Path(__file__).parent / "app_icon.ico"
        if icon_path.exists():
            self.setWindowIcon(QIcon(str(icon_path)))

        self.settings = load_settings()
        self.pool = QThreadPool.globalInstance()

        # Core components
        self.api_client = RdkApiClient(self.settings.get("last_ip", "192.168.1.100"))
        self.stream_receiver = StreamReceiverThread(
            host=self.settings.get("last_ip", "192.168.1.100"),
            port=int(self.settings.get("ws_port", 8767)),
            camera="usb_camera",
        )
        self.recorder = VideoRecorder()

        # States
        self._connected = False
        self._connecting = False
        self._displayed_jpeg: bytes | None = None
        self._last_frame_image: QImage | None = None
        self._latest_detection_data: dict[str, Any] | None = None
        self._lab_ranges = self._load_lab_ranges()
        self._lab_preview_enabled = False
        self._lab_preview_image: QImage | None = None
        self._lab_current_mask: np.ndarray | None = None
        self._lab_last_processed_sequence: Any = None
        self._lab_config_generation = 0
        self._lab_last_processed_generation = -1
        self._yolo_enabled = bool(self.settings.get("yolo_enabled", True))
        self._active_fps = int(self.settings.get("target_fps", 30))
        self._rendered_fps = 0.0
        self._rendered_frames = 0
        self._last_fps_calc_time = time.monotonic()
        self._received_fps = 0.0
        self._bitrate_mbps = 0.0
        self._dropped_frames = 0
        self._yolo_fps = 0.0
        self._yolo_latency_ms = 0.0
        self._inference_samples: deque[tuple[int, float]] = deque(maxlen=30)
        self._last_inference_sequence: int | None = None
        self._is_polling_detections = False
        self._is_polling_status = False

        self._setup_ui()
        self._setup_signals()
        self._setup_timers()

        # Shortcuts
        QShortcut(QKeySequence("F11"), self, self.toggle_fullscreen)
        QShortcut(QKeySequence("Esc"), self, self.exit_fullscreen)

        # Optional offline mode for startup checks; normal launches auto-connect.
        if os.environ.get("RDK_VISION_OFFLINE_START") != "1":
            QTimer.singleShot(200, self.connect_board)

    def _setup_ui(self) -> None:
        central = QWidget(self)
        central.setStyleSheet(
            """
            QWidget {
                background-color: #F1F4F8;
                color: #1E293B;
                font-family: 'Segoe UI', 'Microsoft YaHei', sans-serif;
            }
            QLabel {
                font-size: 13px;
                color: #243447;
            }
            QLineEdit {
                background-color: #FFFFFF;
                border: 1px solid #CBD5E1;
                border-radius: 6px;
                padding: 6px 10px;
                color: #0F172A;
                font-size: 13px;
                font-weight: 500;
            }
            QLineEdit:focus {
                border: 1.5px solid #087F8C;
            }
            QPushButton {
                background-color: #F8FAFC;
                border: 1px solid #CBD5E1;
                border-radius: 6px;
                padding: 6px 14px;
                color: #334155;
                font-size: 12px;
                font-weight: 600;
            }
            QPushButton:hover {
                background-color: #E2E8F0;
                border-color: #94A3B8;
                color: #0F172A;
            }
            QPushButton:pressed {
                background-color: #CBD5E1;
            }
            QPushButton:checked {
                background-color: #087F8C;
                border-color: #087F8C;
                color: #FFFFFF;
                font-weight: bold;
            }
            QPushButton:disabled {
                background-color: #F1F5F9;
                border-color: #E2E8F0;
                color: #94A3B8;
            }
            QFrame.card {
                background-color: #FFFFFF;
                border: 1px solid #D8E0E8;
                border-radius: 8px;
            }
            """
        )
        self.setCentralWidget(central)
        main_layout = QVBoxLayout(central)
        main_layout.setContentsMargins(12, 10, 12, 10)
        main_layout.setSpacing(8)

        # --- Top Connection Bar (White Card) ---
        top_card = QFrame()
        top_card.setProperty("class", "card")
        top_bar = QHBoxLayout(top_card)
        top_bar.setContentsMargins(12, 8, 12, 8)
        top_bar.setSpacing(10)

        app_title = QLabel("RDK X5 Vision Console")
        app_title.setStyleSheet("font-size: 17px; font-weight: bold; color: #0F172A;")
        top_bar.addWidget(app_title)

        cam_tag = QLabel("USB 1280×720 MJPEG")
        cam_tag.setStyleSheet(
            "background-color: #E0F2FE; color: #0284C7; border: 1px solid #BAE6FD; "
            "padding: 2px 8px; border-radius: 4px; font-size: 11px; font-weight: bold; margin-right: 10px;"
        )
        top_bar.addWidget(cam_tag)

        top_bar.addStretch()

        ip_label = QLabel("开发板 IP:")
        ip_label.setStyleSheet("font-weight: 600; color: #475569;")
        top_bar.addWidget(ip_label)

        self.ip_input = QLineEdit(self.settings.get("last_ip", "192.168.1.100"))
        self.ip_input.setPlaceholderText("例如: 192.168.1.100")
        self.ip_input.setFixedWidth(150)
        top_bar.addWidget(self.ip_input)

        self.connect_btn = QPushButton("连接")
        self.connect_btn.setStyleSheet(
            "background-color: #087F8C; color: #FFFFFF; font-weight: bold; border-radius: 6px; padding: 6px 16px; border: none;"
        )
        self.connect_btn.clicked.connect(self.toggle_connection)
        top_bar.addWidget(self.connect_btn)

        self.status_pill = QLabel("未连接")
        self.status_pill.setStyleSheet(
            "background-color: #FEE2E2; color: #DC2626; border: 1px solid #F87171; "
            "padding: 4px 12px; border-radius: 12px; font-weight: bold; font-size: 12px;"
        )
        top_bar.addWidget(self.status_pill)

        top_scroll = QScrollArea()
        top_scroll.setWidgetResizable(True)
        top_scroll.setFrameShape(QFrame.NoFrame)
        top_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        top_scroll.setWidget(top_card)
        top_scroll.setFixedHeight(top_card.sizeHint().height() + 18)
        main_layout.addWidget(top_scroll)

        # --- Ribbon Control Bar (White Card) ---
        ribbon = QFrame()
        ribbon.setProperty("class", "card")
        ribbon_layout = QHBoxLayout(ribbon)
        ribbon_layout.setContentsMargins(12, 6, 12, 6)
        ribbon_layout.setSpacing(12)

        # FPS Group
        fps_label = QLabel("帧率挡位:")
        fps_label.setStyleSheet("color: #475569; font-weight: 600; font-size: 12px;")
        ribbon_layout.addWidget(fps_label)

        self.fps_group = QButtonGroup(self)
        self.fps_group.setExclusive(True)
        self.fps_buttons: dict[int, QPushButton] = {}
        for fps in (5, 15, 20, 30):
            btn = QPushButton(f"{fps} FPS")
            btn.setCheckable(True)
            btn.setChecked(fps == self._active_fps)
            self.fps_group.addButton(btn, fps)
            self.fps_buttons[fps] = btn
            btn.clicked.connect(lambda _c=False, r=fps: self.set_capture_fps(r))
            ribbon_layout.addWidget(btn)

        ribbon_layout.addSpacing(6)

        # YOLO Group
        self.yolo_btn = QPushButton("开启 YOLO" if not self._yolo_enabled else "关闭 YOLO")
        self.yolo_btn.setCheckable(True)
        self.yolo_btn.setChecked(self._yolo_enabled)
        if self._yolo_enabled:
            self.yolo_btn.setStyleSheet(
                "background-color: #10B981; color: #FFFFFF; font-weight: bold; border-radius: 6px; border: none;"
            )
        else:
            self.yolo_btn.setStyleSheet(
                "background-color: #F1F5F9; color: #64748B; font-weight: bold; border-radius: 6px;"
            )
        self.yolo_btn.clicked.connect(self.toggle_yolo)
        ribbon_layout.addWidget(self.yolo_btn)

        self.yolo_status_label = QLabel("YOLO: 就绪")
        self.yolo_status_label.setStyleSheet("color: #10B981; font-weight: bold;")
        ribbon_layout.addWidget(self.yolo_status_label)

        ribbon_layout.addSpacing(6)

        # Recording Group (PC side zero load)
        self.rec_btn = QPushButton("开始录像")
        self.rec_btn.setStyleSheet(
            "background-color: #FEF2F2; color: #DC2626; border: 1.5px solid #F87171; font-weight: bold; border-radius: 6px;"
        )
        self.rec_btn.clicked.connect(self.toggle_recording)
        self._add_click_feedback(self.rec_btn)
        ribbon_layout.addWidget(self.rec_btn)

        self.snapshot_btn = QPushButton("📸 抓拍")
        self.snapshot_btn.setMinimumWidth(100)
        self._snapshot_idle_style = (
            "background-color: #EFF6FF; color: #2563EB; border: 1px solid #BFDBFE; font-weight: bold; border-radius: 6px;"
        )
        self.snapshot_btn.setStyleSheet(self._snapshot_idle_style)
        self.snapshot_btn.clicked.connect(self.take_snapshot)
        self._add_click_feedback(self.snapshot_btn)
        ribbon_layout.addWidget(self.snapshot_btn)

        self.open_dir_btn = QPushButton("📁 录像目录")
        self.open_dir_btn.clicked.connect(self.open_recordings_dir)
        ribbon_layout.addWidget(self.open_dir_btn)

        self.lab_toggle_btn = QPushButton("LAB 阈值调试")
        self.lab_toggle_btn.setCheckable(True)
        self.lab_toggle_btn.clicked.connect(self._toggle_lab_panel)
        ribbon_layout.addWidget(self.lab_toggle_btn)

        ribbon_layout.addStretch()

        # Fullscreen / View Group
        self.zoom_btn = QPushButton("⛶ 全屏 (F11)")
        self.zoom_btn.clicked.connect(self.toggle_fullscreen)
        ribbon_layout.addWidget(self.zoom_btn)

        ribbon_scroll = QScrollArea()
        ribbon_scroll.setWidgetResizable(True)
        ribbon_scroll.setFrameShape(QFrame.NoFrame)
        ribbon_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        ribbon_scroll.setWidget(ribbon)
        ribbon_scroll.setFixedHeight(ribbon.sizeHint().height() + 18)
        main_layout.addWidget(ribbon_scroll)

        self.lab_group = QGroupBox("LAB 二值化调试 · L 0–255，A/B -128–127")
        self.lab_group.setStyleSheet("QGroupBox { color: #1E536B; font-weight: bold; }")
        lab_layout = QVBoxLayout(self.lab_group)
        lab_controls = QHBoxLayout()
        lab_controls.addWidget(QLabel("颜色"))
        self.lab_color_combo = QComboBox()
        self.lab_color_combo.setFixedWidth(205)
        self.lab_color_combo.addItem("紫色安全区边沿", "purple")
        self.lab_color_combo.addItem("黑色 MIDDLE 直线", "black")
        self.lab_color_combo.currentIndexChanged.connect(self._lab_color_changed)
        lab_controls.addWidget(self.lab_color_combo)
        lab_controls.addStretch(1)
        self.lab_scale_label = QLabel("A/B 使用有符号值；保存时自动换算为 OpenCV 编码")
        self.lab_scale_label.setStyleSheet("color: #496579; font-weight: normal;")
        lab_controls.addWidget(self.lab_scale_label)
        self.lab_reset_btn = QPushButton("恢复估值")
        self.lab_reset_btn.clicked.connect(self._reset_lab_range)
        lab_controls.addWidget(self.lab_reset_btn)
        lab_layout.addLayout(lab_controls)

        self.lab_spinboxes: dict[tuple[str, str], QSpinBox] = {}
        self.lab_sliders: dict[tuple[str, str], QSlider] = {}
        lab_channels = QHBoxLayout()
        lab_channels.setSpacing(8)
        for channel, label_text, channel_range in (
                ("l", "L 通道（0～255）", (0, 255)),
                ("a", "A 通道（-128～127）", (-128, 127)),
                ("b", "B 通道（-128～127）", (-128, 127))):
            channel_group = QGroupBox(label_text)
            channel_grid = QGridLayout(channel_group)
            channel_grid.setContentsMargins(8, 6, 8, 6)
            channel_grid.setHorizontalSpacing(8)
            channel_grid.setVerticalSpacing(3)
            for row, part, row_label in ((0, "low", "min"), (1, "high", "max")):
                label = QLabel(row_label)
                label.setMinimumWidth(28)
                slider = QSlider(Qt.Horizontal)
                slider.setRange(*channel_range)
                slider.setSingleStep(1)
                slider.setPageStep(8)
                slider.setMinimumWidth(100)
                slider.setTracking(True)
                spin = QSpinBox()
                spin.setRange(*channel_range)
                spin.setFixedWidth(100)
                spin.setKeyboardTracking(False)
                spin.lineEdit().setAlignment(Qt.AlignCenter)
                slider.valueChanged.connect(
                    lambda value, ch=channel, p=part: self._lab_value_changed(ch, p, value))
                spin.valueChanged.connect(
                    lambda value, ch=channel, p=part: self._lab_value_changed(ch, p, value))
                channel_grid.addWidget(label, row, 0)
                channel_grid.addWidget(spin, row, 1)
                channel_grid.addWidget(slider, row, 2)
                channel_grid.setColumnStretch(2, 1)
                self.lab_sliders[(channel, part)] = slider
                self.lab_spinboxes[(channel, part)] = spin
            lab_channels.addWidget(channel_group, 1)
        lab_layout.addLayout(lab_channels)

        preview_row = QHBoxLayout()
        self.lab_preview_btn = QPushButton("显示二值图")
        self.lab_preview_btn.setCheckable(True)
        self.lab_preview_btn.clicked.connect(self._toggle_lab_preview)
        preview_row.addWidget(self.lab_preview_btn)
        self.lab_status_label = QLabel("初始阈值是估值；请在当前摄像头画面下调节并观察二值结果。")
        self.lab_status_label.setWordWrap(True)
        preview_row.addWidget(self.lab_status_label, 1)
        lab_layout.addLayout(preview_row)
        self.lab_group.hide()
        self._sync_lab_spinboxes()
        main_layout.addWidget(self.lab_group)

        # --- Video Canvas Card ---
        self.canvas = VideoCanvas(self)
        self.canvas.double_clicked.connect(self.toggle_fullscreen)
        main_layout.addWidget(self.canvas, 1)

        # --- Metrics Overlay Banner (White Card) ---
        self.metrics_label = QLabel("接收: -- FPS | 显示: -- FPS | 码率: -- Mbps | YOLO: -- | 分辨率: 1280×720 | 总丢帧: 0")
        self.metrics_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.metrics_label.setStyleSheet(
            "background-color: #FFFFFF; color: #334155; border: 1px solid #D8E0E8; border-radius: 6px; "
            "padding: 7px 14px; font-family: Consolas, monospace; font-size: 12px; font-weight: bold;"
        )
        main_layout.addWidget(self.metrics_label)

        self.flow_status_label = QLabel('定位工作台：未连接')
        self.flow_status_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.flow_status_label.setWordWrap(True)
        self.flow_status_label.setStyleSheet('color: #1E536B; font-size: 12px; font-weight: 600;')
        main_layout.addWidget(self.flow_status_label)

        # --- Status Bar Message ---
        self.status_msg_label = QLabel("就绪。点击'连接'即可开始 1280×720 MJPEG 低延迟预览。")
        self.status_msg_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.status_msg_label.setStyleSheet("color: #64748B; font-size: 12px; font-weight: 500;")
        main_layout.addWidget(self.status_msg_label)

    def _setup_signals(self) -> None:
        self.stream_receiver.connected.connect(self._on_stream_connected)
        self.stream_receiver.stats_updated.connect(self._on_stream_stats)

        self.recorder.recording_started.connect(self._on_recording_started)
        self.recorder.recording_progress.connect(self._on_recording_progress)
        self.recorder.recording_stopped.connect(self._on_recording_stopped)
        self.recorder.snapshot_saved.connect(self._on_snapshot_saved)
        self.recorder.error_occurred.connect(self._on_recorder_error)

    def _load_lab_ranges(self) -> dict[str, dict[str, list[int]]]:
        saved = self.settings.get("lab_ranges", {}) if hasattr(self, "settings") else {}
        result = {}
        for color in ("purple", "black"):
            source = saved.get(color, DEFAULT_LAB_RANGES[color]) if isinstance(saved, dict) else DEFAULT_LAB_RANGES[color]
            result[color] = normalize_ranges(source)
        return result

    def _toggle_lab_panel(self, visible: bool) -> None:
        self.lab_group.setVisible(visible)
        self.lab_toggle_btn.setText("关闭 LAB 调试" if visible else "LAB 阈值调试")

    def _lab_color_changed(self, _index: int) -> None:
        self._lab_config_generation += 1
        self._sync_lab_spinboxes()

    def _sync_lab_spinboxes(self, *_args) -> None:
        if not hasattr(self, "lab_color_combo"):
            return
        color = self.lab_color_combo.currentData() or "purple"
        values = self._lab_ranges.get(color, DEFAULT_LAB_RANGES[color])
        for channel in ("l", "a", "b"):
            for part, index in (("low", 0), ("high", 1)):
                value = self._lab_to_display_value(channel, values[channel][index])
                for control in (self.lab_sliders[(channel, part)], self.lab_spinboxes[(channel, part)]):
                    previous = control.blockSignals(True)
                    control.setValue(value)
                    control.blockSignals(previous)

    @staticmethod
    def _lab_to_display_value(channel: str, value: int) -> int:
        return int(value) if channel == "l" else int(value) - 128

    @staticmethod
    def _lab_to_opencv_value(channel: str, value: int) -> int:
        return int(value) if channel == "l" else int(value) + 128

    def _set_lab_control_value(self, channel: str, part: str, value: int) -> None:
        for control in (self.lab_sliders[(channel, part)], self.lab_spinboxes[(channel, part)]):
            previous = control.blockSignals(True)
            control.setValue(value)
            control.blockSignals(previous)

    def _lab_value_changed(self, channel: str, part: str, value: int) -> None:
        color = self.lab_color_combo.currentData() or "purple"
        self._set_lab_control_value(channel, part, value)
        low = self.lab_spinboxes[(channel, "low")]
        high = self.lab_spinboxes[(channel, "high")]
        if part == "low" and value > high.value():
            self._set_lab_control_value(channel, "high", value)
        elif part == "high" and value < low.value():
            self._set_lab_control_value(channel, "low", value)
        ranges = {key: list(pair) for key, pair in self._lab_ranges[color].items()}
        ranges[channel] = [self._lab_to_opencv_value(channel, low.value()),
                           self._lab_to_opencv_value(channel, high.value())]
        self._lab_ranges[color] = normalize_ranges(ranges)
        self.settings["lab_ranges"] = self._lab_ranges
        save_settings(self.settings)
        self._lab_config_generation += 1

    def _reset_lab_range(self) -> None:
        color = self.lab_color_combo.currentData() or "purple"
        self._lab_ranges[color] = normalize_ranges(DEFAULT_LAB_RANGES[color])
        self.settings["lab_ranges"] = self._lab_ranges
        save_settings(self.settings)
        self._lab_config_generation += 1
        self._sync_lab_spinboxes()

    def _toggle_lab_preview(self, enabled: bool) -> None:
        self._lab_preview_enabled = bool(enabled)
        self.lab_preview_btn.setText("显示原始画面" if enabled else "显示二值图")
        image = self._lab_preview_image if enabled else self._last_frame_image
        if image is not None and not image.isNull():
            self.canvas.set_frame(image)

    def _publish_lab_features(self, result: dict[str, Any]) -> None:
        path = Path(os.environ.get("LOCALAPPDATA", str(Path.home() / "AppData" / "Local")))
        path = path / "RDKVisionConsole" / "line_features.json"
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "host": self.api_client.host,
                "timestamp": time.time(),
                "sequence": result.get("inference_sequence"),
                "age_ms": float(result.get("age_ms", 10000.0)),
                "status": result.get("status", ""),
                **self._lab_latest_features,
            }
            tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
            tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp, path)
        except (OSError, TypeError, ValueError):
            pass

    def _lab_tick(self) -> None:
        result = self._latest_detection_data
        if not self._connected or not self._yolo_enabled or not self._displayed_jpeg or not isinstance(result, dict):
            return
        try:
            age_ms = float(result.get("age_ms", 10000.0))
            sequence = result.get("inference_sequence")
            if (result.get("status") != "running" or sequence is None
                    or not 0.0 <= age_ms <= 750.0):
                self.lab_status_label.setText("等待新鲜的 YOLO 画面和检测结果。")
                return
            if (sequence == self._lab_last_processed_sequence
                    and self._lab_config_generation == self._lab_last_processed_generation):
                return
            encoded = np.frombuffer(self._displayed_jpeg, dtype=np.uint8)
            frame = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
            if frame is None or frame.size == 0:
                return
            color = self.lab_color_combo.currentData() if hasattr(self, "lab_color_combo") else "purple"
            mask, features = extract_features(frame, result.get("detections", []),
                                              self._lab_ranges["purple"], self._lab_ranges["black"], color)
            self._lab_current_mask = mask
            self._lab_preview_image = QImage(mask.data, mask.shape[1], mask.shape[0], mask.strides[0],
                                             QImage.Format.Format_Grayscale8).copy()
            self._lab_latest_features = features
            self._lab_last_processed_sequence = sequence
            self._lab_last_processed_generation = self._lab_config_generation
            self._publish_lab_features(result)
            purple = features.get("purple_lower_edges", {})
            purple_count = sum(bool(line.get("valid")) for line in purple.values())
            black_valid = bool(features.get("middle_black_line", {}).get("valid"))
            self.lab_status_label.setText(
                f"推理帧 {sequence} | 紫色下沿 {purple_count} 条 | MIDDLE黑线 {'已识别' if black_valid else '未识别'} | "
                f"当前阈值：{color}（可直接拖动 L/A/B 范围观察二值图）"
            )
            if self._lab_preview_enabled:
                self.canvas.set_frame(self._lab_preview_image)
        except Exception as exc:
            self.lab_status_label.setText(f"LAB处理失败：{exc}")

    def _setup_timers(self) -> None:
        # High frame-rate render timer (~30-60 Hz)
        self.render_timer = QTimer(self)
        self.render_timer.timeout.connect(self._render_tick)
        self.render_timer.start(16)  # ~60 Hz display check

        # Detection polling timer (~22 Hz for smooth box tracking and accurate FPS)
        self.det_timer = QTimer(self)
        self.det_timer.timeout.connect(self._poll_detections_tick)
        self.det_timer.start(45)

        # Periodic status check & keepalive (3 seconds)
        self.status_timer = QTimer(self)
        self.status_timer.timeout.connect(self._periodic_status_check)
        self.status_timer.start(3000)

        self.flow_status_timer = QTimer(self)
        self.flow_status_timer.timeout.connect(self._update_flow_status)
        self.flow_status_timer.start(100)

        self.lab_timer = QTimer(self)
        self.lab_timer.timeout.connect(self._lab_tick)
        self.lab_timer.start(100)

    def _update_flow_status(self) -> None:
        data = current_flow_status(self.api_client.host)
        if data is None:
            self.flow_status_label.setText('定位工作台：未连接或状态已过期')
            return
        self.flow_status_label.setText(f"定位工作台：{data['state']} | {data['message']}")

    # ---------------- Connection Management ----------------

    def toggle_connection(self) -> None:
        if self._connected or self._connecting:
            self.disconnect_board()
        else:
            self.connect_board()

    def connect_board(self) -> None:
        ip = self.ip_input.text().strip()
        if not ip:
            self.status_msg_label.setText("请输入 RDK 开发板 IP 地址！")
            return

        self._connecting = True
        self.connect_btn.setText("连接中...")
        self.status_pill.setText("连接中")
        self.status_pill.setStyleSheet("background-color: #f59e0b; color: #ffffff; padding: 4px 10px; border-radius: 12px; font-weight: bold;")
        self.status_msg_label.setText(f"正在测试与 RDK ({ip}:8765) 的 HTTP 通信...")

        self.api_client.update_host(ip, int(self.settings.get("http_port", 8765)))
        self.stream_receiver.update_endpoint(ip, int(self.settings.get("ws_port", 8767)))

        # Run connection handshake in background thread
        worker = ApiWorker("connect_handshake", self._do_connect_handshake)
        worker.signals.finished.connect(self._on_api_finished)
        self.pool.start(worker)

    def _do_connect_handshake(self) -> dict:
        # 1. Health check
        if not self.api_client.check_health(timeout=2.0):
            raise RuntimeError("RDK HTTP 服务未响应，请检查 IP、Wi-Fi 或板端服务状态")

        # 2. Select USB camera
        resp = self.api_client.select_usb_camera(timeout=6.0)

        # 3. Synchronize FPS
        try:
            self.api_client.set_fps(self._active_fps, timeout=3.0)
        except Exception:
            pass

        # 4. Synchronize YOLO preference
        try:
            self.api_client.set_yolo(self._yolo_enabled, timeout=3.0)
        except Exception:
            pass

        return resp

    def disconnect_board(self) -> None:
        self._connected = False
        self._connecting = False
        self._displayed_jpeg = None
        self._latest_detection_data = None
        self._inference_samples.clear()
        self._last_inference_sequence = None
        self._yolo_fps = 0.0
        self.stream_receiver.stop()
        if self.recorder.is_recording:
            self.recorder.stop_recording()

        self.connect_btn.setText("连接")
        self.connect_btn.setStyleSheet(
            "background-color: #087F8C; color: #FFFFFF; font-weight: bold; border-radius: 6px; padding: 6px 16px; border: none;"
        )
        self.status_pill.setText("未连接")
        self.status_pill.setStyleSheet(
            "background-color: #FEE2E2; color: #DC2626; border: 1px solid #F87171; padding: 4px 12px; border-radius: 12px; font-weight: bold;"
        )
        self.canvas.set_placeholder("已断开连接。点击'连接'重新开始。")
        self.canvas.set_frame(QImage())
        self.canvas.clear_detections()
        self.status_msg_label.setText("连接已断开。")

    def _on_stream_connected(self, connected: bool, message: str) -> None:
        if connected:
            self._connected = True
            self._connecting = False
            self.connect_btn.setText("断开")
            self.connect_btn.setStyleSheet(
                "background-color: #DC2626; color: #FFFFFF; font-weight: bold; border-radius: 6px; padding: 6px 16px; border: none;"
            )
            self.status_pill.setText("已连接")
            self.status_pill.setStyleSheet(
                "background-color: #DCFCE7; color: #16A34A; border: 1px solid #86EFAC; padding: 4px 12px; border-radius: 12px; font-weight: bold;"
            )
            self.status_msg_label.setText(f"视频流已正常接入 ({self.api_client.host}:8767/ws/usb_camera)")

            # Save valid IP
            self.settings["last_ip"] = self.ip_input.text().strip()
            save_settings(self.settings)
        else:
            if not self._connected:
                self.status_msg_label.setText(message)

    # ---------------- Render & Video Stream ----------------

    def _render_tick(self) -> None:
        frame_data = self.stream_receiver.get_latest_frame()
        if frame_data is None:
            return

        jpeg_bytes, _stamp = frame_data

        # Feed frame directly into PC local recorder if recording is active
        if self.recorder.is_recording:
            self.recorder.push_frame(jpeg_bytes)

        # Decode JPEG directly to QImage
        image = QImage.fromData(jpeg_bytes, "JPEG")
        if not image.isNull():
            self._displayed_jpeg = jpeg_bytes
            self._last_frame_image = image
            display_image = self._lab_preview_image if self._lab_preview_enabled and self._lab_preview_image else image
            self.canvas.set_frame(display_image)
            self._rendered_frames += 1

        # Calculate rendered FPS every 1 second
        now = time.monotonic()
        elapsed = now - self._last_fps_calc_time
        if elapsed >= 1.0:
            self._rendered_fps = self._rendered_frames / elapsed
            self._rendered_frames = 0
            self._last_fps_calc_time = now
            self._update_metrics_text()

    def _on_stream_stats(self, fps: float, mbps: float, drops: int) -> None:
        self._received_fps = fps
        self._bitrate_mbps = mbps
        self._dropped_frames += drops
        self._update_metrics_text()

    def _update_metrics_text(self) -> None:
        yolo_str = f"开 ({self._yolo_fps:.1f} FPS, {self._yolo_latency_ms:.0f}ms)" if self._yolo_enabled else "已关闭"
        self.metrics_label.setText(
            f"接收: {self._received_fps:.1f} FPS | "
            f"显示: {self._rendered_fps:.1f} FPS | "
            f"码率: {self._bitrate_mbps:.1f} Mbps | "
            f"YOLO: {yolo_str} | "
            f"分辨率: 1280×720 | "
            f"总丢帧: {self._dropped_frames}"
        )

    # ---------------- YOLO Detection ----------------

    def toggle_yolo(self) -> None:
        new_state = not self._yolo_enabled
        self._yolo_enabled = new_state
        self.yolo_btn.setChecked(new_state)
        self.yolo_btn.setText("关闭 YOLO" if new_state else "开启 YOLO")
        self.settings["yolo_enabled"] = new_state
        save_settings(self.settings)

        if not new_state:
            self.canvas.clear_detections()
            self.yolo_btn.setStyleSheet("background-color: #F1F5F9; color: #64748B; font-weight: bold; border-radius: 6px;")
            self.yolo_status_label.setText("YOLO: 已关闭")
            self.yolo_status_label.setStyleSheet("color: #94A3B8; font-weight: bold;")
        else:
            self.yolo_btn.setStyleSheet("background-color: #10B981; color: #FFFFFF; font-weight: bold; border-radius: 6px; border: none;")
            self.yolo_status_label.setText("YOLO: 启动中...")
            self.yolo_status_label.setStyleSheet("color: #F59E0B; font-weight: bold;")

        if self._connected:
            worker = ApiWorker("set_yolo", self.api_client.set_yolo, new_state)
            worker.signals.finished.connect(self._on_api_finished)
            self.pool.start(worker)

    def _poll_detections_tick(self) -> None:
        if not self._connected or not self._yolo_enabled or self._is_polling_detections:
            return

        self._is_polling_detections = True
        worker = ApiWorker("poll_detections", self.api_client.get_detections)
        worker.signals.finished.connect(self._on_api_finished)
        self.pool.start(worker)

    # ---------------- Capture FPS Selection ----------------

    def set_capture_fps(self, fps: int) -> None:
        self._active_fps = fps
        self.settings["target_fps"] = fps
        save_settings(self.settings)

        for rate, btn in self.fps_buttons.items():
            btn.setChecked(rate == fps)

        if self._connected:
            self.status_msg_label.setText(f"正在设置采样/预览帧率为 {fps} FPS...")
            worker = ApiWorker("set_fps", self.api_client.set_fps, fps)
            worker.signals.finished.connect(self._on_api_finished)
            self.pool.start(worker)

    # ---------------- Recording & Snapshot (PC Local) ----------------

    def toggle_recording(self) -> None:
        if not self.recorder.is_recording:
            if not self._connected:
                QMessageBox.warning(self, "提示", "请先连接视频流后再录像！")
                return
            rec_dir = self.settings.get("record_dir", str(Path.home() / "Videos" / "RDKVisionConsole"))
            out_file = self.recorder.start_recording(rec_dir, fps=self._active_fps)
            self.rec_btn.setText("停止录像")
            self.rec_btn.setStyleSheet(
                "background-color: #DC2626; color: #FFFFFF; font-weight: bold; border-radius: 6px; border: none;"
            )
            self.status_msg_label.setText(f"正在录制到本机: {out_file}")
        else:
            self.recorder.stop_recording()
            self.rec_btn.setText("开始录像")
            self.rec_btn.setStyleSheet(
                "background-color: #FEF2F2; color: #DC2626; border: 1.5px solid #F87171; font-weight: bold; border-radius: 6px;"
            )

    def _on_recording_started(self, path: str) -> None:
        self.canvas.set_recording_state(True, "00:00")

    def _on_recording_progress(self, frames: int, elapsed_sec: float) -> None:
        mins = int(elapsed_sec) // 60
        secs = int(elapsed_sec) % 60
        dur_str = f"{mins:02d}:{secs:02d}"
        self.canvas.set_recording_state(True, dur_str)
        self.status_msg_label.setText(f"● 录像中 [{dur_str}] | 已写入 {frames} 帧 | 目标 {self._active_fps} FPS (本机零负荷录制)")

    def _on_recording_stopped(self, path: str, frames: int, duration: float) -> None:
        self.canvas.set_recording_state(False)
        self.rec_btn.setText("开始录像")
        self.rec_btn.setStyleSheet(
            "background-color: #FEF2F2; color: #DC2626; border: 1.5px solid #F87171; font-weight: bold; border-radius: 6px;"
        )
        self.status_msg_label.setText(f"✔ 录像已安全保存至本机: {path} (共 {frames} 帧, 耗时 {duration:.1f}s)")

    def _on_recorder_error(self, message: str) -> None:
        self.canvas.set_recording_state(False)
        self.rec_btn.setText("开始录像")
        self.rec_btn.setStyleSheet(
            "background-color: #FEF2F2; color: #DC2626; border: 1.5px solid #F87171; font-weight: bold; border-radius: 6px;"
        )
        self.status_msg_label.setText(f"⚠ {message}")

    def _add_click_feedback(self, button: QPushButton) -> None:
        effect = QGraphicsOpacityEffect(button)
        effect.setOpacity(1.0)
        button.setGraphicsEffect(effect)
        animation = QPropertyAnimation(effect, b"opacity", button)
        animation.setDuration(220)
        animation.setStartValue(0.5)
        animation.setEndValue(1.0)
        def animate_press() -> None:
            animation.stop()
            animation.start()
        button.pressed.connect(animate_press)

    def take_snapshot(self) -> None:
        jpeg_bytes = self._displayed_jpeg
        if jpeg_bytes is None:
            QMessageBox.information(self, "提示", "当前没有已显示的视频画面，请连接相机并等待画面后再抓拍。")
            return

        rec_dir = Path(self.settings.get("record_dir", str(Path.home() / "Videos" / "RDKVisionConsole"))) / "Snapshots"
        try:
            self.recorder.save_snapshot(jpeg_bytes, rec_dir)
        except OSError as exc:
            QMessageBox.warning(self, "抓拍失败", f"无法保存到本机目录：{rec_dir}\n{exc}")

    def _on_snapshot_saved(self, path: str) -> None:
        self.status_msg_label.setText(f"📸 抓拍已保存: {path}")

    def open_recordings_dir(self) -> None:
        rec_dir = Path(self.settings.get("record_dir", str(Path.home() / "Videos" / "RDKVisionConsole")))
        rec_dir.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(rec_dir)))

    # ---------------- Fullscreen & Zoom ----------------

    def toggle_fullscreen(self) -> None:
        if self.isFullScreen():
            self.showNormal()
            self.zoom_btn.setText("全屏 (F11)")
        else:
            self.showFullScreen()
            self.zoom_btn.setText("还原 (Esc)")

    def exit_fullscreen(self) -> None:
        if self.isFullScreen():
            self.showNormal()
            self.zoom_btn.setText("全屏 (F11)")

    # ---------------- Periodic Status Check ----------------

    def _periodic_status_check(self) -> None:
        if not self._connected or self._is_polling_status:
            return
        self._is_polling_status = True
        worker = ApiWorker("status_check", self.api_client.get_status)
        worker.signals.finished.connect(self._on_api_finished)
        self.pool.start(worker)

    # ---------------- API Callback Dispatcher ----------------

    def _on_api_finished(self, tag: str, result: Any, error: str) -> None:
        if tag == "connect_handshake":
            self._connecting = False
            if error:
                self.disconnect_board()
                self.status_msg_label.setText(f"连接失败: {error}")
            else:
                self.status_msg_label.setText("握手完成，正在启动视频流接收线程...")
                self.stream_receiver.start()

        elif tag == "poll_detections":
            self._is_polling_detections = False
            if result and isinstance(result, dict) and self._yolo_enabled:
                self._latest_detection_data = result
                status = result.get("status", "")
                detections = result.get("detections", [])
                self._yolo_latency_ms = float(result.get("age_ms", 0.0))

                # Calculate real YOLO inference FPS from sequence and monotonic timestamp
                try:
                    seq = int(result.get("inference_sequence", 0))
                    stamp = float(result.get("updated_monotonic", 0.0))
                    if seq > 0 and stamp > 0:
                        if self._last_inference_sequence is None or seq < self._last_inference_sequence:
                            self._inference_samples.clear()
                            self._inference_samples.append((seq, stamp))
                            self._last_inference_sequence = seq
                        elif seq > self._last_inference_sequence:
                            self._inference_samples.append((seq, stamp))
                            self._last_inference_sequence = seq

                        cutoff = stamp - 1.5
                        while len(self._inference_samples) > 2 and self._inference_samples[0][1] < cutoff:
                            self._inference_samples.popleft()

                        if len(self._inference_samples) >= 2:
                            first_seq, first_t = self._inference_samples[0]
                            last_seq, last_t = self._inference_samples[-1]
                            dt = last_t - first_t
                            if dt >= 0.4 and last_seq > first_seq:
                                self._yolo_fps = (last_seq - first_seq) / dt
                except Exception:
                    pass

                highlight = None
                try:
                    if status == 'running' and 0 <= float(result.get('age_ms', 10000)) <= 750:
                        highlight = selected_detection(self.api_client.host, detections, result.get('width'), result.get('height'))
                except (TypeError, ValueError):
                    pass
                self.canvas.set_detections(detections, highlight)
                fps_text = f"{self._yolo_fps:.1f} FPS" if self._yolo_fps > 0 else "计算中..."
                self.yolo_status_label.setText(f"YOLO: {status} ({fps_text})")
                self.yolo_status_label.setStyleSheet("color: #10b981; font-weight: bold;")
                self._update_metrics_text()
            elif not self._yolo_enabled:
                self._latest_detection_data = None
                self.canvas.clear_detections()
                self._inference_samples.clear()
                self._last_inference_sequence = None
                self._yolo_fps = 0.0
                self._update_metrics_text()

        elif tag == "set_fps":
            if error:
                self.status_msg_label.setText(f"切换帧率失败: {error}")
            else:
                self.status_msg_label.setText(f"帧率已成功切换为 {self._active_fps} FPS")

        elif tag == "set_yolo":
            if error:
                self.status_msg_label.setText(f"切换 YOLO 状态失败: {error}")
            else:
                state_str = "开启" if self._yolo_enabled else "关闭"
                self.status_msg_label.setText(f"YOLO 已成功{state_str}")

        elif tag == "status_check":
            self._is_polling_status = False

    def closeEvent(self, event) -> None:  # noqa: N802
        self.stream_receiver.stop()
        if self.recorder.is_recording:
            self.recorder.stop_recording()
        super().closeEvent(event)
