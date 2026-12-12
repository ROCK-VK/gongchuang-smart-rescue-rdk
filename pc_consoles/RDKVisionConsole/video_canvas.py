"""Custom high-performance video canvas with antialiased YOLO detection overlays."""

from __future__ import annotations

import time
from typing import Any

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen
from PySide6.QtWidgets import QSizePolicy, QWidget


CLASS_COLOR_MAP = {
    "GREEN": QColor("#2ecc71"),
    "BLACK": QColor("#e0e0e0"),
    "ORANGE": QColor("#f39c12"),
    "BLUE": QColor("#3498db"),
    "SAFE_RED": QColor("#e74c3c"),
    "SAFE_BLUE": QColor("#2980b9"),
    "CENTER": QColor("#f1c40f"),
    "Center": QColor("#f1c40f"),
    "MIDDLE": QColor("#34495e"),
    "Departure": QColor("#9b59b6"),
}

DEFAULT_PALETTE = [
    QColor("#2ecc71"),
    QColor("#f39c12"),
    QColor("#3498db"),
    QColor("#e74c3c"),
    QColor("#9b59b6"),
    QColor("#1abc9c"),
    QColor("#e67e22"),
]


class VideoCanvas(QWidget):
    double_clicked = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(100, 100)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setStyleSheet("background-color: #F8FAFC; border: 1px solid #CBD5E1; border-radius: 8px;")

        self._image: QImage | None = None
        self._detections: list[dict[str, Any]] = []
        self._highlight_index = None
        self._held_target = None
        self._highlight_until = 0.0
        self._recording = False
        self._rec_duration_str = ""
        self._rec_blink_state = True
        self._last_blink_time = time.monotonic()
        self._placeholder_text = "等待 USB 摄像头画面 (1280×720 MJPEG)..."

    def set_frame(self, image: QImage) -> None:
        self._image = image
        self.update()

    def set_detections(self, detections: list[dict[str, Any]], highlight_index=None) -> None:
        self._detections = detections
        self._highlight_index = highlight_index
        self._held_target = highlight_index if isinstance(highlight_index, dict) else None
        self._highlight_until = time.monotonic() + 1.0
        self.update()

    def clear_detections(self) -> None:
        if self._detections:
            self._detections = []
            self.update()

    def set_recording_state(self, recording: bool, duration_str: str = "") -> None:
        self._recording = recording
        self._rec_duration_str = duration_str
        now = time.monotonic()
        if now - self._last_blink_time >= 0.5:
            self._rec_blink_state = not self._rec_blink_state
            self._last_blink_time = now
        self.update()

    def set_placeholder(self, text: str) -> None:
        self._placeholder_text = text
        self.update()

    def mouseDoubleClickEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            self.double_clicked.emit()
        super().mouseDoubleClickEvent(event)

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

        canvas_width = self.width()
        canvas_height = self.height()

        if self._image is None or self._image.isNull():
            # Draw crisp light background & placeholder text
            painter.fillRect(0, 0, canvas_width, canvas_height, QColor("#F8FAFC"))
            painter.setPen(QColor("#64748B"))
            font = QFont("Microsoft YaHei", 12)
            font.setBold(True)
            painter.setFont(font)
            painter.drawText(
                self.rect(),
                Qt.AlignmentFlag.AlignCenter,
                self._placeholder_text,
            )
            return

        # Draw monitor frame background when video is active
        painter.fillRect(0, 0, canvas_width, canvas_height, QColor("#0F172A"))

        img_w = self._image.width()
        img_h = self._image.height()

        # Calculate aspect-ratio preserving target rect (letterbox/pillarbox)
        scale = min(canvas_width / img_w, canvas_height / img_h)
        target_w = img_w * scale
        target_h = img_h * scale
        target_x = (canvas_width - target_w) / 2.0
        target_y = (canvas_height - target_h) / 2.0
        target_rect = QRectF(target_x, target_y, target_w, target_h)

        # Draw scaled video frame
        painter.drawImage(target_rect, self._image)

        # Draw YOLO detections
        if self._detections:
            scale_x = target_w / img_w
            scale_y = target_h / img_h

            label_font = QFont("Segoe UI", 9)
            label_font.setBold(True)
            painter.setFont(label_font)

            for index, det in enumerate(self._detections):
                box = det.get("box")
                if not isinstance(box, (list, tuple)) or len(box) != 4:
                    continue

                x1, y1, x2, y2 = (float(v) for v in box)
                rect_x = target_x + x1 * scale_x
                rect_y = target_y + y1 * scale_y
                rect_w = max(2.0, (x2 - x1) * scale_x)
                rect_h = max(2.0, (y2 - y1) * scale_y)

                class_name = str(det.get("class_name", "")).upper()
                class_id = int(det.get("class_id", 0))
                conf = float(det.get("confidence", 0.0))

                # Color selection
                color = CLASS_COLOR_MAP.get(class_name, DEFAULT_PALETTE[class_id % len(DEFAULT_PALETTE)])

                # Draw bounding box
                painter.setPen(QPen(color, 2.0))
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawRect(QRectF(rect_x, rect_y, rect_w, rect_h))
                highlighted = index == self._highlight_index and time.monotonic() < self._highlight_until
                if highlighted:
                    painter.setPen(QPen(QColor('#ffffff'), 6.0))
                    painter.drawRect(QRectF(rect_x, rect_y, rect_w, rect_h))
                    painter.setPen(QPen(QColor('#ffcf33'), 3.0))
                    painter.drawRect(QRectF(rect_x, rect_y, rect_w, rect_h))

                # Draw class label badge
                label_text = f"{'TARGET ' if highlighted else ''}{class_name if class_name else class_id} {conf:.2f}"
                text_metrics = painter.fontMetrics()
                text_w = text_metrics.horizontalAdvance(label_text) + 8
                text_h = text_metrics.height() + 4

                badge_y = rect_y - text_h
                if badge_y < target_y:
                    badge_y = rect_y

                badge_rect = QRectF(rect_x, badge_y, text_w, text_h)
                badge_bg = QColor(color)
                badge_bg.setAlpha(200)
                painter.fillRect(badge_rect, badge_bg)

                painter.setPen(QColor("#ffffff") if color.lightness() < 160 else QColor("#111821"))
                painter.drawText(
                    badge_rect,
                    Qt.AlignmentFlag.AlignCenter,
                    label_text,
                )

        if self._held_target is not None and time.monotonic() < self._highlight_until:
            box = self._held_target.get('box')
            if isinstance(box, (list, tuple)) and len(box) == 4:
                x1, y1, x2, y2 = (float(value) for value in box)
                rect = QRectF(target_x + x1 * target_w / img_w,
                              target_y + y1 * target_h / img_h,
                              max(2.0, (x2 - x1) * target_w / img_w),
                              max(2.0, (y2 - y1) * target_h / img_h))
                painter.setPen(QPen(QColor('#ffcf33'), 3.0, Qt.PenStyle.DashLine))
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawRect(rect)
                label = f"TARGET HOLD {str(self._held_target.get('class_name', '')).upper()}"
                font = QFont("Segoe UI", 9)
                font.setBold(True)
                painter.setFont(font)
                badge_h = painter.fontMetrics().height() + 6
                badge_w = painter.fontMetrics().horizontalAdvance(label) + 12
                badge_y = max(target_y, rect.top() - badge_h)
                badge = QRectF(rect.left(), badge_y, badge_w, badge_h)
                painter.fillRect(badge, QColor('#9a6700'))
                painter.setPen(QColor('#ffffff'))
                painter.drawText(badge, Qt.AlignmentFlag.AlignCenter, label)

        # Draw Recording Indicator Badge if active
        if self._recording:
            rec_font = QFont("Segoe UI", 10)
            rec_font.setBold(True)
            painter.setFont(rec_font)

            rec_text = f"REC  {self._rec_duration_str}"
            badge_w = 120
            badge_h = 28
            badge_x = target_x + 12
            badge_y = target_y + 12
            rec_rect = QRectF(badge_x, badge_y, badge_w, badge_h)

            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(0, 0, 0, 160))
            painter.drawRoundedRect(rec_rect, 6, 6)

            # Red blinking dot
            if self._rec_blink_state:
                painter.setBrush(QColor("#e74c3c"))
                painter.drawEllipse(QPointF(badge_x + 16, badge_y + 14), 5, 5)

            painter.setPen(QColor("#ffffff"))
            painter.drawText(
                QRectF(badge_x + 28, badge_y, badge_w - 28, badge_h),
                Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                self._rec_duration_str or "00:00",
            )
