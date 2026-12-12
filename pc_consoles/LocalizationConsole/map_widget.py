"""High-precision 3m x 3m vector map widget matching the classic LocalizationMonitor style.

Features:
- Exact color scheme and geometry from LocalizationMonitor / appsettings.json:
  * Field base plate: #FFFEFC with #252525 border.
  * Start zones: #E800D7 (magenta) with bold white numbers 1-4.
  * Center point: Center (1500, 1500) dedicated start anchor zone.
  * Upper safe zone: #7000A5 border, #F11C16 materials/casualties zones.
  * Bottom safe zone: #7000A5 border, #08BCE8 materials/casualties zones.
  * Speed bumps: 24 white bars (#FFFFFF with #333333 stroke).
  * Vehicle: #20AD6C green body, #0A5D40 border, nose triangle, orange camera ray.
  * Trajectory: #1571B8 blue smooth vector path.
  * Target point: #CB4A0F orange crosshair.
  * Canvas background: #FFFFFF.
- 4 Start Zones + 1 Center Point anchor selection.
- Heading selection (0°, 90°, 180°, 270° or arbitrary degree).
"""

from __future__ import annotations

import math
import time
from collections import deque
from typing import Any

from PySide6.QtCore import QPointF, QRectF, Qt, Signal, QTimer
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QPainter,
    QPainterPath,
    QPen,
    QPolygonF,
)
from PySide6.QtWidgets import QToolTip, QWidget

# 3000mm x 3000mm field definitions
FIELD_SIZE_MM = 3000.0

START_ZONES: dict[int, dict[str, Any]] = {
    1: {"name": "1号出发区 (左上)", "x": 150.0, "y": 2850.0, "init_yaw_deg": 0.0},
    2: {"name": "2号出发区 (右上)", "x": 2850.0, "y": 2850.0, "init_yaw_deg": 180.0},
    3: {"name": "3号出发区 (左下)", "x": 150.0, "y": 150.0, "init_yaw_deg": 0.0},
    4: {"name": "4号出发区 (右下)", "x": 2850.0, "y": 150.0, "init_yaw_deg": 180.0},
    5: {"name": "场地中心点 (中央)", "x": 1500.0, "y": 1500.0, "init_yaw_deg": 0.0},
}

# 24 Speed bumps matching appsettings.json exactly
SPEED_BUMPS = [
    # Zone 4 up
    {"x": 2700, "y": 350, "w": 300, "h": 60},
    {"x": 2700, "y": 460, "w": 300, "h": 60},
    {"x": 2700, "y": 570, "w": 300, "h": 60},
    # Zone 1 right
    {"x": 350, "y": 2700, "w": 60, "h": 300},
    {"x": 460, "y": 2700, "w": 60, "h": 300},
    {"x": 570, "y": 2700, "w": 60, "h": 300},
    # Zone 2 left
    {"x": 2590, "y": 2700, "w": 60, "h": 300},
    {"x": 2480, "y": 2700, "w": 60, "h": 300},
    {"x": 2370, "y": 2700, "w": 60, "h": 300},
    # Zone 3 right
    {"x": 350, "y": 0, "w": 60, "h": 300},
    {"x": 460, "y": 0, "w": 60, "h": 300},
    {"x": 570, "y": 0, "w": 60, "h": 300},
    # Zone 4 left
    {"x": 2590, "y": 0, "w": 60, "h": 300},
    {"x": 2480, "y": 0, "w": 60, "h": 300},
    {"x": 2370, "y": 0, "w": 60, "h": 300},
    # Zone 1 down
    {"x": 0, "y": 2590, "w": 300, "h": 60},
    {"x": 0, "y": 2480, "w": 300, "h": 60},
    {"x": 0, "y": 2370, "w": 300, "h": 60},
    # Zone 2 down
    {"x": 2700, "y": 2590, "w": 300, "h": 60},
    {"x": 2700, "y": 2480, "w": 300, "h": 60},
    {"x": 2700, "y": 2370, "w": 300, "h": 60},
    # Zone 3 up
    {"x": 0, "y": 350, "w": 300, "h": 60},
    {"x": 0, "y": 460, "w": 300, "h": 60},
    {"x": 0, "y": 570, "w": 300, "h": 60},
]


class MapWidget(QWidget):
    """3m x 3m interactive field canvas restored to classic LocalizationMonitor aesthetics."""

    anchor_changed = Signal(int, float, float, float)  # zone_id, anchor_x, anchor_y, heading_deg

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setMinimumSize(100, 100)
        self.setMouseTracking(True)

        # Selected Map Anchor (Zone + Initial Heading)
        self.active_zone_id = 1
        self.anchor_x_mm = START_ZONES[1]["x"]
        self.anchor_y_mm = START_ZONES[1]["y"]
        self.anchor_yaw_deg = START_ZONES[1]["init_yaw_deg"]

        # Local Odometry Anchor Point (values of local odometry at the anchor point)
        self.local_origin_x = 0.0
        self.local_origin_y = 0.0
        self.local_origin_yaw = 0.0
        self.is_anchored = False
        self._global_odom_mode = False
        self._odom_coordinate_mode_known = False
        self._local_frame_reanchor_pending = False
        self.has_received_pose = False

        # Current Robot Pose in STM32 Local Frame (+X forward, +Y right,
        # clockwise-positive relative yaw).
        self.local_x_mm = 0.0
        self.local_y_mm = 0.0
        self.local_yaw_deg = 0.0
        self.pose_valid = False

        # Current Robot Pose in Map Global Frame (X: 0~3000, Y: 0~3000)
        self.map_x_mm = self.anchor_x_mm
        self.map_y_mm = self.anchor_y_mm
        self.map_yaw_deg = self.anchor_yaw_deg

        # Trajectory history
        self.trajectory: deque[tuple[float, float]] = deque(maxlen=6000)
        self.show_trajectory: bool = True
        self.gripper_state = "unknown"  # 协议动作推断，非舵机实测位置
        self._gripper_angle_fraction = 0.0  # closed=0, retracted=1
        self._gripper_animation_start = None
        self._gripper_animation_from = 0.0
        self._gripper_animation_to = 0.0
        self._gripper_timer = QTimer(self)
        self._gripper_timer.setInterval(16)
        self._gripper_timer.timeout.connect(self._advance_gripper_animation)

        # Drawing geometry cache
        self._margin = 24.0

    def _advance_gripper_animation(self, now=None) -> None:
        if self._gripper_animation_start is None:
            return
        if now is None:
            now = time.monotonic()
        progress = max(0.0, min(1.0, (now - self._gripper_animation_start) / 0.8))
        self._gripper_angle_fraction = (self._gripper_animation_from +
            (self._gripper_animation_to - self._gripper_animation_from) * progress)
        if progress >= 1.0:
            self._gripper_timer.stop()
            self._gripper_animation_start = None
        self.update()

    def set_gripper_state(self, state: str) -> None:
        if state not in ('retracted', 'closed', 'unknown'):
            raise ValueError('invalid gripper state')
        if state == self.gripper_state:
            return  # Periodic identical feedback must not restart the animation.
        now = time.monotonic()
        self._advance_gripper_animation(now)
        previous = self.gripper_state
        self.gripper_state = state
        self._gripper_timer.stop()
        self._gripper_animation_start = None
        if state == 'unknown':
            self.update()
            return
        destination = 1.0 if state == 'retracted' else 0.0
        if previous == 'unknown':
            self._gripper_angle_fraction = destination
        else:
            self._gripper_animation_from = self._gripper_angle_fraction
            self._gripper_animation_to = destination
            self._gripper_animation_start = now
            self._gripper_timer.start()
        self.update()

    def set_start_zone(self, zone_id: int) -> None:
        """Switch active start zone (1..5), keeping or updating heading."""
        if zone_id in START_ZONES:
            default_heading = START_ZONES[zone_id]["init_yaw_deg"]
            self.set_start_zone_and_heading(zone_id, default_heading)

    def set_start_zone_and_heading(self, zone_id: int, heading_deg: float) -> None:
        """Set both start zone and heading, updating anchor pose and transforming coordinates."""
        if zone_id in START_ZONES:
            self.active_zone_id = zone_id
            self.anchor_x_mm = START_ZONES[zone_id]["x"]
            self.anchor_y_mm = START_ZONES[zone_id]["y"]

        self.anchor_yaw_deg = float(heading_deg) % 360.0
        if self.anchor_yaw_deg < 0:
            self.anchor_yaw_deg += 360.0

        if self._global_odom_mode:
            # The STM32 is already publishing field coordinates. Choosing a
            # start-zone display preset must not reinterpret them as local ODOM.
            if self.has_received_pose and self.pose_valid:
                self.map_x_mm = self.local_x_mm
                self.map_y_mm = self.local_y_mm
                self.map_yaw_deg = self.local_yaw_deg % 360.0
        elif self.has_received_pose:
            self.anchor_to_current()
            self.map_x_mm, self.map_y_mm, self.map_yaw_deg = self.local_to_map(
                self.local_x_mm, self.local_y_mm, self.local_yaw_deg
            )
        else:
            self.map_x_mm = self.anchor_x_mm
            self.map_y_mm = self.anchor_y_mm
            self.map_yaw_deg = self.anchor_yaw_deg

        self.anchor_changed.emit(self.active_zone_id, self.anchor_x_mm, self.anchor_y_mm, self.anchor_yaw_deg)
        self.update()

    def set_odom_coordinate_mode(self, field_global: bool, x_mm: float, y_mm: float,
                                 yaw_deg: float, valid: bool) -> None:
        """Apply the coordinate-frame bit carried by newer 0x80 ODOM frames."""
        self._odom_coordinate_mode_known = True
        if field_global:
            self._global_odom_mode = True
            self._local_frame_reanchor_pending = False
            return

        if self._global_odom_mode:
            self._global_odom_mode = False
            self._local_frame_reanchor_pending = True
        if not self._local_frame_reanchor_pending or not valid:
            return
        if not all(math.isfinite(float(value)) for value in (x_mm, y_mm, yaw_deg)):
            return

        # The RDK/STM32 frame restarted and resumed local ODOM. Preserve the
        # last known field pose as the new local-frame origin to avoid a jump.
        self.anchor_x_mm = self.map_x_mm
        self.anchor_y_mm = self.map_y_mm
        self.anchor_yaw_deg = self.map_yaw_deg
        self.local_origin_x = float(x_mm)
        self.local_origin_y = float(y_mm)
        self.local_origin_yaw = float(yaw_deg)
        self.is_anchored = True
        self._local_frame_reanchor_pending = False

    def set_heading(self, heading_deg: float) -> None:
        """Update initial heading angle only."""
        self.set_start_zone_and_heading(self.active_zone_id, heading_deg)

    def anchor_to_current(self) -> None:
        """Anchor the current robot position to the selected start zone and heading."""
        # Store current local position as origin
        self.local_origin_x = self.local_x_mm
        self.local_origin_y = self.local_y_mm
        self.local_origin_yaw = self.local_yaw_deg
        self.is_anchored = True
        self.trajectory.clear()
        if self.has_received_pose:
            self.trajectory.append((self.anchor_x_mm, self.anchor_y_mm))
        self.update()

    def reset_anchor(self) -> None:
        """Reset anchor to origin (0, 0, 0)."""
        self._global_odom_mode = False
        self._odom_coordinate_mode_known = False
        self._local_frame_reanchor_pending = False
        self.local_origin_x = 0.0
        self.local_origin_y = 0.0
        self.local_origin_yaw = 0.0
        self.is_anchored = False
        self.trajectory.clear()
        self.update()

    def set_relocalized_pose(self, x_mm: float, y_mm: float, yaw_deg: float,
                             zone_id: int = 5) -> None:
        """Use STM32's acknowledged field-global pose directly after RELOCALIZE_POSE."""
        values = (float(x_mm), float(y_mm), float(yaw_deg))
        if not all(math.isfinite(v) for v in values):
            raise ValueError('重定位坐标必须是有限数值')
        x_mm, y_mm, yaw_deg = values
        if not (0.0 <= x_mm <= FIELD_SIZE_MM and 0.0 <= y_mm <= FIELD_SIZE_MM):
            raise ValueError('重定位坐标超出场地范围')
        self._global_odom_mode = True
        self._odom_coordinate_mode_known = True
        self._local_frame_reanchor_pending = False
        self.active_zone_id = zone_id if zone_id in START_ZONES else 5
        self.anchor_x_mm = x_mm
        self.anchor_y_mm = y_mm
        self.anchor_yaw_deg = yaw_deg % 360.0
        self.local_origin_x = x_mm
        self.local_origin_y = y_mm
        self.local_origin_yaw = self.anchor_yaw_deg
        self.local_x_mm = x_mm
        self.local_y_mm = y_mm
        self.local_yaw_deg = self.anchor_yaw_deg
        self.is_anchored = True
        self.has_received_pose = True
        self.pose_valid = True
        self.map_x_mm = x_mm
        self.map_y_mm = y_mm
        self.map_yaw_deg = self.anchor_yaw_deg
        self.trajectory.clear()
        self.trajectory.append((x_mm, y_mm))
        self.anchor_changed.emit(self.active_zone_id, self.anchor_x_mm, self.anchor_y_mm, self.anchor_yaw_deg)
        self.update()

    def update_robot_pose(self, x_mm: float, y_mm: float, yaw_deg: float, valid: bool) -> None:
        """Receive telemetry odometry from STM32 and update display/trajectory."""
        self.has_received_pose = True
        valid = bool(valid) and all(math.isfinite(v) for v in (x_mm, y_mm, yaw_deg))
        self.pose_valid = valid
        if not valid:
            # Invalid ODOM payloads may carry zero placeholders. Keep the last
            # known position so they cannot erase an acknowledged relocation.
            self.update()
            return

        self.local_x_mm = x_mm
        self.local_y_mm = y_mm
        self.local_yaw_deg = yaw_deg

        if self._global_odom_mode:
            self.is_anchored = True
            self.map_x_mm = x_mm
            self.map_y_mm = y_mm
            self.map_yaw_deg = yaw_deg % 360.0
            if not self.trajectory or math.hypot(x_mm - self.trajectory[-1][0], y_mm - self.trajectory[-1][1]) >= 6.0:
                self.trajectory.append((x_mm, y_mm))
            self.update()
            return

        # Auto-anchor on very first pose
        if not self.is_anchored:
            self.anchor_to_current()

        # Transform to map global frame
        mx, my, myaw = self.local_to_map(x_mm, y_mm, yaw_deg)
        self.map_x_mm = mx
        self.map_y_mm = my
        self.map_yaw_deg = myaw

        # Append to trajectory if moved >= 6 mm
        if not self.trajectory:
            self.trajectory.append((mx, my))
        else:
            last_mx, last_my = self.trajectory[-1]
            if math.hypot(mx - last_mx, my - last_my) >= 6.0:
                self.trajectory.append((mx, my))

        self.update()

    def clear_trajectory(self) -> None:
        self.trajectory.clear()
        if self.has_received_pose:
            self.trajectory.append((self.map_x_mm, self.map_y_mm))
        self.update()

    def set_show_trajectory(self, show: bool) -> None:
        self.show_trajectory = show
        self.update()

    def local_to_map(self, lx: float, ly: float, lyaw: float) -> tuple[float, float, float]:
        """Convert local (+X forward, +Y right) odometry into the established map frame."""
        if self._global_odom_mode:
            return float(lx), float(ly), float(lyaw) % 360.0
        if self.is_anchored:
            delta_x = lx - self.local_origin_x
            delta_y = ly - self.local_origin_y
            delta_yaw = lyaw - self.local_origin_yaw
        else:
            delta_x = lx
            delta_y = ly
            delta_yaw = lyaw

        # Preserve the established map transform: map yaw is counter-clockwise
        # from +X, while the STM32 local heading increment is clockwise.
        frame_yaw = self.anchor_yaw_deg + (self.local_origin_yaw if self.is_anchored else 0.0)
        rad = math.radians(frame_yaw)
        cos_a = math.cos(rad)
        sin_a = math.sin(rad)
        mx = self.anchor_x_mm + cos_a * delta_x + sin_a * delta_y
        my = self.anchor_y_mm + sin_a * delta_x - cos_a * delta_y

        myaw = (self.anchor_yaw_deg - delta_yaw) % 360.0
        if myaw < 0.0:
            myaw += 360.0
        return mx, my, myaw

    def map_to_local(self, mx: float, my: float) -> tuple[float, float]:
        """Convert Field Global (X, Y) to STM32 Local (+X forward, +Y right)."""
        if self._global_odom_mode:
            return float(mx), float(my)
        dmx = mx - self.anchor_x_mm
        dmy = my - self.anchor_y_mm

        frame_yaw = self.anchor_yaw_deg + (self.local_origin_yaw if self.is_anchored else 0.0)
        rad = math.radians(frame_yaw)
        cos_a = math.cos(rad)
        sin_a = math.sin(rad)

        # Inverse of the established forward/right -> field XY transform.
        delta_x = cos_a * dmx + sin_a * dmy
        delta_y = sin_a * dmx - cos_a * dmy

        if self.is_anchored:
            stm32_x = self.local_origin_x + delta_x
            stm32_y = self.local_origin_y + delta_y
        else:
            stm32_x = delta_x
            stm32_y = delta_y
        return stm32_x, stm32_y

    def _to_screen_coords(self, mm_x: float, mm_y: float) -> QPointF:
        """Map 3000x3000mm to widget rect."""
        w = self.width() - 2 * self._margin
        h = self.height() - 2 * self._margin
        side = min(w, h)
        offset_x = self._margin + (w - side) / 2.0
        offset_y = self._margin + (h - side) / 2.0

        sx = offset_x + (mm_x / FIELD_SIZE_MM) * side
        sy = offset_y + ((FIELD_SIZE_MM - mm_y) / FIELD_SIZE_MM) * side
        return QPointF(sx, sy)

    def _from_screen_coords(self, pt: QPointF) -> tuple[float, float] | None:
        w = self.width() - 2 * self._margin
        h = self.height() - 2 * self._margin
        side = min(w, h)
        offset_x = self._margin + (w - side) / 2.0
        offset_y = self._margin + (h - side) / 2.0

        if not (offset_x <= pt.x() <= offset_x + side and offset_y <= pt.y() <= offset_y + side):
            return None

        mm_x = ((pt.x() - offset_x) / side) * FIELD_SIZE_MM
        mm_y = FIELD_SIZE_MM - (((pt.y() - offset_y) / side) * FIELD_SIZE_MM)
        return mm_x, mm_y

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)

        # 1. Canvas background: Pure White
        painter.fillRect(self.rect(), QColor("#FFFFFF"))

        # Screen boundary
        top_left = self._to_screen_coords(0, FIELD_SIZE_MM)
        bottom_right = self._to_screen_coords(FIELD_SIZE_MM, 0)
        field_rect = QRectF(top_left, bottom_right)
        scale = field_rect.width() / FIELD_SIZE_MM

        # 2. Field base plate: #FFFEFC, stroke: #252525, 2px
        painter.setPen(QPen(QColor("#252525"), max(1.5, 2.0 * scale)))
        painter.setBrush(QBrush(QColor("#FFFEFC")))
        painter.drawRect(field_rect)

        # 3. Center crosshairs (DashDot, #69717C)
        center_pen = QPen(QColor("#69717C"), 1, Qt.DashDotLine)
        painter.setPen(center_pen)
        painter.drawLine(self._to_screen_coords(FIELD_SIZE_MM / 2, 0), self._to_screen_coords(FIELD_SIZE_MM / 2, FIELD_SIZE_MM))
        painter.drawLine(self._to_screen_coords(0, FIELD_SIZE_MM / 2), self._to_screen_coords(FIELD_SIZE_MM, FIELD_SIZE_MM / 2))

        # Light 500mm grid lines
        grid_pen = QPen(QColor("#E5E7EB"), 1, Qt.DashLine)
        painter.setPen(grid_pen)
        for g in (500, 1000, 2000, 2500):
            painter.drawLine(self._to_screen_coords(g, 0), self._to_screen_coords(g, FIELD_SIZE_MM))
            painter.drawLine(self._to_screen_coords(0, g), self._to_screen_coords(FIELD_SIZE_MM, g))

        # 4. Speed bumps: 24 bars (#FFFFFF, stroke: #333333, 1px)
        painter.setPen(QPen(QColor("#333333"), 1))
        painter.setBrush(QBrush(QColor("#FFFFFF")))
        for b in SPEED_BUMPS:
            tl = self._to_screen_coords(b["x"], b["y"] + b["h"])
            br = self._to_screen_coords(b["x"] + b["w"], b["y"])
            painter.drawRect(QRectF(tl, br))

        # 5. Upper Safe Zone (Y: 2640~3000, X: 1170~1830)
        u_border_tl = self._to_screen_coords(1170, 3000)
        u_border_br = self._to_screen_coords(1830, 2640)
        painter.setPen(QPen(QColor("#252525"), 2))
        painter.setBrush(QBrush(QColor("#7000A5")))
        painter.drawRect(QRectF(u_border_tl, u_border_br))

        # Upper Materials (物资区): X: 1200~1500, Y: 2670~2970, Fill: #F11C16
        um_tl = self._to_screen_coords(1200, 2970)
        um_br = self._to_screen_coords(1500, 2670)
        painter.setPen(QPen(QColor("#222222"), 1.5))
        painter.setBrush(QBrush(QColor("#F11C16")))
        painter.drawRect(QRectF(um_tl, um_br))

        # Upper Casualties (伤员区): X: 1500~1800, Y: 2670~2970, Fill: #F11C16
        uc_tl = self._to_screen_coords(1500, 2970)
        uc_br = self._to_screen_coords(1800, 2670)
        painter.setPen(QPen(QColor("#222222"), 1.5))
        painter.setBrush(QBrush(QColor("#F11C16")))
        painter.drawRect(QRectF(uc_tl, uc_br))

        # 6. Bottom Safe Zone (Y: 0~360, X: 1170~1830)
        b_border_tl = self._to_screen_coords(1170, 360)
        b_border_br = self._to_screen_coords(1830, 0)
        painter.setPen(QPen(QColor("#252525"), 2))
        painter.setBrush(QBrush(QColor("#7000A5")))
        painter.drawRect(QRectF(b_border_tl, b_border_br))

        # Bottom Casualties (伤员区 - Left): X: 1200~1500, Y: 30~330, Fill: #08BCE8
        bc_tl = self._to_screen_coords(1200, 330)
        bc_br = self._to_screen_coords(1500, 30)
        painter.setPen(QPen(QColor("#222222"), 1.5))
        painter.setBrush(QBrush(QColor("#08BCE8")))
        painter.drawRect(QRectF(bc_tl, bc_br))

        # Bottom Materials (物资区 - Right): X: 1500~1800, Y: 30~330, Fill: #08BCE8
        bm_tl = self._to_screen_coords(1500, 330)
        bm_br = self._to_screen_coords(1800, 30)
        painter.setPen(QPen(QColor("#222222"), 1.5))
        painter.setBrush(QBrush(QColor("#08BCE8")))
        painter.drawRect(QRectF(bm_tl, bm_br))

        # Zone Labels
        label_font = QFont("Microsoft YaHei", 9, QFont.Bold)
        painter.setFont(label_font)
        painter.setPen(QPen(QColor("#FFFFFF")))
        painter.drawText(QRectF(um_tl, um_br), Qt.AlignCenter, "物资区")
        painter.drawText(QRectF(uc_tl, uc_br), Qt.AlignCenter, "伤员区")
        painter.setPen(QPen(QColor("#111827")))
        painter.drawText(QRectF(bc_tl, bc_br), Qt.AlignCenter, "伤员区")
        painter.drawText(QRectF(bm_tl, bm_br), Qt.AlignCenter, "物资区")

        # 7. Start Zones (1-4): 300x300mm, Fill: #E800D7 (Magenta), Stroke: Black
        for zid in (1, 2, 3, 4):
            z = START_ZONES[zid]
            ztl = self._to_screen_coords(z["x"] - 150, z["y"] + 150)
            zbr = self._to_screen_coords(z["x"] + 150, z["y"] - 150)
            is_active = (zid == self.active_zone_id)

            painter.setPen(QPen(QColor("#000000"), max(1.2, 1.5 * scale)))
            painter.setBrush(QBrush(QColor(232, 0, 215, 235)))
            painter.drawRect(QRectF(ztl, zbr))

            # Active start zone indicator border (teal #087F8C)
            if is_active:
                painter.setPen(QPen(QColor("#087F8C"), 3.5))
                painter.setBrush(Qt.NoBrush)
                painter.drawRect(QRectF(ztl.x() - 3, ztl.y() - 3, (zbr.x() - ztl.x()) + 6, (zbr.y() - ztl.y()) + 6))

            # Number in bold White
            num_size = max(14, int(150 * scale * 0.48))
            painter.setFont(QFont("Arial", num_size, QFont.Bold))
            painter.setPen(QPen(QColor("#FFFFFF")))
            painter.drawText(QRectF(ztl, zbr), Qt.AlignCenter, str(zid))

        # 10. Trajectory Line: #1571B8 (Blue, 2.5px smooth path)
        if self.show_trajectory and len(self.trajectory) > 1:
            traj_pen = QPen(QColor(21, 113, 184, 235), 2.5, Qt.SolidLine)
            painter.setPen(traj_pen)
            painter.setBrush(Qt.NoBrush)
            path = QPainterPath()
            pts = list(self.trajectory)
            path.moveTo(self._to_screen_coords(*pts[0]))
            for pt in pts[1:]:
                path.lineTo(self._to_screen_coords(*pt))
            painter.drawPath(path)

        painter.setFont(QFont("Microsoft YaHei", 8))
        painter.setPen(QPen(QColor("#495D6C")))
        claw_label = {
            'big_open': '大张（动作反馈）',
            'small_open': '小张（动作反馈）',
            'retracted': '收起（动作反馈）',
            'closed': '闭合（动作反馈）',
            'unknown': '未知',
        }.get(self.gripper_state, '未知')
        painter.drawText(QPointF(field_rect.left()+8, field_rect.top()-5), '爪子：' + claw_label)

        # 12. Vehicle: C is the measured three-wheel / odometry reference
        if not self.has_received_pose:
            # Draw preview vehicle at selected start zone
            self._draw_vehicle(
                painter,
                scale=scale,
                world_x=self.anchor_x_mm,
                world_y=self.anchor_y_mm,
                heading_deg=self.anchor_yaw_deg,
                preview=True,
            )
            preview_pt = self._to_screen_coords(self.anchor_x_mm, self.anchor_y_mm)
            painter.setFont(QFont("Microsoft YaHei", 8))
            painter.setPen(QPen(QColor("#495D6C")))
            painter.drawText(QPointF(preview_pt.x() + 20, preview_pt.y() + 20), "所选起点 · 等待首帧")
        else:
            # Draw live vehicle at actual localized position
            self._draw_vehicle(
                painter,
                scale=scale,
                world_x=self.map_x_mm,
                world_y=self.map_y_mm,
                heading_deg=self.map_yaw_deg,
                preview=False,
            )

            # Robot status text tag
            robot_center = self._to_screen_coords(self.map_x_mm, self.map_y_mm)
            painter.setFont(QFont("Consolas", 9, QFont.Bold))
            painter.setPen(QPen(QColor("#243447")))
            warn_suffix = "" if self.pose_valid else " [IMU待确认]"
            tag_text = f"X:{self.map_x_mm:.0f} Y:{self.map_y_mm:.0f} ({self.map_yaw_deg:.1f}°){warn_suffix}"
            painter.drawText(QPointF(robot_center.x() + 22, robot_center.y() - 8), tag_text)

    def _draw_vehicle(
        self,
        painter: QPainter,
        scale: float,
        world_x: float,
        world_y: float,
        heading_deg: float,
        preview: bool,
    ) -> None:
        """Draw chassis in field coordinates using the established map heading."""
        body = [(200,70), (120,100), (0,135), (-80,135), (-110,90),
                (-110,-90), (-80,-135), (0,-135), (120,-100), (200,-70)]
        wheels = [(110, 0, 90), (-55, 95.3, 210), (-55, -95.3, 330)]
        rad = math.radians(heading_deg)
        cos_a, sin_a = math.cos(rad), math.sin(rad)

        def pt(x: float, y: float) -> QPointF:
            return self._to_screen_coords(world_x + cos_a*x - sin_a*y,
                                          world_y + sin_a*x + cos_a*y)

        def polygon(points):
            return QPolygonF([pt(x, y) for x, y in points])

        painter.setPen(QPen(QColor(105,113,124,180) if preview else QColor('#0A5D40'),
                            max(1.0, 8*scale), Qt.DashLine if preview else Qt.SolidLine))
        painter.setBrush(QBrush(QColor(105,113,124,60) if preview else QColor(32,173,108,225)))
        painter.drawPolygon(polygon(body))

        # Wheel centres are measured; 55 x 28 mm wheel silhouettes are visual estimates.
        painter.setPen(QPen(QColor('#26323B'), max(.7, 4*scale)))
        painter.setBrush(QBrush(QColor('#303942') if not preview else QColor(105,113,124,150)))
        for x, y, angle in wheels:
            a = math.radians(angle); ux, uy = math.cos(a), math.sin(a)
            vx, vy = -uy, ux
            painter.drawPolygon(polygon([(x+sx*27.5*ux+sy*14*vx, y+sx*27.5*uy+sy*14*vy)
                                         for sx,sy in ((-1,-1),(1,-1),(1,1),(-1,1))]))

        # Each rigid arm rotates about its fixed lower hinge. Shape and angle
        # are visual estimates, since no joint-angle feedback is available.
        if self.gripper_state != 'unknown':
            pen = QPen(QColor('#E98736'), max(1.3, 12*scale), Qt.SolidLine,
                       Qt.RoundCap, Qt.RoundJoin)
            painter.setPen(pen); painter.setBrush(Qt.NoBrush)
            for side in (-1, 1):
                hinge_x, hinge_y = 125.0, side*85.0
                angle = side * math.pi * self._gripper_angle_fraction
                c, sn = math.cos(angle), math.sin(angle)
                def arm_pt(x, y):
                    dx, dy = x-hinge_x, side*y-hinge_y
                    return pt(hinge_x + c*dx - sn*dy, hinge_y + sn*dx + c*dy)
                path = QPainterPath(arm_pt(125, 85))
                path.lineTo(arm_pt(205, 85))
                path.cubicTo(arm_pt(248, 85), arm_pt(270, 58), arm_pt(270, 8))
                painter.drawPath(path)

        painter.setPen(Qt.NoPen)
        painter.setBrush(QBrush(QColor('#485B6A') if preview else QColor('#0F3D2D')))
        painter.drawPolygon(polygon([(185,0),(145,16),(145,-16)]))
        center = pt(0,0)
        painter.setPen(QPen(QColor('#0C3F32'), max(1.0, 4*scale)))
        painter.setBrush(QBrush(QColor('#FFFFFF')))
        painter.drawEllipse(center, max(2.0, 12*scale), max(2.0, 12*scale))

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        mm_pt = self._from_screen_coords(event.position())
        if mm_pt:
            mx, my = mm_pt
            lx, ly = self.map_to_local(mx, my)
            QToolTip.showText(
                event.globalPosition().toPoint(),
                f"全场坐标: ({mx:.0f}, {my:.0f}) mm\n车体局部: ({lx:.0f}, {ly:.0f}) mm",
                self,
            )
