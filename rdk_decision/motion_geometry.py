"""Coordinate helpers matching LocalizationConsole's established map convention."""

from __future__ import annotations

import math

DEFAULT_LATERAL_SPEED_MM_S = 480
DEFAULT_DIAGONAL_SPEED_MM_S = 550


def field_delta_to_body(dx: float, dy: float, yaw_deg: float) -> tuple[float, float]:
    """Project a field displacement into body vx/vy (forward/right).

    The map uses +X right, +Y up, and counter-clockwise-positive map yaw.
    Protocol vy remains positive to the robot's right.
    """
    angle = math.radians(float(yaw_deg))
    c, s = math.cos(angle), math.sin(angle)
    return c * float(dx) + s * float(dy), s * float(dx) - c * float(dy)


def field_delta_to_velocity(dx: float, dy: float, yaw_deg: float,
                            forward_limit: int, lateral_limit: int, *,
                            diagonal_limit: int | None = None) -> tuple[int, int]:
    """Select speed by body direction, then project it along the requested vector."""
    distance = math.hypot(float(dx), float(dy))
    if distance <= 1e-9:
        return 0, 0
    forward_unit, lateral_unit = field_delta_to_body(dx / distance, dy / distance, yaw_deg)
    if abs(lateral_unit) <= 0.1:
        # A nearly straight move stays in the forward/back speed category.
        magnitude = max(0, int(forward_limit))
    elif abs(forward_unit) <= 0.1 or diagonal_limit is None:
        magnitude = max(0, int(lateral_limit))
    else:
        magnitude = max(0, int(diagonal_limit))
    return round(forward_unit * magnitude), round(lateral_unit * magnitude)
