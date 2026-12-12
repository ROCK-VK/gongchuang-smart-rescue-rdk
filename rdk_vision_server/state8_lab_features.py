"""LAB threshold preview and safe-zone geometry."""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np


DEFAULT_LAB_RANGES = {
    # OpenCV 8-bit Lab channels. These are broad starting guesses, not calibrated values.
    "purple": {"l": [20, 250], "a": [138, 225], "b": [95, 205]},
    "black": {"l": [0, 92], "a": [88, 178], "b": [72, 188]},
}


def normalize_ranges(value: Any) -> dict[str, list[int]]:
    fallback = {key: list(pair) for key, pair in DEFAULT_LAB_RANGES["purple"].items()}
    if not isinstance(value, dict):
        return fallback
    result = {}
    for channel in ("l", "a", "b"):
        raw = value.get(channel, fallback[channel])
        try:
            low, high = (int(round(float(raw[0]))), int(round(float(raw[1]))))
        except (TypeError, ValueError, IndexError):
            low, high = fallback[channel]
        low = max(0, min(255, low))
        high = max(low, min(255, high))
        result[channel] = [low, high]
    return result


def lab_mask(lab_image: np.ndarray, ranges: Any) -> np.ndarray:
    limits = normalize_ranges(ranges)
    lower = np.array([limits[channel][0] for channel in ("l", "a", "b")], dtype=np.uint8)
    upper = np.array([limits[channel][1] for channel in ("l", "a", "b")], dtype=np.uint8)
    return cv2.inRange(lab_image, lower, upper)


def _valid_box(detection: Any, width: int, height: int) -> tuple[float, float, float, float] | None:
    if not isinstance(detection, dict):
        return None
    raw = detection.get("box")
    if not isinstance(raw, (list, tuple)) or len(raw) != 4:
        return None
    try:
        x1, y1, x2, y2 = map(float, raw)
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(v) for v in (x1, y1, x2, y2)) or x2 <= x1 or y2 <= y1:
        return None
    return (max(0.0, min(width, x1)), max(0.0, min(height, y1)),
            max(0.0, min(width, x2)), max(0.0, min(height, y2)))


def _quadratic_lower_edge(mask: np.ndarray) -> tuple[float, float, float, float, float] | None:
    """Compare the lower arc on both sides of the visible purple strip."""
    height, width = mask.shape
    if height < 12 or width < 30:
        return None
    close_w = max(3, min(19, (width // 40) | 1))
    closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE,
                             cv2.getStructuringElement(cv2.MORPH_RECT, (close_w, 5)))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(closed)
    best = None
    for index in range(1, count):
        left, top, span, depth, area = stats[index]
        if span < width * .34 or area < span * 2 or top + depth < height * .44:
            continue
        component = labels[top:top + depth, left:left + span] == index
        occupied = component.any(axis=0)
        xs = np.flatnonzero(occupied) + left
        ys = top + depth - 1 - np.argmax(component[::-1, occupied], axis=0)
        # The lower edge cannot be measured where the strip runs out of the crop.
        keep = (ys < height - 2) & (ys >= height * .32)
        if np.count_nonzero(keep) < max(16, int(width * .16)):
            continue
        support = xs[keep]
        reference_x = (float(support[0]) + float(support[-1])) * .5
        u = (xs - reference_x) / width
        for _ in range(4):
            if np.count_nonzero(keep) < max(16, int(width * .16)):
                break
            curve = np.polyfit(u[keep], ys[keep], 2)
            residual = ys - np.polyval(curve, u)
            center = np.median(residual[keep])
            limit = max(3.0, 4.0 * np.median(np.abs(residual[keep] - center)))
            keep &= np.abs(residual - center) <= limit
        if np.count_nonzero(keep) < max(16, int(width * .16)):
            continue
        left_support = -u[keep].min()
        right_support = u[keep].max()
        radius = min(left_support, right_support)
        if radius < .12 or min(np.count_nonzero(keep & (u < -.06)),
                               np.count_nonzero(keep & (u > .06))) < width * .07:
            continue
        curve = np.polyfit(u[keep], ys[keep], 2)
        y_left, y_right = np.polyval(curve, [-radius, radius])
        slope = (y_right - y_left) / (2 * radius * width)
        if not math.isfinite(slope) or abs(slope) > 1.65:
            continue
        score = radius * (0.6 + 0.4 * np.median(ys[keep]) / height)
        if best is None or score > best[0]:
            best = (score, reference_x - radius * width, float(y_left),
                    reference_x + radius * width, float(y_right), math.degrees(math.atan(slope)))
    return best[1:] if best is not None else None


def _middle_centerline(mask: np.ndarray, *, search_safe_center: bool = False
                       ) -> tuple[float, float, float, float, float] | None:
    """Fit the center of a continuous black stripe at any visible orientation."""
    height, width = mask.shape
    if min(height, width) < 5:
        return None
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, borderType=cv2.BORDER_CONSTANT,
                              borderValue=0)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(closed)
    best = None
    minimum_length = max(10, height * .45 if search_safe_center else .55 * max(width, height))
    for index in range(1, count):
        left, top, span, depth, area = stats[index]
        if area < 24 or max(span, depth) < minimum_length:
            continue
        if search_safe_center and (depth < height * .38 or left <= 1 or left + span >= width - 1):
            continue
        ys, xs = np.nonzero(labels[top:top + depth, left:left + span] == index)
        points = np.column_stack((xs + left, ys + top)).astype(np.float32)
        center, axes = cv2.PCACompute(points, mean=None)
        axis, normal = axes
        along, across = ((points - center) @ axes.T).T
        lo, hi = np.percentile(along, [2, 98])
        length = hi - lo
        thickness = np.ptp(np.percentile(across, [8, 92]))
        if length < minimum_length or length < 2.0 * max(thickness, 1):
            continue
        if search_safe_center and not 2.0 <= thickness <= width * .25:
            continue
        # Use the midpoints of the stripe, so a widened end or one strong edge
        # does not bias the angle of the trapezoid seen in perspective.
        centers = []
        edges = np.linspace(lo, hi, 9)
        for a, b in zip(edges, edges[1:]):
            part = (along >= a) & (along < b)
            if np.count_nonzero(part) >= 3:
                offset = np.percentile(across[part], [10, 90]).mean()
                centers.append(center[0] + axis * np.median(along[part]) + normal * offset)
        if len(centers) < 7:
            continue
        vx, vy, cx, cy = cv2.fitLine(np.asarray(centers), cv2.DIST_HUBER, 0, .01, .01).ravel()
        if vy < 0:
            vx, vy = -vx, -vy
        # An exactly horizontal strip has no reliable left/right direction.
        if vy < .09:
            continue
        if search_safe_center and abs(cx - width * .5) > width * .22:
            continue
        residual = np.abs((np.asarray(centers) - [cx, cy]) @ [-vy, vx])
        if np.median(residual) > max(2.5, .06 * length):
            continue
        score = length * len(centers)
        if search_safe_center:
            score /= 1.0 + 4.0 * abs(cx - width * .5) / width
        if best is None or score > best[0]:
            half = float(length) * .5
            best = (score, float(cx - vx * half), float(cy - vy * half),
                    float(cx + vx * half), float(cy + vy * half),
                    math.degrees(math.atan2(vx, vy)))
    return best[1:] if best is not None else None


def _norm_line(line: tuple[float, float, float, float, float] | None,
               offset_x: int, offset_y: int, width: int, height: int) -> dict[str, Any]:
    if line is None:
        return {"valid": False}
    x1, y1, x2, y2, angle = line
    return {
        "valid": True,
        "angle_deg": float(angle),
        "x1": (x1 + offset_x) / width,
        "y1": (y1 + offset_y) / height,
        "x2": (x2 + offset_x) / width,
        "y2": (y2 + offset_y) / height,
        "center_x": ((x1 + x2) / 2.0 + offset_x) / width,
    }


def extract_features(frame_bgr: np.ndarray, detections: Any,
                     purple_ranges: Any, black_ranges: Any,
                     preview_color: str = "purple") -> tuple[np.ndarray, dict[str, Any]]:
    """Return a binary preview and line features in normalized full-frame coordinates."""
    height, width = frame_bgr.shape[:2]
    lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)
    purple = lab_mask(lab, purple_ranges)
    black = lab_mask(lab, black_ranges)
    purple_rois: dict[str, tuple[int, int, int, int]] = {}
    safe_boxes: dict[str, tuple[float, float, float, float]] = {}
    middle_candidates = []
    for detection in detections if isinstance(detections, list) else []:
        if not isinstance(detection, dict):
            continue
        name = str(detection.get("class_name", "")).upper()
        box = _valid_box(detection, width, height)
        if box is None:
            continue
        if name in ("SAFE_RED", "SAFE_BLUE") and name not in purple_rois:
            safe_boxes[name] = box
            x1, y1, x2, y2 = box
            pad_x, pad_y = (x2 - x1) * 0.15, (y2 - y1) * 0.15
            purple_rois[name] = (max(0, int(x1 - pad_x)), max(0, int(y1 - pad_y)),
                                 min(width, int(x2 + pad_x)), min(height, int(y2 + pad_y)))
        elif name == "MIDDLE":
            middle_candidates.append(box)

    purple_lines = {}
    black_lines = {}
    safe_black_lines = {}
    for safe_name, (x1, y1, x2, y2) in purple_rois.items():
        crop = purple[y1:y2, x1:x2]
        feature = _norm_line(_quadratic_lower_edge(crop), x1, y1, width, height)
        if feature["valid"]:
            feature["fit"] = "quadratic"
        purple_lines[safe_name] = feature

        sx1, sy1, sx2, sy2 = safe_boxes[safe_name]
        black_lines[safe_name] = {"valid": False}
        for middle in middle_candidates:
            mx = (middle[0] + middle[2]) * .5
            my = (middle[1] + middle[3]) * .5
            if sx1 <= mx <= sx2 and sy1 <= my <= sy2:
                bx1, by1, bx2, by2 = map(int, middle)
                crop = black[by1:by2, bx1:bx2]
                feature = _norm_line(_middle_centerline(crop), bx1, by1, width, height)
                if feature["valid"]:
                    black_lines[safe_name] = feature
                    break
        if not black_lines[safe_name]["valid"]:
            safe_width, safe_height = sx2 - sx1, sy2 - sy1
            bx1, bx2 = int(sx1 + safe_width * .16), int(sx2 - safe_width * .16)
            by1, by2 = int(sy1 + safe_height * .06), int(sy2 - safe_height * .06)
            safe_crop = black[by1:by2, bx1:bx2]
            safe_black_lines[safe_name] = _norm_line(
                _middle_centerline(safe_crop, search_safe_center=True), bx1, by1, width, height)

    # The vision preview also displays whether any zone has a black centerline.
    black_line = next((line for line in black_lines.values() if line["valid"]), {"valid": False})
    return (black if str(preview_color).lower() == "black" else purple), {
        "safe_classes": list(purple_rois),
        "purple_lower_edges": purple_lines,
        "middle_black_lines": black_lines,
        "safe_black_lines": safe_black_lines,
        "middle_black_line": black_line,
    }
