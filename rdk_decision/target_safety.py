"""Exclude object targets whose box centre lies in a detected safe-zone box."""
import math


def detection_capture_monotonic(data):
    """Camera reception time in the detector's clock; legacy results use completion."""
    try:
        updated = float(data.get('updated_monotonic', 0.0))
        captured = float(data.get('frame_received_monotonic', updated))
        if not (math.isfinite(updated) and math.isfinite(captured)
                and 0.0 < captured <= updated):
            return 0.0
        return captured
    except (AttributeError, TypeError, ValueError, OverflowError):
        return 0.0


def detection_capture_age_ms(data):
    """Translate board camera age without comparing Windows and Linux clocks."""
    try:
        age = float(data.get('age_ms', 10000.0))
        if not math.isfinite(age) or age < 0.0:
            return float('inf')
        if 'frame_received_monotonic' not in data:
            return age  # Backwards compatibility with pre-timestamp APIs.
        captured = detection_capture_monotonic(data)
        if captured <= 0.0:
            return float('inf')
        return age + (float(data['updated_monotonic']) - captured) * 1000.0
    except (AttributeError, KeyError, TypeError, ValueError, OverflowError):
        return float('inf')

OBJECT_CLASSES = frozenset(('GREEN', 'BLACK', 'BLUE', 'ORANGE'))
SAFE_CLASSES = frozenset(('SAFE_RED', 'SAFE_BLUE'))


def valid_box(item):
    try:
        box = tuple(float(v) for v in item['box'])
        if len(box) != 4 or not all(math.isfinite(v) for v in box):
            return None
        x1,y1,x2,y2 = box
        return box if x2 > x1 and y2 > y1 else None
    except (KeyError, TypeError, ValueError):
        return None


def safe_boxes(detections):
    return [box for d in detections if isinstance(d, dict) and d.get('class_name') in SAFE_CLASSES
            for box in [valid_box(d)] if box is not None]


def inside_safe_box(box, zones):
    x1,y1,x2,y2 = box
    cx,cy = (x1+x2)/2, (y1+y2)/2
    return any(a <= cx <= c and b <= cy <= d for a,b,c,d in zones)


def target_in_safe_zone(item, zones):
    if not isinstance(item, dict) or item.get('class_name') not in OBJECT_CLASSES:
        return False
    box = valid_box(item)
    return box is not None and inside_safe_box(box, zones)


def filter_safe_zone_targets(detections):
    zones = safe_boxes(detections)
    return [d for d in detections if not target_in_safe_zone(d, zones)]


# Reference box areas estimated from the visible video, excluding the UI borders.
_ORANGE_UP_MAX_AREA = .102 * 1.20
_ORANGE_BLOCK_MAX_AREA = .266
_ORANGE_HIGH_CONFIDENCE = .90
_ORANGE_HIGH_CONFIDENCE_SCALE = 1.20


def orange_search_detections(detections, width, height, *, angle, up, block, down):
    """Reject oversized ORANGE search boxes at the active camera preset."""
    if angle is None or angle == down or angle not in (up, block):
        return detections
    max_fraction = _ORANGE_BLOCK_MAX_AREA if angle == block else _ORANGE_UP_MAX_AREA
    frame_area = width * height
    result = []
    for item in detections:
        if not isinstance(item, dict) or item.get('class_name') != 'ORANGE':
            result.append(item)
            continue
        box = valid_box(item)
        if box is None:
            continue
        try:
            score = float(item.get('confidence', 0.0))
        except (TypeError, ValueError, OverflowError):
            score = 0.0
        limit = max_fraction
        if math.isfinite(score) and score >= _ORANGE_HIGH_CONFIDENCE:
            limit *= _ORANGE_HIGH_CONFIDENCE_SCALE
        x1, y1, x2, y2 = box
        if (x2 - x1) * (y2 - y1) <= frame_area * limit:
            result.append(item)
    return result
