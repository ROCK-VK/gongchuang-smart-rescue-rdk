"""K230-style target lock with brief miss retention and confirmed switching."""
import math

SWITCH_CONFIRM_FRAMES = 2
RESET_AFTER_LOST_FRAMES = 2
MAX_CENTER_STEP = 240.0
MIN_IOU = 0.03
CENTER_TOLERANCE = 110.0
PENDING_CENTER_TOLERANCE = 150.0
BOX_EMA_ALPHA = 0.45


def _center(box):
    return ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)


def _distance(a, b):
    x, y = _center(a); u, v = _center(b)
    return math.hypot(x - u, y - v)


def _iou(a, b):
    intersection = max(0., min(a[2], b[2]) - max(a[0], b[0])) * max(0., min(a[3], b[3]) - max(a[1], b[1]))
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.


class GreenTargetLock:
    """Coordinates normalized to the old 640x360 image, including K230 thresholds."""
    def __init__(self):
        self.reset()

    def reset(self):
        self.locked = self.pending = None
        self.pending_frames = self.lost_frames = 0
        self.unmatched_frames = 0
        self.last_sequence = None
        self.last_result = None
        self.current_observation = False
        self.changed = False
        self.output_center_x = None
        self.center_sequence = None
        self.filtered_box = None
        self.filter_sequence = None

    @staticmethod
    def _same_candidate(a, b):
        """A pending replacement must remain the same class and nearby box."""
        if a[2].get('class_name') != b[2].get('class_name'):
            return False
        distance = _distance(a[0], b[0])
        return _iou(a[0], b[0]) >= MIN_IOU or distance <= PENDING_CENTER_TOLERANCE

    def seed(self, detection, width, height):
        self.reset()
        allowed = (detection.get('class_name', 'GREEN'),) if isinstance(detection, dict) else ('GREEN',)
        candidates = self._candidates([detection], width, height, allowed)
        if candidates:
            self.locked = candidates[0]
            self.last_result = candidates[0][2]

    @staticmethod
    def _candidates(detections, width, height, allowed_classes=('GREEN',)):
        if not (math.isfinite(width) and math.isfinite(height) and width > 0 and height > 0):
            return []
        out = []
        for item in detections:
            if not isinstance(item, dict) or item.get('class_name') not in allowed_classes:
                continue
            try:
                x1, y1, x2, y2 = map(float, item['box'])
                score = float(item.get('confidence', 0))
                if not all(math.isfinite(v) for v in (x1, y1, x2, y2, score)) or x2 <= x1 or y2 <= y1:
                    continue
                out.append(((x1 * 640 / width, y1 * 360 / height,
                             x2 * 640 / width, y2 * 360 / height), score, dict(item)))
            except (KeyError, TypeError, ValueError):
                continue
        return out

    @staticmethod
    def _preferred(candidates):
        selected = candidates[0]
        for candidate in candidates[1:]:
            a, b = selected[0], candidate[0]
            if b[3] > a[3] + 15:
                selected = candidate
            elif abs(b[3] - a[3]) <= 15:
                area_a = (a[2] - a[0]) * (a[3] - a[1])
                area_b = (b[2] - b[0]) * (b[3] - b[1])
                if area_b > area_a or (area_b == area_a and candidate[1] > selected[1]):
                    selected = candidate
        return selected

    def update(self, detections, width, height, sequence, allowed_classes=('GREEN',), hold_lock=False):
        self.changed = False
        if sequence == self.last_sequence:
            return self.last_result
        self.last_sequence = sequence
        self.current_observation = False
        candidates = self._candidates(detections, width, height, allowed_classes)
        if not candidates:
            self.lost_frames += 1
            self.pending = None
            self.pending_frames = 0
            if not hold_lock and self.lost_frames >= RESET_AFTER_LOST_FRAMES:
                self.changed = self.locked is not None
                self.locked = None
                self.unmatched_frames = 0
                self.output_center_x = None
                self.center_sequence = None
                self.filtered_box = None
                self.filter_sequence = None
                self.last_result = None
                return None
            # Hold the last lock briefly through detector flicker.
            self.last_result = self.locked[2] if self.locked is not None else None
            return self.last_result
        if self.locked is None:
            self.locked = self._preferred(candidates)
            self.changed = True
            self.current_observation = True
            self.unmatched_frames = 0
            self.lost_frames = 0
            self.filtered_box = None
            self.filter_sequence = None
        else:
            box = self.locked[0]
            matches = []
            for c in candidates:
                if c[2].get('class_name') != self.locked[2].get('class_name'):
                    continue
                dist = _distance(box, c[0]); overlap = _iou(box, c[0])
                if hold_lock:
                    # During the short, commanded scatter move the camera and
                    # box scale can shift substantially. Keep searching only
                    # for the pinned class/object; never switch to a nearby
                    # same-class target until the movement is complete.
                    is_match = dist <= 420.0 and (overlap >= 0.01 or dist <= 300.0)
                else:
                    is_match = dist <= MAX_CENTER_STEP and (overlap >= MIN_IOU or dist <= CENTER_TOLERANCE)
                if is_match:
                    matches.append((overlap, -dist, c))
            if matches:
                self.locked = max(matches, key=lambda x: (x[0], x[1]))[2]
                self.current_observation = True
                self.pending = None
                self.pending_frames = 0
                self.unmatched_frames = 0
                self.lost_frames = 0
            else:
                if hold_lock:
                    self.unmatched_frames += 1
                    self.lost_frames = self.unmatched_frames
                    self.pending = None
                    self.pending_frames = 0
                    self.last_result = self.locked[2]
                    return self.last_result
                # Count an unmatched old lock as lost even when another block is
                # visible. Otherwise a rotating camera can wait forever for a
                # Two-frame switch confirmation on a target moving through view.
                self.unmatched_frames += 1
                self.lost_frames = self.unmatched_frames
                preferred = self._preferred(candidates)
                if self.pending is not None and self._same_candidate(self.pending, preferred):
                    self.pending_frames += 1
                else:
                    self.pending = preferred
                    self.pending_frames = 1
                if (self.unmatched_frames < RESET_AFTER_LOST_FRAMES
                        or self.pending_frames < SWITCH_CONFIRM_FRAMES):
                    # Keep exposing the old box for display-only hold overlays;
                    # the caller marks it non-current so it cannot steer.
                    self.last_result = self.locked[2]
                    return self.last_result
                self.locked = self.pending
                self.pending = None
                self.pending_frames = 0
                self.unmatched_frames = 0
                self.lost_frames = 0
                self.changed = True
                self.current_observation = True
                self.output_center_x = None
                self.center_sequence = None
                self.filtered_box = None
                self.filter_sequence = None
        self.last_result = self.locked[2]
        return self.last_result

    def filter_detection(self, detection, width, height, sequence):
        """EMA-smooth the locked box used by steering and approach logic."""
        if detection is None:
            return None
        try:
            width, height = float(width), float(height)
            raw = tuple(float(value) for value in detection['box'])
            if (width <= 0 or height <= 0 or len(raw) != 4
                    or not all(math.isfinite(value) for value in raw)):
                return detection
        except (KeyError, TypeError, ValueError):
            return detection

        if sequence != self.filter_sequence:
            normalized = (raw[0] * 640.0 / width, raw[1] * 360.0 / height,
                          raw[2] * 640.0 / width, raw[3] * 360.0 / height)
            if self.filtered_box is None:
                self.filtered_box = normalized
            else:
                alpha = BOX_EMA_ALPHA
                self.filtered_box = tuple(
                    alpha * current + (1.0 - alpha) * previous
                    for current, previous in zip(normalized, self.filtered_box)
                )
            self.filter_sequence = sequence

        x1, y1, x2, y2 = self.filtered_box
        result = dict(detection)
        result['box'] = [x1 * width / 640.0, y1 * height / 360.0,
                         x2 * width / 640.0, y2 * height / 360.0]
        return result

    def filter_center_x(self, raw_x, width, sequence):
        """Keep the legacy point API while smoothing its horizontal output."""
        x = raw_x * 640 / width
        if sequence == self.center_sequence and self.output_center_x is not None:
            return self.output_center_x * width / 640
        self.center_sequence = sequence
        if self.output_center_x is None:
            self.output_center_x = x
        else:
            self.output_center_x += BOX_EMA_ALPHA * (x - self.output_center_x)
        return self.output_center_x * width / 640
