"""K230-style local crowd detection, scaled to the old 640x360 image."""
import math
from collections import Counter
try:
    from .roi_check import material_batch_allowed
    from .target_safety import valid_box
except ImportError:
    from roi_check import material_batch_allowed
    from target_safety import valid_box

CLASSES = frozenset(('GREEN', 'BLACK', 'ORANGE', 'BLUE'))
def departure_target_classes(allow_black=False):
    return CLASSES if allow_black else CLASSES - {'BLACK'}

class DepartureSweep:
    GROUP_LOSS_S = 1.0
    ALIGN_MAX_TURN_DDEG_S = 300
    ALIGN_MIN_TURN_DDEG_S = 12

    @classmethod
    def alignment_velocity(cls, correction, error, limit):
        magnitude = min(limit, max(cls.ALIGN_MIN_TURN_DDEG_S, abs(correction)))
        return magnitude if error > 0 else -magnitude

    def __init__(self):
        self.direction = 0

    def heading_reached(self, error, deadband):
        if not self.direction:
            self.direction = -1 if error > deadband else 1
        passed = error * self.direction > 0 and abs(error) <= 30.0
        return abs(error) <= deadband or passed

    def velocity(self, angular):
        if not self.direction:
            self.direction = 1
        return self.direction * angular


class DepartureSprint:
    MAX_SECONDS = 2.0
    FRAME_MAX_AGE_S = .75
    EDGE_TOLERANCE_PX = 2.0
    NEAR_BOTTOM_FRACTION = .94
    EMPTY_FRAMES_TO_STOP = 2

    def __init__(self, now, group_box, detections, width, height, *, allow_black=False):
        self.started = now
        self.width = width
        self.height = height
        self.target_classes = departure_target_classes(allow_black)
        self.last_sequence = None
        self.empty_frames = 0
        x1, y1, x2, y2 = group_box
        margin_x = .04 * width
        margin_y = .04 * height
        self.remaining = [(name, box, 0) for name, box in self._blocks(detections)
                          if x1 - margin_x <= (box[0] + box[2]) / 2 <= x2 + margin_x
                          and y1 - margin_y <= (box[1] + box[3]) / 2 <= y2 + margin_y]

    def _blocks(self, detections):
        for obj in detections:
            if isinstance(obj, dict) and (name := obj.get('class_name')) in self.target_classes:
                box = valid_box(obj)
                if box is not None:
                    yield name, box

    def step(self, now, sequence, captured, detections):
        if now - self.started >= self.MAX_SECONDS:
            return 'timeout'
        if sequence is None or captured is None or not 0 <= now - captured <= self.FRAME_MAX_AGE_S:
            return 'vision_lost'
        if captured < self.started or sequence == self.last_sequence:
            return None
        previous_sequence = self.last_sequence
        self.last_sequence = sequence

        detections = list(self._blocks(detections))
        if (isinstance(previous_sequence, int) and isinstance(sequence, int)
                and sequence != previous_sequence + 1):
            self.empty_frames = 0
        self.empty_frames = 0 if detections else self.empty_frames + 1
        pairs = []
        for i, (name, prev, missed) in enumerate(self.remaining):
            for j, (candidate, box) in enumerate(detections):
                if candidate != name:
                    continue
                dx = abs(box[0] + box[2] - prev[0] - prev[2]) * .5 / self.width
                dy = abs(box[1] - prev[1]) / self.height
                if dx <= .18 and dy <= .30:
                    pairs.append((dx + dy, i, j))
        matched = {}
        used = set()
        for _, i, j in sorted(pairs):
            if i not in matched and j not in used:
                matched[i] = detections[j][1]
                used.add(j)

        edge = self.height - self.EDGE_TOLERANCE_PX
        remaining = []
        for i, (name, previous, missed) in enumerate(self.remaining):
            box = matched.get(i)
            if box is not None:
                if box[1] < edge:
                    remaining.append((name, box, 0))
                continue
            # A clipped block can leave the image before YOLO returns a box
            # whose top touches the last pixel. Ignore losses away from the edge.
            near_edge = previous[1] >= self.height * self.NEAR_BOTTOM_FRACTION and previous[3] >= edge
            if not near_edge or missed < 1:
                remaining.append((name, previous, min(2, missed + 1)))
        self.remaining = remaining
        if not remaining:
            return 'bottom_edge'
        if self.empty_frames >= self.EMPTY_FRAMES_TO_STOP:
            return 'empty_scene'
        return None


DEPARTURE_SPRINT_STOP_LABELS = {
    'bottom_edge': '最后一块已从画面底边离开',
    'empty_scene': '连续两帧未检测到物块',
    'timeout': f'冲刺到达{DepartureSprint.MAX_SECONDS:g}秒上限',
    'vision_lost': '冲刺视觉已过期',
}


def group_candidates(detections, width, height):
    """Return block clusters in descending size order, including close ties."""
    entries = []
    for det in detections:
        if isinstance(det, dict) and det.get('class_name') in CLASSES:
            box = _box(det.get('box'), width, height)
            if box:
                entries.append((det, box, ((box[0]+box[2])/2, (box[1]+box[3])/2)))
    remaining = set(range(len(entries)))
    groups = []
    while remaining:
        seed = remaining.pop()
        stack, group = [seed], []
        while stack:
            i = stack.pop(); group.append(i)
            x, y = entries[i][2]
            neighbors = [j for j in remaining if math.hypot(x-entries[j][2][0], y-entries[j][2][1]) <= 170.]
            for j in neighbors:
                remaining.remove(j); stack.append(j)
        groups.append(group)
    groups.sort(key=len, reverse=True)
    results = []
    for indices in groups:
        if len(indices) < 2:
            continue
        members = [entries[i] for i in indices]
        center_x = sum(e[2][0] for e in members) / len(members) * width / 640.
        nearest = max(members, key=lambda e: e[1][3])[0]
        gx1 = min(float(e[0]['box'][0]) for e in members)
        gy1 = min(float(e[0]['box'][1]) for e in members)
        gx2 = max(float(e[0]['box'][2]) for e in members)
        gy2 = max(float(e[0]['box'][3]) for e in members)
        results.append((center_x, nearest, len(members), (gx1, gy1, gx2, gy2)))
    return results


def departure_targets(detections, width, height, *, allow_black=False):
    """Prefer a group and use a single eligible block when the scene has no group."""
    candidates = departure_target_classes(allow_black)
    eligible = [item for item in detections if isinstance(item, dict)
                and item.get('class_name') in candidates]
    groups = group_candidates(eligible, width, height)
    if groups:
        return groups
    blocks = [(0.5 * (box[0] + box[2]), item, 1, box) for item in eligible
              if (box := valid_box(item)) is not None]
    return sorted(blocks, key=lambda target: abs(target[0] - width / 2))


def largest_group(detections, width, height):
    """Return the unique largest cluster, or None when the top size is tied."""
    groups = group_candidates(detections, width, height)
    if not groups or (len(groups) > 1 and groups[0][2] == groups[1][2]):
        return None
    return groups[0]

def _box(value, width, height):
    try:
        x1, y1, x2, y2 = map(float, value)
        if not all(math.isfinite(v) for v in (x1, y1, x2, y2)) or x2 <= x1 or y2 <= y1:
            return None
        return (x1 * 640 / width, y1 * 360 / height, x2 * 640 / width, y2 * 360 / height)
    except (TypeError, ValueError):
        return None


def _box_relation(a, b):
    """Return overlap, containment, center distance, and horizontal/vertical gaps."""
    aw, ah, bw, bh = a[2] - a[0], a[3] - a[1], b[2] - b[0], b[3] - b[1]
    iw = max(0., min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0., min(a[3], b[3]) - max(a[1], b[1]))
    overlap = iw * ih
    area_a, area_b = aw * ah, bw * bh
    iou = overlap / (area_a + area_b - overlap)
    containment = overlap / min(area_a, area_b)
    distance = math.hypot((a[0] + a[2] - b[0] - b[2]) / 2.,
                          (a[1] + a[3] - b[1] - b[3]) / 2.)
    gapx = max(0., max(a[0], b[0]) - min(a[2], b[2]))
    gapy = max(0., max(a[1], b[1]) - min(a[3], b[3]))
    return iou, containment, distance, gapx, gapy


def _boxes_are_adjacent(a, b, class_a, class_b):
    """Use overlap or a small image-space gap to identify an actual close group.

    Boxes are normalized to the legacy 640x360 image. The prior 0.85 box-size
    allowance could classify clearly separated objects as dense.
    """
    iou, containment, _distance, gapx, gapy = _box_relation(a, b)
    if iou >= .03 or containment >= .20:
        return True
    if 'BLACK' in (class_a, class_b):
        base_gap, scale, max_gap = 24., .35, 44.
    else:
        base_gap, scale, max_gap = 18., .25, 36.
    aw, ah, bw, bh = a[2] - a[0], a[3] - a[1], b[2] - b[0], b[3] - b[1]
    gap_limit_x = min(max_gap, max(base_gap, min(aw, bw) * scale))
    gap_limit_y = min(max_gap, max(base_gap, min(ah, bh) * scale))
    return gapx <= gap_limit_x and gapy <= gap_limit_y

def dense_neighbor(target_box, detections, width, height, target_class='GREEN', allow_same_green=False):
    """True when another block overlaps or is close to the selected box.

    allow_same_green: 找任意物块宽松模式，当自身和邻居同为绿块时允许抓取，不判密集。
    """
    if width <= 0 or height <= 0:
        raise ValueError('invalid image size')
    target = _box(target_box, width, height)
    if target is None:
        raise ValueError('invalid target box')
    a = target
    entries = []
    target_matches = []
    for index, det in enumerate(detections):
        if not isinstance(det, dict) or det.get('class_name') not in CLASSES:
            continue
        b = _box(det.get('box'), width, height)
        if b is None:
            continue
        cls = det.get('class_name')
        entries.append((index, cls, b))
        if cls == target_class:
            iou, _containment, distance, _gapx, _gapy = _box_relation(a, b)
            if iou >= .02 or distance <= 80.:
                target_matches.append((iou, distance, index))

    # The control target is EMA-smoothed while the detections remain raw, so
    # exact box equality is not a reliable way to remove the target itself.
    target_index = None
    if target_matches:
        target_index = min(target_matches, key=lambda item: (item[1], -item[0]))[2]

    ignored_indices = set()
    if target_index is not None:
        ignored_indices.add(target_index)
        target_detection = next((entry for entry in entries if entry[0] == target_index), None)
        if target_detection is not None:
            for index, cls, b in entries:
                if index == target_index or cls != target_class:
                    continue
                iou, _containment, distance, _gapx, _gapy = _box_relation(target_detection[2], b)
                # Ignore duplicate predictions of the same box, but retain
                # genuinely separate nearby objects as possible neighbors.
                if iou >= .85 and distance <= 15.:
                    ignored_indices.add(index)

    for index, cls, b in entries:
        if index in ignored_indices:
            continue
        # 赛题宽松模式：两个绿块在一起可以直接去抓，不触发密集打散
        if allow_same_green and target_class == 'GREEN' and cls == 'GREEN':
            continue
        if _boxes_are_adjacent(a, b, target_class, cls):
            return True
    return False


def capture_group_profile(target_box, detections, width, height, target_class, *, allow_black=False):
    """Describe the nearby cluster around the locked target and its grab eligibility.

    Neighbors are connected only when their boxes overlap or have a small gap.
    After the first delivery, up to three green/black blocks can travel together.
    The first-delivery caller and single orange target use separate checks.
    """
    if width <= 0 or height <= 0:
        raise ValueError('invalid image size')
    target = _box(target_box, width, height)
    if target is None:
        raise ValueError('invalid target box')

    entries = []
    for det in detections:
        if not isinstance(det, dict) or det.get('class_name') not in CLASSES:
            continue
        box = _box(det.get('box'), width, height)
        if box is None:
            continue
        center = ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)
        entries.append((det.get('class_name'), box, center))
    if not entries:
        return None

    target_center = ((target[0] + target[2]) / 2, (target[1] + target[3]) / 2)
    candidates = [(math.hypot(center[0] - target_center[0], center[1] - target_center[1]), i)
                  for i, (cls, _box_value, center) in enumerate(entries)
                  if cls == target_class]
    if not candidates:
        return None
    distance, seed = min(candidates)
    if distance > 80.0:
        return None

    remaining = set(range(len(entries)))
    remaining.remove(seed)
    cluster = {seed}
    frontier = [seed]
    while frontier:
        current = frontier.pop()
        current_class, current_box, _current_center = entries[current]
        neighbors = [i for i in remaining
                     if _boxes_are_adjacent(current_box, entries[i][1],
                                            current_class, entries[i][0])]
        for index in neighbors:
            remaining.remove(index)
            cluster.add(index)
            frontier.append(index)

    counts = Counter(entries[index][0] for index in cluster)
    total = sum(counts.values())
    eligible = total >= 2 and material_batch_allowed(
        counts['GREEN'], counts['BLACK'], counts['BLUE'], counts['ORANGE'], allow_black=allow_black)
    center_x = sum(entries[index][2][0] for index in cluster) / total * width / 640.
    bottom = max(entries[index][1][3] for index in cluster) / 360.
    return {'count': total, 'classes': dict(counts), 'eligible': eligible,
            'center_x': center_x, 'bottom_fraction': bottom}
