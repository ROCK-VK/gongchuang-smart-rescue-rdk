"""Independent, display-only target tracker and local console handoff."""
import json
import math
import os
import time
from pathlib import Path


def handoff_path():
    return Path(os.environ.get('LOCALAPPDATA', str(Path.home() / 'AppData' / 'Local'))) / 'RDKVisionConsole' / 'target_monitor.json'


def publish(host, observation):
    path = handoff_path()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f'{path.name}.{os.getpid()}.tmp')
        tmp.write_text(json.dumps({'host': host, 'time': time.time(), 'target': observation}), encoding='utf-8')
        os.replace(tmp, path)
    except OSError:
        pass


def publish_status(host, state, message, roi):
    """Publish display-only state separately from target selection."""
    path = handoff_path().with_name('state_monitor.json')
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f'{path.name}.{os.getpid()}.tmp')
        tmp.write_text(json.dumps({'host': host, 'time': time.time(), 'state': state,
                                   'message': message, 'roi': roi}, ensure_ascii=False), encoding='utf-8')
        os.replace(tmp, path)
    except OSError:
        pass


def box_distance(a, b):
    return math.hypot((a[0]+a[2]-b[0]-b[2])/2, (a[1]+a[3]-b[1]-b[3])/2)


def box_iou(a, b):
    inter = max(0, min(a[2], b[2])-max(a[0], b[0])) * max(0, min(a[3], b[3])-max(a[1], b[1]))
    union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter / union if union > 0 else 0


class TargetMonitor:
    def __init__(self):
        self.select('')

    def select(self, name):
        self.name, self.box, self.sequence = name, None, None
        self.misses, self.pending = 0, 0
        self.result = None

    def update(self, data):
        try:
            width, height = float(data['width']), float(data['height'])
            seq = data['inference_sequence']
            if width <= 0 or height <= 0 or seq is None:
                raise ValueError()
        except (KeyError, TypeError, ValueError):
            return None, '无有效画面'
        if not self.name:
            return None, '请选择监视目标'
        if seq == self.sequence:
            return self.result
        self.sequence = seq
        candidates = []
        for det in data.get('detections', []):
            if not isinstance(det, dict) or det.get('class_name') != self.name:
                continue
            try:
                x1, y1, x2, y2 = map(float, det['box'])
                if not all(math.isfinite(v) for v in (x1,y1,x2,y2)):
                    continue
                box = [max(0., min(1., x1/width)), max(0., min(1., y1/height)),
                       max(0., min(1., x2/width)), max(0., min(1., y2/height))]
                if box[2] <= box[0] or box[3] <= box[1]:
                    continue
                candidates.append(box)
            except (TypeError, ValueError, KeyError):
                continue
        candidates.sort(key=lambda b: (b[3], (b[2]-b[0])*(b[3]-b[1])), reverse=True)
        chosen = None
        if not candidates:
            self.misses += 1
            self.pending = 0
            if self.name == 'GREEN' or self.misses >= 2:
                self.box = None
            state = '短暂丢失' if self.box else '未检测到目标'
        elif self.box is None:
            chosen, state = candidates[0], '已锁定'
        else:
            near = [b for b in candidates if box_distance(self.box, b) <= .22 and
                    (box_iou(self.box, b) >= .05 or box_distance(self.box, b) <= .086)]
            if near:
                chosen, state = min(near, key=lambda b: box_distance(self.box, b)), '已锁定'
                self.pending = 0
            else:
                if self.name == 'GREEN':
                    chosen, state = candidates[0], '已锁定'
                    self.pending = 0
                else:
                    self.pending += 1
                    state = '目标丢失，等待切换确认'
                    if self.pending >= 2:
                        chosen, state = candidates[0], '已锁定'
                        self.pending = 0
        if chosen:
            self.box, self.misses = chosen, 0
        observation = {'class_name': self.name, 'box': chosen, 'sequence': seq} if chosen else None
        self.result = (observation, state)
        return self.result
