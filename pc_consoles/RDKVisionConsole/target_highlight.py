"""Read the local, display-only selection from LocalizationConsole."""
import json
import math
import os
import time
from pathlib import Path


def current_flow_status(host):
    """Read recent display-only status from the local localization console."""
    try:
        path = Path(os.environ.get('LOCALAPPDATA', str(Path.home() / 'AppData' / 'Local'))) / 'RDKVisionConsole' / 'state_monitor.json'
        data = json.loads(path.read_text(encoding='utf-8'))
        age = time.time() - float(data['time'])
        if data.get('host') != host or not 0 <= age <= 1.5:
            return None
        if not isinstance(data.get('state'), str) or not isinstance(data.get('message'), str):
            return None
        return data
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return None


def selected_detection(host, detections, width, height):
    try:
        path = Path(os.environ.get('LOCALAPPDATA', str(Path.home() / 'AppData' / 'Local'))) / 'RDKVisionConsole' / 'target_monitor.json'
        data = json.loads(path.read_text(encoding='utf-8'))
        age = time.time() - float(data['time'])
        target = data['target']
        if data['host'] != host or not 0 <= age <= 1.0 or not isinstance(target, dict):
            return None
        old = target['box']
        width, height = float(width), float(height)
        if width <= 0 or height <= 0 or len(old) != 4:
            return None
        matches = []
        for i, det in enumerate(detections):
            if det.get('class_name') != target['class_name']:
                continue
            x1,y1,x2,y2 = map(float, det['box'])
            box = [x1/width, y1/height, x2/width, y2/height]
            dist = math.hypot((old[0]+old[2]-box[0]-box[2])/2, (old[1]+old[3]-box[1]-box[3])/2)
            inter = max(0, min(old[2],box[2])-max(old[0],box[0])) * max(0,min(old[3],box[3])-max(old[1],box[1]))
            union = (old[2]-old[0])*(old[3]-old[1])+(box[2]-box[0])*(box[3]-box[1])-inter
            if dist <= .22 and (dist <= .086 or (union > 0 and inter/union >= .05)):
                matches.append((dist, i))
        if matches:
            return min(matches)[1]
        if data.get('hold') is True:
            # Keep the selected target visible through a brief YOLO miss while
            # LocalizationConsole is executing a locked, finite scatter move.
            return {
                'class_name': str(target['class_name']),
                'box': [float(value) * dimension for value, dimension in zip(old, (width, height, width, height))],
            }
        return None
    except (OSError, ValueError, TypeError, KeyError, IndexError, ZeroDivisionError, AttributeError):
        return None
