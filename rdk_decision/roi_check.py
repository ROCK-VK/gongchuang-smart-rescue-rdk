"""抓后 ROI 检测：按相机截图标定的多边形区域做计数和多帧投票。"""
from collections import Counter
import math

CLASSES = ('GREEN', 'BLACK', 'BLUE', 'ORANGE')
INSPECTION_CONFIDENCE = 0.4
# 2011×1129 低头参考图上三角形与下方矩形的并集，按外轮廓顺时针记录。
# 使用归一化坐标，让预览和检测框中心判定适配任意分辨率。
ROI_POLYGON = (
    (973 / 2011, 21 / 1129),
    (1679 / 2011, 546 / 1129),
    (1710 / 2011, 546 / 1129),
    (1710 / 2011, 946 / 1129),
    (262 / 2011, 946 / 1129),
    (262 / 2011, 569 / 1129),
    (240 / 2011, 569 / 1129),
)


def roi_contains(x, y):
    """Return whether a normalized detection center is inside the red polygon."""
    if not (math.isfinite(x) and math.isfinite(y) and 0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
        return False
    inside = False
    count = len(ROI_POLYGON)
    for index, (x1, y1) in enumerate(ROI_POLYGON):
        x2, y2 = ROI_POLYGON[(index + 1) % count]
        cross = (x - x1) * (y2 - y1) - (y - y1) * (x2 - x1)
        if (abs(cross) <= 1e-12
                and min(x1, x2) - 1e-12 <= x <= max(x1, x2) + 1e-12
                and min(y1, y2) - 1e-12 <= y <= max(y1, y2) + 1e-12):
            return True
        if (y1 > y) != (y2 > y):
            crossing_x = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
            if x < crossing_x:
                inside = not inside
    return inside


def _iou(a, b):
    inter = max(0, min(a[2],b[2])-max(a[0],b[0])) * max(0,min(a[3],b[3])-max(a[1],b[1]))
    union = (a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter
    return inter/union if union > 0 else 0


def roi_detection_summary(detections, width, height, iou_threshold=.5):
    """Return the counts and scores of precisely the boxes used for the vote."""
    if width <= 0 or height <= 0:
        raise ValueError('invalid frame dimensions')
    candidates=[]
    for d in detections:
        if not isinstance(d,dict) or d.get('class_name') not in CLASSES:
            continue
        try:
            box=[float(v) for v in d['box']]
            if len(box)!=4 or not all(math.isfinite(v) for v in box) or box[2]<=box[0] or box[3]<=box[1]: continue
            x=(box[0]+box[2])/(2*width);y=(box[1]+box[3])/(2*height)
            if roi_contains(x, y):
                candidates.append((float(d.get('confidence',0)),d['class_name'],box))
        except (ValueError,TypeError,KeyError):
            continue
    kept=[]
    for score,cls,box in sorted(candidates,key=lambda x:x[0],reverse=True):
        if any(cls==prior_cls and _iou(box,prior_box)>=iou_threshold for prior_cls,prior_box,_ in kept):
            continue
        kept.append((cls,box,score))
    counts=Counter(cls for cls,_,_ in kept)
    boxes=[{'class_name': cls, 'confidence': score, 'box': box} for cls,box,score in kept]
    return tuple(counts.get(cls,0) for cls in CLASSES), boxes


def roi_counts(detections, width, height, iou_threshold=.5):
    return roi_detection_summary(detections, width, height, iou_threshold)[0]


def vote_single_green(signatures):
    if len(signatures)<3:
        raise ValueError('低头检查需要至少 3 个不同检测帧')
    winner, votes = Counter(signatures).most_common(1)[0]
    if votes < 2:
        return '不确定', winner
    return ('单绿块' if winner==(1,0,0,0) else ('空' if winner==(0,0,0,0) else '不是单绿块')), winner


def material_batch_allowed(green, black, blue, orange, *, allow_black=False):
    """Allow one to three materials, with at least one green under the old rule."""
    return 1 <= green + black <= 3 and (allow_black or green > 0) and blue == orange == 0


def inspection_detections(data):
    """Use the same-frame low-threshold stream exclusively for claw inspection."""
    result = []
    for d in data.get('inspection_detections', data.get('detections', [])):
        if not isinstance(d, dict):
            continue
        try:
            score = float(d.get('confidence', 0))
            if math.isfinite(score) and score >= INSPECTION_CONFIDENCE:
                result.append(d)
        except (TypeError, ValueError):
            continue
    return result


def inspection_violation(signatures, single_green=False, *, single_orange=False, allow_black=False, material_only=False):
    """One nonempty illegal frame vetoes a batch, regardless of majority votes."""
    for signature in signatures:
        g, k, b, o = signature
        total = g + k + b + o
        if total == 0:
            continue  # Empty is a missed grab, not a wrong-object veto.
        if single_green:
            if tuple(signature) != (1, 0, 0, 0):
                return '不是单绿块', tuple(signature)
        elif single_orange:
            if tuple(signature) != (0, 0, 0, 1):
                return '不是单橙块', tuple(signature)
        elif material_only and o > 0:
            return '不合规：抓到橙块', tuple(signature)
        elif (b > 0 or total > 3 or (o > 0 and (o != 1 or total != 1))
              or (o == 0 and not material_batch_allowed(g, k, b, o, allow_black=allow_black or material_only))):
            return '不合规', tuple(signature)
    return None


def vote_single_green_timed(signatures):
    """Veto any illegal frame; otherwise vote after at least three frames."""
    violation = inspection_violation(signatures, single_green=True)
    if violation is not None:
        return violation
    if len(signatures) < 3:
        return '不确定', (0, 0, 0, 0)
    winner, _ = Counter(signatures).most_common(1)[0]
    return ('单绿块' if winner == (1, 0, 0, 0) else
            ('空' if winner == (0, 0, 0, 0) else '不是单绿块')), winner


def vote_any_block_timed(signatures, *, allow_black=False, material_only=False):
    """根据工创赛题规则，对抓后低头检视多帧投票判断任意物块是否合规：
    - CLASSES = ('GREEN', 'BLACK', 'BLUE', 'ORANGE')
    - 抓到蓝色：违规扣分，不合格
    - 全空：抓空
    - 橙色：允许单个橙色
    - 物资绿黑合计 1~3 个，关闭允许找黑块时至少要有一个绿块
    - 混入橙/蓝或超限：不合格
    """
    violation = inspection_violation(signatures, allow_black=allow_black, material_only=material_only)
    if violation is not None:
        return violation
    if len(signatures) < 3:
        return '不确定', (0, 0, 0, 0)
    winner, _ = Counter(signatures).most_common(1)[0]
    g, k, b, o = winner
    total = g + k + b + o
    if total == 0:
        return '空', winner
    if b > 0 or total > 3:
        return '不合规', winner
    if o > 0:
        return ('合格物块' if o == 1 and total == 1 else '不合规'), winner
    return ('合格物块' if material_batch_allowed(g, k, b, o, allow_black=allow_black or material_only) else '不合规'), winner
