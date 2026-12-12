"""Estimate object-relative range from locally measured lower-edge samples."""
from __future__ import annotations
import csv
import math
import statistics
from collections import defaultdict
from pathlib import Path


class DistanceCalibrationError(ValueError):
    pass


class DistanceModel:
    """Piecewise linear interpolation of per-distance median lower edges.

    A single class, pose, reference, camera and image size must be selected by
    the caller. Outside the measured range it uses the nearest measured distance.
    """
    def __init__(self, points, reference, orientation, width, height):
        self.points = tuple(sorted(points))
        self.reference, self.orientation = reference, orientation
        self.width, self.height = width, height
        if len(self.points) < 3:
            raise DistanceCalibrationError('至少需要三个不同距离的有效采样点')
        if any(a[1] <= b[1] for a, b in zip(self.points, self.points[1:])):
            raise DistanceCalibrationError('标定数据不随下沿单调变化，不能插值')

    @classmethod
    def from_csv(cls, path: Path, class_name: str, orientation: str, reference: str, width: int, height: int):
        values = defaultdict(list)
        try:
            with Path(path).open(encoding='utf-8-sig', newline='') as file:
                for row in csv.DictReader(file):
                    if (row.get('class_name') != class_name or row.get('orientation') != orientation
                            or row.get('reference', '').strip() != reference):
                        continue
                    try:
                        if int(float(row['image_width'])) != width or int(float(row['image_height'])) != height:
                            continue
                        distance, bottom = float(row['distance_mm']), float(row['bottom_percent'])
                        if math.isfinite(distance) and math.isfinite(bottom) and distance > 0 and 0 < bottom < 100:
                            values[distance].append(bottom)
                    except (KeyError, TypeError, ValueError, OverflowError):
                        continue
        except OSError as exc:
            raise DistanceCalibrationError(f'读取采样文件失败：{exc}') from exc
        points = [(statistics.median(samples), distance) for distance, samples in values.items() if len(samples) >= 2]
        return cls(points, reference, orientation, width, height)

    def estimate(self, bottom_percent: float) -> float:
        if not math.isfinite(bottom_percent) or not 0 <= bottom_percent <= 100:
            raise DistanceCalibrationError('物块下沿位置无效')
        if bottom_percent <= self.points[0][0]:
            return self.points[0][1]
        if bottom_percent >= self.points[-1][0]:
            return self.points[-1][1]
        for (x1, d1), (x2, d2) in zip(self.points, self.points[1:]):
            if x1 <= bottom_percent <= x2:
                return d1 + (d2 - d1) * (bottom_percent - x1) / (x2 - x1)
        return self.points[-1][1]
