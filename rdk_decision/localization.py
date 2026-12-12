"""向比赛逻辑提供位姿和定位健康状态，隐藏 VIO 与 ROS 实现。"""

from dataclasses import dataclass, field
import time
from typing import Protocol


MAX_POSE_AGE_MS = 500.0


@dataclass(frozen=True)
class Pose:
    """地图坐标二维位姿：+X向右、+Y向上，单位为米和弧度，yaw逆时针为正。"""

    x: float
    y: float
    yaw: float
    timestamp_s: float = field(default_factory=time.time)


@dataclass(frozen=True)
class LocalizationHealth:
    healthy: bool
    source: str
    timestamp_s: float | None = None
    age_ms: float | None = None
    max_age_ms: float = MAX_POSE_AGE_MS
    message: str = ""


class Localization(Protocol):
    def ready(self) -> bool: ...

    def healthy(self) -> bool: ...

    def get_pose(self) -> Pose | None: ...

    def health(self) -> LocalizationHealth: ...


class MockLocalization:
    """提供可手动更新的 mock 位姿。"""

    def __init__(self, initial_pose: Pose | None = None) -> None:
        self._pose = initial_pose if initial_pose is not None else Pose(x=0.0, y=0.0, yaw=0.0)
        self._received_monotonic_s = time.monotonic() if self._pose is not None else None

    def ready(self) -> bool:
        return self._pose is not None

    def get_pose(self) -> Pose | None:
        return self._pose

    def healthy(self) -> bool:
        return self.health().healthy

    def health(self) -> LocalizationHealth:
        ready = self.ready()
        age_ms = (
            None
            if not ready or self._received_monotonic_s is None
            else max(0.0, (time.monotonic() - self._received_monotonic_s) * 1000.0)
        )
        fresh = age_ms is not None and age_ms <= MAX_POSE_AGE_MS
        return LocalizationHealth(
            healthy=ready and fresh,
            source="mock",
            timestamp_s=self._pose.timestamp_s if self._pose is not None else None,
            age_ms=age_ms,
            message="模拟位姿，不代表真实定位质量",
        )

    def set_pose(self, pose: Pose) -> None:
        self._pose = pose
        self._received_monotonic_s = time.monotonic()
