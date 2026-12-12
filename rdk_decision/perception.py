"""向比赛逻辑提供简单的目标检测结果，不暴露 BPU 或图像处理细节。"""

from dataclasses import dataclass
from typing import Protocol, Sequence


@dataclass(frozen=True)
class Detection:
    """已整理好的目标信息；正的中心误差表示目标位于画面中心右侧。"""

    label: str
    confidence: float
    center_error_px: float
    near: bool = False


class Perception(Protocol):
    def get_detections(self) -> list[Detection]: ...

    def get_target(self, label: str = "物块") -> Detection | None: ...

    def target_visible(self, label: str = "物块") -> bool: ...


class MockPerception:
    """按预设帧序列返回检测结果，供离线演示状态机。"""

    def __init__(self, frames: Sequence[Sequence[Detection]]) -> None:
        self._frames = tuple(tuple(frame) for frame in frames)
        self._frame_index = 0

    @classmethod
    def demo(cls) -> "MockPerception":
        return cls(
            frames=(
                (),
                (Detection("物块", 0.91, center_error_px=92.0),),
                (Detection("物块", 0.93, center_error_px=34.0),),
                (Detection("物块", 0.95, center_error_px=6.0, near=True),),
            )
        )

    def get_detections(self) -> list[Detection]:
        if not self._frames:
            return []
        index = min(self._frame_index, len(self._frames) - 1)
        self._frame_index += 1
        return list(self._frames[index])

    def get_target(self, label: str = "物块") -> Detection | None:
        candidates = [item for item in self.get_detections() if item.label == label]
        return max(candidates, key=lambda item: item.confidence, default=None)

    def target_visible(self, label: str = "物块") -> bool:
        return self.get_target(label) is not None
