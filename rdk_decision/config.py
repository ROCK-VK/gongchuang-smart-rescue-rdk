"""比赛应用配置；当前坐标和阈值只用于 mock 演示。"""

from dataclasses import dataclass


@dataclass(frozen=True)
class AppConfig:
    """应用运行参数，真实比赛前应替换演示坐标和速度。"""

    mock_mode: bool = True
    demo_max_steps: int = 20
    approach_speed_mps: float = 0.12
    max_turn_rate_rps: float = 0.8
    max_center_error_px: float = 320.0
