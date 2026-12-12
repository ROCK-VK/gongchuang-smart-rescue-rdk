"""向比赛逻辑提供底盘动作接口，当前只实现 mock，不访问串口或电机。"""

import logging
from typing import Protocol

logger = logging.getLogger(__name__)


class Chassis(Protocol):
    """速度使用车体坐标（+X前、+Y左、yaw逆时针）。"""

    def stop(self) -> None: ...

    def set_velocity(self, vx_mps: float, vy_mps: float, yaw_rate_rps: float) -> None: ...

    def perform_action(self, name: str) -> None: ...


class MockChassis:
    """记录控制调用，不会驱动真实小车。"""

    def __init__(self) -> None:
        self.commands: list[str] = []

    def stop(self) -> None:
        self.commands.append("STOP")
        logger.info("[MOCK底盘] STOP")

    def set_velocity(self, vx_mps: float, vy_mps: float, yaw_rate_rps: float) -> None:
        command = (
            f"VELOCITY vx={vx_mps:.2f} m/s, vy={vy_mps:.2f} m/s, "
            f"yaw_rate={yaw_rate_rps:.2f} rad/s"
        )
        self.commands.append(command)
        logger.info("[MOCK底盘] %s", command)

    def perform_action(self, name: str) -> None:
        self.commands.append(f"ACTION {name}")
        logger.info("[MOCK底盘] ACTION %s", name)
