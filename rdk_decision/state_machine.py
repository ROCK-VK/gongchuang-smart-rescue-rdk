"""普通 Python 比赛流程；不直接接触 ROS2、BPU 或 UART 协议。"""

import logging
from enum import Enum, auto

from chassis import Chassis
from config import AppConfig
from localization import Localization
from perception import Perception

logger = logging.getLogger(__name__)


class TaskState(Enum):
    INIT = auto()
    SEARCH = auto()
    APPROACH_TARGET = auto()
    RESCUE = auto()
    GO_SAFE_ZONE = auto()
    FINISHED = auto()


class RescueStateMachine:
    """每次调用 step() 推进一小步，便于后续接入真实传感器和底盘。"""

    def __init__(
        self,
        perception: Perception,
        localization: Localization,
        chassis: Chassis,
        config: AppConfig,
    ) -> None:
        self.perception = perception
        self.localization = localization
        self.chassis = chassis
        self.config = config
        self.state = TaskState.INIT
        self._target_label = "物块"

    @property
    def finished(self) -> bool:
        return self.state is TaskState.FINISHED

    def step(self) -> None:
        if self.finished:
            return

        if self.state is TaskState.INIT:
            if not self.localization.ready() or not self.localization.healthy():
                logger.info("INIT：等待定位就绪且数据新鲜")
                return
            health = self.localization.health()
            logger.info("INIT：定位就绪，来源=%s", health.source)
            self._transition(TaskState.SEARCH)
            return

        if self.state is TaskState.SEARCH:
            target = self.perception.get_target(self._target_label)
            if target is None:
                logger.info("SEARCH：暂未发现目标")
                return
            logger.info("SEARCH：发现 %s，置信度=%.2f", target.label, target.confidence)
            self._target_label = target.label
            self._transition(TaskState.APPROACH_TARGET)
            return

        if self.state is TaskState.APPROACH_TARGET:
            if not self.localization.ready() or not self.localization.healthy():
                self.chassis.stop()
                logger.warning("APPROACH_TARGET：定位未就绪或数据过期，停止底盘")
                return

            target = self.perception.get_target(self._target_label)
            if target is None:
                self.chassis.stop()
                logger.info("APPROACH_TARGET：目标丢失，返回搜索")
                self._transition(TaskState.SEARCH)
                return

            if target.near:
                self.chassis.stop()
                self._transition(TaskState.RESCUE)
                return

            max_error = max(self.config.max_center_error_px, 1.0)
            normalized_error = max(-1.0, min(1.0, target.center_error_px / max_error))
            yaw_rate = -normalized_error * self.config.max_turn_rate_rps
            self.chassis.set_velocity(
                vx_mps=self.config.approach_speed_mps,
                vy_mps=0.0,
                yaw_rate_rps=yaw_rate,
            )
            return

        if self.state is TaskState.RESCUE:
            self.chassis.stop()
            self.chassis.perform_action("rescue")
            self._transition(TaskState.GO_SAFE_ZONE)
            return

        if self.state is TaskState.GO_SAFE_ZONE:
            self.chassis.stop()
            logger.info("GO_SAFE_ZONE：安全区行进方案尚未实现，保持停止")

    def _transition(self, new_state: TaskState) -> None:
        logger.info("状态切换：%s → %s", self.state.name, new_state.name)
        self.state = new_state
