"""底层适配入口；未来所有 rclpy、topic、QoS 和 callback 都集中在本文件。"""

from dataclasses import dataclass

from chassis import Chassis, MockChassis
from config import AppConfig
from localization import Localization, MockLocalization
from perception import MockPerception, Perception


@dataclass(frozen=True)
class ApplicationAdapters:
    perception: Perception
    localization: Localization
    chassis: Chassis


def create_adapters(config: AppConfig) -> ApplicationAdapters:
    """创建应用依赖；第一阶段固定使用 mock，不连接 ROS 或真实底盘。"""

    if not config.mock_mode:
        raise NotImplementedError(
            "真实 ROS2/底盘适配尚未接入；当前请保持 mock_mode=True。"
        )

    localization = MockLocalization()
    chassis = MockChassis()
    perception = MockPerception.demo()
    return ApplicationAdapters(
        perception=perception,
        localization=localization,
        chassis=chassis,
    )
