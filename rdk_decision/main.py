"""未来比赛程序入口；当前以 mock 数据运行已实现的示例流程。"""

import logging

from config import AppConfig
from ros_adapter import create_adapters
from state_machine import RescueStateMachine, TaskState


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )

    config = AppConfig()
    adapters = create_adapters(config)
    task = RescueStateMachine(
        perception=adapters.perception,
        localization=adapters.localization,
        chassis=adapters.chassis,
        config=config,
    )

    for _ in range(config.demo_max_steps):
        task.step()
        if task.state is TaskState.GO_SAFE_ZONE:
            task.step()
            logging.info("后续安全区流程待实现；示例在此停止。")
            return
        if task.finished:
            logging.info("比赛示例流程完成（mock；未连接真实机器人）")
            return

    raise RuntimeError("示例流程未在 demo_max_steps 内完成")


if __name__ == "__main__":
    main()
