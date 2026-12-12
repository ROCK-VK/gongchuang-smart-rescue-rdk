# RDK 比赛应用层

这里是 RDK 本地比赛业务程序源码。`main.py` 保留独立 mock 示例；供 RDK Vision Console 状态8调用的真实控制入口是 `state8_controller.py`。状态8由 RDK 本地读取 YOLO 结果并决策，通过 8768 网关向 STM32 发动作帧；PC 只同步配置并显示视频、识别、里程计、航向和流程阶段。

## 从哪里启动

在本目录运行：

```text
python -X utf8 main.py
```

`main.py` 是独立 mock 示例的入口，默认 `mock_mode=True`，不会驱动车辆。状态8由 `rdk_x5_vision/rdk_server/api_server.py` 在 HTTP 服务启动时装载 `State8Controller`；状态8接口仅在明确收到启动请求或逻辑 START 事件后申请接管。

## 数据如何流动

- **一帧视觉数据：**真实接入时，保留现有相机、JPEG 硬件编解码、GDC 和 YOLO BPU 实现；底层检测结果由适配层整理成 `Detection`，上层只通过 `get_detections()`、`get_target()`、`target_visible()` 使用。当前示例由 `MockPerception` 提供预设帧。
- **位姿：**业务层只调用 `ready()`、`healthy()`、`get_pose()` 和 `health()`；`Pose` 提供 `x/y/yaw/timestamp_s`，健康信息提供来源、数据年龄和 freshness。`timestamp_s` 是样本来源时间，`age_ms` 是本机接收后的新鲜度年龄。真实接入时 ROS 2 位姿消息由 `ros_adapter.py` 转成此接口；VIO、topic、QoS 和 callback 不进入状态机。当前示例使用 `MockLocalization`。
- **状态8到底盘：**`State8Controller` 使用已有 `GatewayClient` / `uart_protocol.py` 收发 ODOM、动作、速度、位置重定位和实体按键帧。决策循环在 RDK 运行，不经过 PC 的逐帧判定。
- **视觉方正特征：**状态8启用时，`yolo_detector.py` 在本地对当前帧运行 LAB 紫色安全区下沿/连续黑线提取，并把结果和 YOLO detections 一起暴露给控制器；阈值来自 PC 上的 RDKVisionConsole `settings.json`。

## 如何改比赛流程

以后主要修改 `state_machine.py` 中的状态和转换；搜索目标类别、接近策略等参数集中在 `config.py`。感知输出格式改动放在 `perception.py`，定位来源改动放在 `localization.py`，底盘具体接入放在 `chassis.py` / `ros_adapter.py`。

## mock 示例流程

```text
INIT → SEARCH → APPROACH_TARGET → RESCUE → GO_SAFE_ZONE（待实现，保持停止）
```

此流程只服务本地 mock 示例，不代表 RDK 状态8的比赛流程。

## 状态8本地全流程

- UI 在收到出发点重定位匹配 `0x85 status=0` 后保存起点和航向；“同步本地参数”将起点、速度、相机角度、状态6视觉校正开关、LAB阈值以及单目测距样本上传到 RDK。
- RDK 启动后先发 `0x19 ARM/REARM`，只有匹配的 `0x87 status=1` 才开始状态7逻辑；旧 STM32 固件没有 `0x87` 时会超时拒绝运行，不发送状态流程动作。
- 实体键3上报 `0x86 button_id=1`，用于启动或重启。运行中重启等待 `STOP_ONCE` 受理和后续 `0x81` 空闲后再发 ARM。实体键2本地停车并执行收爪，同时通知 RDK 清除自动流程。
- PC 控制连接在 RDK 确认本地接管期间拒绝速度、动作、相机和重定位帧，避免 PC 与 RDK 两个控制器同时发令。停止/退出状态8从状态8 API 管理；收到 DISABLE 确认后才释放 PC 控制。
- 状态8由视觉服务加载，依赖 `state8_controller.py`、同目录流程模块和视觉服务的 `state8_lab_features.py`。UART 网关需支持转发 0x19，并保留 0x86/0x87 上报。

## 每个 Python 文件做什么

- `main.py`：创建运行依赖并启动比赛状态机。
- `state_machine.py`：用普通 Python 描述比赛状态、动作和状态切换。
- `perception.py`：定义目标检测的简单业务接口并提供模拟检测序列。
- `localization.py`：定义位姿与定位健康接口并提供模拟定位。
- `chassis.py`：定义底盘动作接口并提供不连接硬件的模拟底盘。
- `ros_adapter.py`：集中放置未来 ROS 2 订阅、发布、QoS 与 callback 的接入点，目前只组装 mock。
- `uart_protocol.py`：提供当前协议帧编解码，不自行打开设备。
- `gateway_client.py`：提供需显式连接的 TCP 网关收发接口，不自动发送或后台续发。
- `config.py`：集中保存当前示例使用的开关和参数。
- `__init__.py`：将目录标记为 Python 包。

## 本地代码与 RDK 部署

状态8控制器、视觉 API、LAB 特征提取和 UART 网关分为独立模块。部署后需在 PC 同步起点、航向和流程参数，随后用匹配的 0x87 ARMED 回执确认启用。设备部署与实车核验记录见项目日志。

现有底层工程保持原目录和实现，例如 `rdk_x5_vision/`、`LocalizationMonitor/` 及 `d435i_vins_poc/`；本阶段不迁移它们，避免影响当前服务和正在进行的定位任务。以后新增的比赛业务代码放在本目录。

`d435i_vins_poc` 是独立定位研发工程，`rescue_app` 不导入、不复制、不依赖它的内部实现。定位方案冻结后，只通过稳定外部接口（例如 ROS 2 pose topic）接入；更换 VIO 算法不应改变 `state_machine.py`。

## 当前接入边界

`main.py` 保留不驱动车辆的 mock 演示流程。状态8通过视觉服务读取 YOLO 与 LAB，使用 `GatewayClient` 连接8768并等待匹配的 `0x87 ARMED` 回执后启动。本地流程结束时通过 DISABLE 释放 PC 控制。

相机物理 2 号（协议 ID 1）可调用 `GatewayClient.set_camera_degrees(90)` 输入 0～180 整数度；编码时自动乘 10 以保持线上 0.1° 单位。舵机运行时即时更新目标需电控按 v0.5 联调稿实现，尚未确认烧录。
