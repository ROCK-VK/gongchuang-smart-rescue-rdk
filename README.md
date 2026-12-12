# 工创智能救援机器人 · RDK X5 上位机与通信协议开源方案

[![Platform](https://img.shields.io/badge/Platform-RDK%20X5%20%2B%20Windows-087F8C)](https://github.com/ROCK-VK/gongchuang-smart-rescue-rdk)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB)](https://www.python.org/)
[![GUI](https://img.shields.io/badge/GUI-PySide6%20(Qt6)-41CD52)](https://doc.qt.io/qtforpython-6/)
[![Model](https://img.shields.io/badge/Model-YOLO11n%20(V7%20ONNX)-FF6F00)](#v7-视觉模型onnx)
[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

面向 **2026 全国大学生工程实践与创新能力大赛 · 智能救援赛项**（上海省一，校内双车对抗赛前模拟单局 **70 分**）的 **RDK X5 上位机完整开源仓库**。

本仓库开源本人负责的全部上位机核心部分，包括：
- **RDK X5 板端全自主决策状态机（状态 8 本地闭环）**
- **RDK X5 视觉采集、BPU YOLO11n 推理、LAB 视觉特征提取与 HTTP/WebSocket 服务端**
- **RDK ↔ STM32 定长二进制通信协议规范（v0.9.3，`AA 55 ... 0D`）与串口透传网关**
- **两款 Windows (PySide6) 桌面端控制台源码与开箱即用 EXE（视觉/LAB 阈值调试终端 + 定位/状态机调试与运行终端）**
- **V7 最新版 YOLO11n ONNX 视觉模型**

> 说明：STM32 底层电机控制与机构固件由电控队友负责，不包含在本仓库中；本仓库完整公开上位机接口与通信协议，便于按协议对接任意下位机底盘。

---

## 实车对抗演示视频

> 🎬 **Bilibili 视频**：[【【已坠机】上海工创智能救援省一，单局70分，双车对抗赛前模拟，再见了所有的国赛 | 2026 工程实践与创新能力大赛】](https://www.bilibili.com/video/BV1LdkazVE95?vd_source=e05b56167e0b4935a5bbc96196d704a5)

---

## 系统架构

```mermaid
flowchart LR
    subgraph PC["Windows 桌面端 (PySide6)"]
        VC["RDKVisionConsole<br/>实时图传 / YOLO叠框 / LAB阈值调试 / 本地录像"]
        LC["LocalizationConsole<br/>3m×3m 矢量地图 / 状态1~8调试 / 状态8参数同步 / 手动遥控"]
    end

    subgraph RDK["RDK X5 上位机 (Linux / ROS 2 / BPU)"]
        VS["rdk_vision_server<br/>USB MJPEG 采集 / BPU YOLO11n / LAB特征 / HTTP:8765 / WS:8767"]
        S8["rdk_decision (State 8)<br/>离场撞散 / 目标锁定 / 单目测距 / 检视投票 / 返航 / 安全区方正推进"]
        GW["UART-TCP Gateway<br/>TCP:8768 ↔ /dev/ttyS1 (115200 8N1)"]
    end

    subgraph MCU["下位机 (未开源，按协议对接)"]
        STM["STM32 底盘与执行机构<br/>全向运动 / 轮式里程计 30Hz / 舵机与抓手 / 实体按键"]
    end

    VC <-->|"HTTP 8765 / JPEG WS 8767"| VS
    LC <-->|"HTTP 8765 (配置同步与观测)"| VS
    LC <-->|"TCP 8768 (AA 55 ... 0D)"| GW
    VS <-->|"实时检测与LAB特征"| S8
    S8 <-->|"TCP 8768 本地闭环"| GW
    GW <-->|"UART 115200 8N1"| STM
```

---

## Windows 桌面端控制台（含开箱即用 EXE）

两款桌面端程序均已打包为 Windows 64 位绿色便携版，可直接前往 [**GitHub Releases**](https://github.com/ROCK-VK/gongchuang-smart-rescue-rdk/releases/latest) 下载解压并双击运行，也可从 `pc_consoles/` 目录直接运行 Python 源码或重新打包。

| 软件名称 | 核心功能 | Release 下载包 |
| :--- | :--- | :--- |
| **`RDKVisionConsole.exe`** | 1280×720 MJPEG 超低延迟预览、BPU YOLO11n 检测框叠加、5/15/20/30 FPS 档位切换、PC 端零负荷录像与抓拍、**LAB 双色（紫色安全区边沿 / 黑色 MIDDLE 直线）阈值滑块调试与二值图实时预览** | `RDKVisionConsole-v1.0.0-win64.zip` |
| **`LocalizationConsole.exe`** | 3m×3m 标准赛场矢量地图与轨迹绘制、**状态 1~8 比赛状态机分步调试与 RDK 状态 8 本地全流程控制**、模型切换与 USB 手动曝光、单目距离采样标定、全向键盘遥控与舵机/爪子测试、HEX 原始报文监视 | `LocalizationConsole-v1.0.0-win64.zip` |

### 1. 视觉与 LAB 阈值调试终端 (`RDKVisionConsole`)

![RDKVisionConsole 视觉终端与 LAB 阈值调试界面](docs/images/rdk_vision_console_lab.png)

### 2. 定位、状态机调试与运行终端 (`LocalizationConsole`)

- **比赛状态机分步调试与状态 8 本地运行控制**：支持离场撞散、找绿块、找任意块、送安全区、回中心、里程计送区、PC 全流程循环（状态 7）及 RDK 本地全流程（状态 8）的一键参数同步与启停管理。

![LocalizationConsole 状态机调试与赛场地图界面](docs/images/localization_console_state.png)

- **底盘手动电控与机构联调面板**：支持 W/A/S/D/Q/E 全向速度控制、空格急停（`0x10 STOP`）、相机俯仰角度预设及大小张爪切换。

![LocalizationConsole 手动电控界面](docs/images/localization_console_manual.png)

---

## 目录结构

```text
gongchuang-smart-rescue-rdk/
├── rdk_decision/                     # RDK 板端自主决策与状态 8 本地比赛控制
│   ├── state8_controller.py          # 状态 8 总控（全自主闭环、实体按键接管、故障断点恢复）
│   ├── safe_delivery_flow.py         # 安全区视觉方正（LAB+YOLO融合）、横移对准与推进退出
│   ├── center_return_flow.py         # 里程计返航与回己方半场中心策略
│   ├── green_flow.py                 # 视觉 PID 对准、找块搜索与转圈逻辑
│   ├── green_target_lock.py          # 目标跟踪锁定（IoU + 中心距离抗跳变）
│   ├── dense_objects.py              # 离场冲刺、找群与撞散策略
│   ├── roi_check.py                  # 低头抓后 ROI 多帧投票与合规性检视
│   ├── target_safety.py              # 安全区内目标过滤与帧新鲜度校验
│   ├── uart_protocol.py              # AA 55 ... 0D 二进制协议编解码与流解析器
│   ├── gateway_client.py             # RDK 本地 TCP 8768 网关客户端
│   └── tests/                        # 协议编解码单元测试
├── rdk_vision_server/                # RDK X5 视觉推理、图传与控制服务端
│   ├── api_server.py                 # HTTP 控制与状态 API（8765）及状态 8 接口挂载
│   ├── runtime.py                    # 相机驱动管理、推理线程调度与状态汇总
│   ├── yolo_detector.py              # RDK X5 BPU (hobot_dnn) YOLO11n 推理封装
│   ├── model_catalog.py              # V7 比赛模型注册表与类别定义
│   ├── state8_lab_features.py        # 状态 8 本地 LAB 安全区边沿与 MIDDLE 直线提取
│   ├── jpeg_ws_server.py             # 硬件 JPEG WebSocket 图传服务（8767）
│   ├── frame_rate_gate.py            # 单槽最新帧抽帧控流（5/15/20/30 FPS）
│   ├── camera_exposure.py            # USB 摄像头曝光读写控制
│   ├── config.json                   # 相机与图传服务配置
│   ├── rdk-vision-console.service    # systemd 守护进程配置
│   └── deploy_rdk_server.ps1         # Windows 一键 SSH/SCP 部署脚本
├── pc_consoles/
│   ├── RDKVisionConsole/             # 视觉与 LAB 阈值调试桌面端源码 + PyInstaller 打包脚本
│   └── LocalizationConsole/          # 定位、状态机调试与运行桌面端源码 + UART 网关 + 打包脚本
├── protocol/
│   └── RDK与STM32通信协议_最新完整规范.md  # v0.9.3 完整二进制通信协议规范
├── models/
│   └── V7/onnx/                      # V7 最新版 YOLO11n ONNX 权重（notrand / rand）
├── scripts/
│   └── rdk_ops.py                    # 基于环境变量配置的 SSH/SFTP 辅助部署工具
└── docs/images/                      # 桌面端软件界面高清截图
```

---

## 核心技术要点

### 1. RDK 本地全自主状态机（状态 8）
- **板端独立闭环**：由 `rdk_decision/state8_controller.py` 在 RDK X5 上直接消费本地 YOLO11n 与 LAB 特征结果，通过本地 TCP `8768` 网关与 STM32 通信；PC 端仅用于赛前参数同步、视觉/地图监看与分步调试。
- **完整比赛流程**：出发动作与场地坐标重定位（`0x18`） → 找物块群与撞散 → 分类寻块与多帧目标锁定 → 视觉 PID 对准与单目测距抓取 → 低头 ROI 多帧投票检视（空爪/错抓自动丢弃恢复） → 里程计返回己方半场中心 → LAB 边沿与 YOLO 融合视觉方正、横移、推进投放 → 安全退出并循环下一趟。
- **实体按键与状态恢复**：支持下位机实体键启动/重启/停止（`0x86`）及状态 8 接管握手（`0x19` / `0x87`），结合重定位回执确认与里程计有效性门控实现异常断点安全停车与恢复。

### 2. RDK ↔ STM32 定长二进制通信协议（v0.9.3）
- 物理链路：RDK X5 `/dev/ttyS1` ↔ STM32 `UART5`（3.3V TTL，`115200 8N1`），由 `pc_consoles/LocalizationConsole/rdk_gateway_v02.py` 透传至 TCP `8768`。
- 通用定长帧结构：`0xAA 0x55 | TYPE (1B) | SEQ (1B) | PAYLOAD (定长小端) | 0x0D`。
- 支持指令与遥测帧：
  - **下发控制（Host → STM32）**：`0x10 STOP`、`0x11 SET_VELOCITY`、`0x13 SET_SERVO`、`0x14 RESET_ODOM`、`0x16 ACTION`（打包动作 1~14）、`0x17 MOVE_DISTANCE`、`0x18 RELOCALIZE_POSE`、`0x19 STATE8_CONTROL`。
  - **状态遥测（STM32 → Host）**：`0x80 ODOM`（30Hz 全局/局部里程计与航向）、`0x81 MOTION_STATE`、`0x82 ACTION_STATE`（含 `QUEUED` 最新槽覆盖语义）、`0x84 SERVO_STATE`、`0x85 RELOCALIZE_RESULT`、`0x86 BUTTON_EVENT`、`0x87 STATE8_CONTROL_RESULT`。
- 完整字节偏移、枚举定义与控制语义请查阅：[RDK与STM32通信协议_最新完整规范.md](protocol/RDK与STM32通信协议_最新完整规范.md)。

### 3. V7 视觉模型（ONNX）
本仓库提供两版 V7 **YOLO11n** 导出模型（输入 `640×640`，适配 RDK X5 OpenExplorer 工具链量化编译为 `.bin` BPU 模型）：

| 模型文件 | 大小 | 检测类别（9 类） |
| :--- | :--- | :--- |
| [`models/V7/onnx/v7notrand_yolo11n_x5.onnx`](models/V7/onnx/v7notrand_yolo11n_x5.onnx) | ~10.0 MB | `BLACK`, `BLUE`, `GREEN`, `ORANGE`, `SAFE_BLUE`, `SAFE_RED`, `Center`, `MIDDLE`, `Departure` |
| [`models/V7/onnx/v7rand_yolo11n_x5.onnx`](models/V7/onnx/v7rand_yolo11n_x5.onnx) | ~10.0 MB | 同上（含额外随机增强训练分支） |

---

## 快速开始

### 1. 直接运行 Windows 桌面端（推荐）
从 [Releases](https://github.com/ROCK-VK/gongchuang-smart-rescue-rdk/releases/latest) 下载 `RDKVisionConsole-v1.0.0-win64.zip` 与 `LocalizationConsole-v1.0.0-win64.zip`，解压后直接双击对应的 `.exe` 即可运行（无需安装 Python 环境）。

### 2. 从源码运行 Windows 桌面端
环境要求：Python 3.10+，安装依赖：
```bash
pip install PySide6 opencv-python numpy websocket-client pyinstaller
```

运行视觉终端 / 定位控制终端：
```bash
python pc_consoles/RDKVisionConsole/main.py
python pc_consoles/LocalizationConsole/main.py
```

如需本地重新打包为 EXE：
```powershell
powershell -ExecutionPolicy Bypass -File pc_consoles/RDKVisionConsole/build_exe.ps1
powershell -ExecutionPolicy Bypass -File pc_consoles/LocalizationConsole/build_exe.ps1
```

### 3. 部署至 RDK X5 开发板
1. 将 `models/V7/onnx/` 下的 ONNX 模型经地瓜 OpenExplorer 工具链量化编译为 RDK X5 `.bin` 模型，放入板端 `/userdata/rdk_vision_console/models/V7_20261119/`。
2. 部署视觉与控制服务：
   ```powershell
   cd rdk_vision_server
   .\deploy_rdk_server.ps1 -RdkIp <RDK_IP>
   ```
3. 将 `rdk_decision/` 上传至板端 `/userdata/rescue_app/`，并将 `pc_consoles/LocalizationConsole/rdk_gateway_v02.py` 作为串口透传服务运行在板端 TCP `8768` 端口（连接 `/dev/ttyS1`）。
4. 更多接口与服务管理命令见 [rdk_vision_server/README.md](rdk_vision_server/README.md) 与 [rdk_decision/README.md](rdk_decision/README.md)。

---

## License

本项目采用 [MIT License](LICENSE) 开源，欢迎交流与二次开发。
