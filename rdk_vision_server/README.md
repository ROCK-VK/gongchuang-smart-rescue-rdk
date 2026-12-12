# RDK X5 Vision Console 服务端

当前服务提供 HTTP 控制 API 与 JPEG WebSocket 预览，支持 IMX219 RGB、D435i IR1、D435i RGB 与 UVC USB 摄像头单画面预览；双画面为左右排列的 IMX219 + 可选 D435i IR1/RGB/USB。USB UVC 由 `hobot_usb_cam` 管理，`config.json` 的 `autostart_on_boot` 控制相机 ROS 驱动是否随 Vision Console 服务启动；默认 USB 启动时检查 V4L2 设备占用，设备出现即可启动采集；备用相机和后台恢复仍使用 ROS 状态检查。USB 原生 MJPEG 为 1280×720@30；预览采用 latest-frame 抽帧后原始 JPEG 直通，不解码、不经 GDC、不重编码。YOLO 使用独立硬件 JPEG 解码支路从同一原始相机流生成 NV12；不做畸变矫正，因此预览与检测框使用相同的原始图像坐标。D435i IR1 为 640×480 `mono8`，RGB 为 1280×720 `rgb8`；两者各自经 NV12 归一化后送入 RDK 硬件 JPEG。RealSense 驱动同时启用 IR1/IR2、RGB 和 IMU，但关闭 Depth/PointCloud；VINS 定位仍使用独立的 IR1/IR2/IMU rosbag 链路。USB 摄像头用于预览和 YOLO 检测，不作定位输入；本地录像/抓拍仍固定 IMX219。USB GDC PoC 源码保留，但不在当前链路中运行。独立 MJPEG HTTP 服务、RTSP 和 MediaMTX 不属于活动预览链路。

IMX219 当前固定连接 RDK X5 的 **CAM1**：`config.json` 中 `mipi_channel: 0`（`mipi_host0`）。CAM2 对应 `mipi_host2` / `mipi_channel: 2`。服务不会自动扫描接口；换接口时需在 RDK 配置中改通道并重启服务。MIPI 排线只能在 RDK 完全断电后插拔。

## 活动端口

| 端口 | 用途 |
| --- | --- |
| TCP 8765 | HTTP 控制与状态 API |
| UDP 8766 | RDK 自动发现 |
| TCP 8767 | 硬件 JPEG 帧的二进制 WebSocket |

旧版静态调试网页源码仍在 `tools/camera_web_viewer/`，本服务不会启动它或 `web_video_server`。

## 部署

在 Windows PowerShell 运行：

```powershell
cd rdk_vision_server
$RdkIp = "<RDK_IP>" # 替换为 RDK X5 当前局域网/热点 IP
.\deploy_rdk_server.ps1 -RdkIp $RdkIp
```

脚本通过 OpenSSH/SCP 部署到 `/userdata/rdk_vision_console/rdk_server/`，更新并启动 `rdk-vision-console.service`。它会清理本项目目录内旧的 MJPEG 转换脚本和 RTSP/MediaMTX 文件，不会卸载系统软件包。热点 DHCP 地址变化时，传入 RDK 当前 IP。

当前 USB 设置以 RDK 板端 `/userdata/rdk_vision_console/rdk_server/config.json` 为准；本机配置文件不自动覆盖板端现值。GDC PoC 的 C++ 源码和构建脚本位于`../usb_lens_gdc_poc/rdk_live_node/`，但 USB 预览当前不启用 GDC。

## 服务管理与诊断

通过 SSH 或 RDK Studio 终端执行：

```bash
systemctl status rdk-vision-console --no-pager
journalctl -u rdk-vision-console -n 100 --no-pager
curl http://127.0.0.1:8765/api/status
cat /userdata/rdk_vision_console/camera_status.json
```

服务按配置启动相机节点并监视真实 ROS 图像帧。USB 摄像头在 `cameras.usb_camera.autostart_on_boot` 为 `true` 时随服务启动。默认源为 USB 时，首张有效图像到达后自动启动 JPEG WebSocket 预览，首次连接复用已就绪的预览；YOLO 按已保存的开关独立启动。若 `/image_raw` 没有新图像，相关 IMX219 预览/抓拍/录像会拒绝开始并返回错误；需要先恢复 MIPI 相机采集。

## HTTP API

| 方法 | 路径 | 请求示例/作用 |
| --- | --- | --- |
| GET | `/health` | 服务健康 |
| GET | `/api/status` | 相机帧状态、预览、录像、存储、CPU/内存/温度 |
| GET | `/api/detections` | 当前 YOLO 检测框、类别、置信度和数据新鲜度；供桌面 EXE 叠框显示 |
| GET | `/api/storage` | 存储总量与可用空间 |
| GET | `/api/recordings` | 最近 session metadata |
| GET | `/api/recordings/download?path=<recording_id>` | 下载已结束的 MP4；响应带文件大小、SHA-256 和一次性清理令牌 |
| POST | `/api/camera/select` | `{"camera":"imx219"}`；检查图像后启动单路 JPEG WS |
| POST | `/api/capture/fps` | `{"fps":5}`、`15`、`20` 或 `30`；设置PC预览/本地录像输出目标，不重启相机；USB相机与YOLO输入保持30 FPS；录像期间拒绝切换 |
| POST | `/api/display/single` | 兼容入口，效果同上 |
| POST | `/api/display/dual` | 启动左右两路预览；可传 `{"secondary_camera":"usb_camera"}` 或 `d435i_rgb`，默认 `d435i`（IR1）；左侧固定 IMX219 |
| POST | `/api/record/start` | `{"camera":"imx219"}`；在 RDK 本地开始录制 |
| POST | `/api/record/stop` | `{}`；停止录制并生成 metadata |
| POST | `/api/recordings/delete-after-transfer` | 仅当 `recording_id`、大小、SHA-256 与本次下载令牌均匹配时删除 RDK 原 MP4；metadata 保留传输记录 |
| POST | `/api/snapshot` | `{"camera":"imx219"}`；保存一张图到 RDK |

`GET /api/status` 分别返回相机源实测 FPS、RDK工作输出目标/实测 FPS、预览和录像目标 FPS；相机信息中会列出 D435i IR1 640×480 与 IMX219 1280×720 的实际分辨率。

## 视频地址与编码

- IMX219 JPEG WS：`ws://<RDK-IP>:8767/ws/imx219`
- D435i IR1 JPEG WS：`ws://<RDK-IP>:8767/ws/d435i`
- D435i RGB JPEG WS：`ws://<RDK-IP>:8767/ws/d435i_rgb`
- UVC USB 摄像头 JPEG WS：`ws://<RDK-IP>:8767/ws/usb_camera`
- HTTP 状态：`http://<RDK-IP>:8765/api/status`

RDK 的 `frame_rate_gate.py` 使用深度 1 的最新帧槽按所选挡位抽样 USB 原始 JPEG 预览；USB 相机采集目标和 YOLO 输入目标分别保持 30 FPS。预览输出可选 5/15/20/30 FPS，不改变相机或 YOLO 频率。YOLO 支路独立硬件解码相机 MJPEG 到原始 NV12，不经过 GDC 或畸变矫正。每条 WebSocket binary message 是一张完整 JPEG；`jpeg_ws_server.py` 保存最新帧，慢客户端不建立历史帧 FIFO。PC 接收线程和 Qt 显示层也只保留最新帧。

## YOLO 框选

选择USB摄像头预览时，`yolo_detector.py`在RDK BPU上默认运行V4 `v4notrand_yolo11n_x5_bayese_640x640_nv12.bin`，从硬件解码的原始NV12话题取最新帧；不做GDC畸变矫正。模型类别顺序为 BLACK、BLUE、GREEN、ORANGE、SAFE_BLUE、SAFE_RED、Center、MIDDLE、Departure（ID 8）。置信度阈值为0.50、同类NMS IoU阈值为0.70，不做跨帧运动滤波。检测线程不受5/15/20/30 FPS预览输出档位限制，按可用的新帧推理；检测结果通过`GET /api/detections`给Windows EXE绘制。

默认模型位于 `/userdata/rdk_vision_console/models/V4_20261115/`。旧 V3/V2 和随机版模型保留在各自版本目录，切换模型只改 `RuntimeManager.YOLO_MODEL_PATH`。当前 RDK OS 为 3.4.1，worker 使用系统自带 `hobot_dnn.pyeasy_dnn` 的 `forward()`；为兼容当前板端，不读取有兼容问题的 TensorProperties 元数据，模型输出形状依据 `hrt_model_exec model_info` 核对。

## 录像和抓拍

- 录像根目录：`/userdata/recordings/YYYY-MM-DD/session_NNN/`
- MP4 位于 session 的 `imx219/` 子目录；`metadata.json` 记录来源、时间、分辨率/FPS目标、ROS topic 与媒体属性。
- 抓拍位于 `/userdata/recordings/YYYY-MM-DD/snapshots/`。
- 录像支路独立于 JPEG WS：`/image_raw` → `hobot_codec_republish` 硬件 H.264（输入30、输出所选挡位）→ `h264_mux_bridge.py` → MP4。停止录制后用 ffprobe 读取媒体属性（如果板端安装了 ffprobe）。
- 工作挡位可选5/10/30。2026-10-21 在 RDK 实测：工作话题5档/10档分别持续12秒为5.002/10.002 FPS；WebSocket分别为5.15/10.12 FPS；MP4分别为4.899/9.937 FPS。图像均为1280×720，原始相机源约30 FPS。`bitrate_kbps_target=10000` 目前只写入 metadata，没有作为码率参数传给 `hobot_codec_republish`；实测文件码率需以 ffprobe 结果为准。
- 本轮早先数次录像会话未收到有效 H.264 帧；随后5与10 FPS样本连续成功。帧率验证已通过，编码器偶发启动/短录像可靠性仍需观察。
- 开始录制前会确认 `/image_raw` 最近有帧、分辨率为 1280×720且空间足够。正常停止后 MP4 才完成封装；板端断电可能损坏未 finalize 的文件。
- 每段录像结束后 metadata 会标记 `pc_transfer.status=pending`。客户端下载到 Windows 临时文件，核对 `Content-Length` 与 SHA-256 并原子改名后，才调用清理接口；RDK 再次校验令牌、大小和 SHA-256 后删除 MP4，并将 metadata 标记为完成。任何下载/校验失败都会保留 RDK 原文件。
- Preview JPEG WS 可以在 IMX219、D435i IR1、D435i RGB 三种源间切换。Single 时只启动所选源的预览支路；Dual 时只启动 IMX219 和所选 D435i 源。D435i RGB/IR 的预览归一化器也随活动源停止/启动，避免非活动 D435i 源继续做图像转换。
- 客户端连接会自动同步 metadata 中有正常停止时间、文件仍存在且未标记录制错误的 MP4；中断或失败的录像不会自动删除。同步成功后清理对应 RDK MP4。旧快照图片不在自动同步范围内。RDK 保存的 session `metadata.json` 会保留。
