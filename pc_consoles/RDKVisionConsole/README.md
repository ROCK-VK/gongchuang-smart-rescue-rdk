# RDKVisionConsole (重构轻量版 · 专为 USB 摄像头优化)

专为智能救援比赛设计的 RDK X5 视觉控制台（Windows 桌面客户端）。针对 **USB 1280×720 MJPEG 摄像头** 进行深度定制与架构重构，彻底解决旧版 30 FPS 录像导致板端卡死、断网与意外重启的严重缺陷。

---

## 核心重构与特性

1. **零负荷本机高清录像（彻底解决 30 FPS 崩溃与断联）**：
   - **痛点根治**：旧版将 30 FPS 录像任务直接放在 RDK X5 板端执行，导致 SD 卡/eMMC 写入与硬件编码器瞬态功耗剧增，在 5V 3A 供电或高负载下极易造成欠压重启、USB Hub 掉线或网络断连。
   - **全新方案**：录像完全由 Windows 客户端在本地后台线程完成。PC 直接将接收到的高帧率 MJPEG 流封装写入本地 MP4 视频，**RDK 端无任何额外计算与 I/O 负担，功耗零增加，彻底杜绝板端重启与断联！**
   - **秒级即录即看**：停止录像后文件已直接保存在 Windows 本地（无需漫长的 Wi-Fi 下载等待和 SHA-256 校验）。

2. **超低延迟 1280×720 MJPEG 预览**：
   - 专用后台 QThread 直连 RDK JPEG WebSocket（`ws://{ip}:8767/ws/usb_camera`）。
   - 采用单槽最新帧原子更新策略（Drop-old-on-arrival），视频延迟严格限制在 50 ms 以内，杜绝帧积压和画面拖影。

3. **YOLO 目标检测框流畅叠加**：
   - 适配板端 YOLO11n BPU 目标检测结果。
   - 检测框按类别（GREEN / BLACK / ORANGE / BLUE / SAFE_RED / SAFE_BLUE / CENTER）自适应高对比色彩渲染，标注类别名称与置信度。
   - 支持一键快捷“开启 / 关闭 YOLO”；关闭时自动停止网络轮询，杜绝无意义的网络消耗。

4. **帧率快捷平滑切换**：
   - 支持 5 FPS / 15 FPS / 20 FPS / 30 FPS 档位一键切换，同步调整 RDK 采集与图传带宽。

5. **实用调试工具**：
   - **抓拍（Snapshot）**：毫秒级将当前帧以原始无损 JPEG 格式保存至本地。
   - **全屏 / 放大预览**：支持双击视频画面或点击按钮切换全屏模式（按 Esc 或 F11 退出）。
   - **一键打开目录**：快速在文件资源管理器中定位录像与抓拍文件。
   - **实时链路诊断**：状态栏实时统计“接收 FPS、渲染 FPS、图传码率、YOLO 推理 FPS、丢帧数”。

---

## 快速使用

### 方式一：运行构建好的可执行文件
直接双击运行：
```text
dist\RDKVisionConsole\RDKVisionConsole.exe
```

### 方式二：源码直接运行
在工作区根目录下：
```powershell
python pc_consoles/RDKVisionConsole/main.py
```

---

## 重新打包 EXE

若对界面或逻辑进行了修改，可在 PowerShell 中运行自动化构建脚本：
```powershell
powershell -ExecutionPolicy Bypass -File "pc_consoles/RDKVisionConsole/build_exe.ps1"
```
构建产物将输出至 `dist\RDKVisionConsole\` 目录。
