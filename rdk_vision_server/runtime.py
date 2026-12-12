from __future__ import annotations

import json
import hashlib
import hmac
import os
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import secrets
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from pathlib import PurePosixPath

from storage import format_duration, list_recordings, new_recording_dir, storage_status, write_metadata
from model_catalog import DEFAULT_MODEL_ID, PROFILES, model_profile


ROOT = Path(__file__).resolve().parent
ROS_SETUP = Path("/opt/tros/humble/setup.bash")
STATUS_FILE = Path(os.environ.get("RDKVISION_STATUS", "/userdata/rdk_vision_console/camera_status.json"))


class ApiError(RuntimeError):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


@dataclass
class ChildProcess:
    process: subprocess.Popen
    log_path: Path


class RuntimeManager:
    YOLO_PROCESS_NAME = "yolo_detector_usb_camera"
    YOLO_MODEL_PATH = Path(model_profile(DEFAULT_MODEL_ID)['path'])
    # This file is an IPC snapshot for the API/desktop UI, not persistent data.
    # Keep per-frame atomic writes on tmpfs to avoid eMMC latency spikes.
    YOLO_DETECTIONS_PATH = Path("/run/rdk_vision_console/yolo_detections.json")

    def __init__(self, config_path: Path | None = None):
        self.config = json.loads((config_path or ROOT / "config.json").read_text(encoding="utf-8"))
        self.state_root = Path("/userdata/rdk_vision_console")
        self.log_root = self.state_root / "logs"
        self.record_root = Path(self.config["record_root"])
        self.log_root.mkdir(parents=True, exist_ok=True)
        self.record_root.mkdir(parents=True, exist_ok=True)
        self.profile_path = self.state_root / "frame_rate_profile.json"
        self._write_jpeg_ws_active([])
        self.lock = threading.RLock()
        self.stopping = threading.Event()
        self.processes: dict[str, ChildProcess] = {}
        self.normalizers: dict[str, ChildProcess] = {}
        self.frame_rate_gates: dict[str, ChildProcess] = {}
        self.frame_rate_gate_targets: dict[str, int] = {}
        self.preview_sessions: dict[str, dict[str, str]] = {}
        self.monitor: ChildProcess | None = None
        self.active_camera = self.config.get("default_camera", "usb_camera")
        self.dual_camera = "d435i"
        self.display_mode = "single"
        self.recording: dict | None = None
        self.yolo_preference_path = self.state_root / "yolo_preference.json"
        self.yolo_enabled = True
        self.yolo_model_id = DEFAULT_MODEL_ID
        self.model_switching = False
        try:
            self._model_boot_id = Path('/proc/sys/kernel/random/boot_id').read_text(encoding='ascii').strip()
        except OSError:
            self._model_boot_id = None
        try:
            preference = json.loads(self.yolo_preference_path.read_text(encoding="utf-8"))
            if isinstance(preference.get("enabled"), bool):
                self.yolo_enabled = preference["enabled"]
            # An EXE model switch is remembered only for this power cycle.
            if self._model_boot_id and preference.get('model_boot_id') == self._model_boot_id:
                selected = model_profile(preference.get('model_id', DEFAULT_MODEL_ID))
                if Path(selected['path']).is_file():
                    self.yolo_model_id = selected['id']
        except (OSError, ValueError, TypeError, AttributeError):
            pass
        self.YOLO_MODEL_PATH = Path(model_profile(self.yolo_model_id)['path'])
        self.transfer_tokens: dict[str, dict] = {}
        self.frame_rate_options = tuple(sorted({int(value) for value in self.config["frame_rate_options"]}))
        if not self.frame_rate_options:
            raise ValueError("frame_rate_options must not be empty")
        self.selected_fps = int(self.config.get("default_frame_rate", 30))
        if self.selected_fps not in self.frame_rate_options:
            self.selected_fps = self.frame_rate_options[-1]
        try:
            saved = json.loads(self.profile_path.read_text(encoding="utf-8"))
            candidate = int(saved.get("selected_fps"))
            if candidate in self.frame_rate_options:
                self.selected_fps = candidate
        except (OSError, ValueError, TypeError, AttributeError):
            pass
        self._apply_frame_rate_profile()
        self.start_monitor()
        self.usb_bootstrap = threading.Thread(
            target=self._bootstrap_default_usb_preview, name="usb-bootstrap", daemon=True,
        )
        self.usb_bootstrap.start()
        self.camera_bootstrap = threading.Thread(target=self._ensure_camera_nodes_once, name="camera-bootstrap", daemon=True)
        self.camera_bootstrap.start()
        self.yolo_bootstrap = threading.Thread(
            target=self._ensure_yolo_detector_on_boot,
            name="yolo-bootstrap",
            daemon=True,
        )
        self.yolo_bootstrap.start()

    @staticmethod
    def _port_open(host: str, port: int) -> bool:
        try:
            with socket.create_connection((host, port), timeout=0.25):
                return True
        except OSError:
            return False

    def _source_cmd(self, args: list[str]) -> list[str]:
        # systemd already sources the TROS environment for the API process.
        if str(ROS_SETUP.parent) in os.environ.get("AMENT_PREFIX_PATH", "").split(os.pathsep):
            return args
        command = shlex.join(args)
        return ["/bin/bash", "-lc", f"source {shlex.quote(str(ROS_SETUP))} && exec {command}"]

    @staticmethod
    def _hobot_codec_env() -> dict[str, str]:
        """Match the ROS environment configured by D-Robotics' hobot_shm.launch.py."""
        env = os.environ.copy()
        env.update({
            "RMW_IMPLEMENTATION": "rmw_fastrtps_cpp",
            "FASTRTPS_DEFAULT_PROFILES_FILE": "/opt/tros/humble/lib/hobot_shm/config/shm_fastdds.xml",
            "RMW_FASTRTPS_USE_QOS_FROM_XML": "1",
            "ROS_DISABLE_LOANED_MESSAGES": "0",
        })
        return env

    def _spawn(
        self,
        name: str,
        args: list[str],
        ros: bool = True,
        child_env: dict[str, str] | None = None,
    ) -> ChildProcess:
        log_path = self.log_root / f"{name}.log"
        log = open(log_path, "ab", buffering=0)
        command = self._source_cmd(args) if ros else args
        try:
            process = subprocess.Popen(
                command,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                close_fds=True,
                env=child_env,
            )
        finally:
            log.close()
        return ChildProcess(process, log_path)

    def _stop(self, child: ChildProcess | None, timeout: float = 5.0) -> None:
        if child is None:
            return

        # Every child is started in a fresh session, so its PID is also the
        # process-group ID. ros2 launch may exit before all launched nodes do;
        # check and stop the entire group instead of trusting only the leader.
        pgid = child.process.pid

        def group_exists() -> bool:
            try:
                os.killpg(pgid, 0)
                return True
            except ProcessLookupError:
                return False
            except PermissionError:
                return True

        def wait_for_group(seconds: float) -> bool:
            deadline = time.monotonic() + seconds
            while time.monotonic() < deadline:
                child.process.poll()
                if not group_exists():
                    return True
                time.sleep(0.05)
            return not group_exists()

        if not group_exists():
            if child.process.poll() is None:
                try:
                    child.process.wait(timeout=0.5)
                except subprocess.TimeoutExpired:
                    pass
            return
        try:
            os.killpg(pgid, signal.SIGINT)
        except ProcessLookupError:
            return
        if wait_for_group(timeout):
            return
        try:
            os.killpg(pgid, signal.SIGTERM)
        except ProcessLookupError:
            return
        if wait_for_group(2.0):
            return
        try:
            os.killpg(pgid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        wait_for_group(1.0)
        if child.process.poll() is None:
            try:
                child.process.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                pass

    def start_monitor(self) -> None:
        with self.lock:
            if self.monitor and self.monitor.process.poll() is None:
                return
            self.monitor = self._spawn("camera_monitor", [sys.executable, str(ROOT / "camera_monitor.py")])

    def _ros_listing(self, command: str) -> str | None:
        """Return a complete ROS graph listing, or None when discovery failed."""
        try:
            run = subprocess.run(
                self._source_cmd(["ros2", command, "list", "--no-daemon"]),
                capture_output=True, text=True, timeout=5,
            )
            return run.stdout if run.returncode == 0 else None
        except (OSError, subprocess.TimeoutExpired):
            return None

    def _has_recent_camera_frame(self, topic: str) -> bool:
        """Use received image frames as the health signal, not ROS graph discovery.

        The CLI graph can temporarily report zero publishers while the camera
        monitor is already receiving frames. Killing a live driver based on
        that stale graph view causes needless camera restarts and stream loss.
        """
        try:
            data = json.loads(STATUS_FILE.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return False
        now = time.time()
        for camera, options in self.config["cameras"].items():
            if not options.get("enabled", True):
                continue
            if options["topic"] != topic:
                continue
            try:
                age = now - float(data.get(camera, {}).get("last", 0.0))
            except (TypeError, ValueError):
                return False
            return 0.0 <= age < 2.5
        return False

    def _apply_frame_rate_profile(self) -> None:
        """Keep camera capture at its supported rate; sample downstream at the selected rate."""
        for camera, options in self.config["cameras"].items():
            options["capture_fps_target"] = 30
            options["working_fps_target"] = self.selected_fps
            if camera == "imx219":
                options["sensor_mode"] = "1920x1080@30"
            elif camera == "d435i":
                options["sensor_mode"] = "infra1/infra2 640x480@30 + gyro 200Hz + accel 250Hz"
            elif camera == "d435i_rgb":
                options["sensor_mode"] = "color 1280x720@30"
            elif camera == "usb_camera":
                options["sensor_mode"] = "MJPEG 1280x720@30"
        self.config["preview"]["single_fps"] = self.selected_fps

    def _save_frame_rate_profile(self) -> None:
        self.profile_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.profile_path.with_suffix(".tmp")
        temporary.write_text(
            json.dumps({"selected_fps": self.selected_fps}, ensure_ascii=False),
            encoding="utf-8",
        )
        temporary.replace(self.profile_path)

    def _camera_driver_command(self, camera: str) -> list[str]:
        if camera == "imx219":
            return [
                "ros2", "launch", "mipi_cam", "mipi_cam.launch.py",
                f"mipi_channel:={self.config['cameras']['imx219'].get('mipi_channel', 0)}",
                "mipi_io_method:=ros", "mipi_out_format:=nv12",
                "mipi_image_width:=1280", "mipi_image_height:=720",
                "mipi_image_framerate:=30.0",
                "mipi_frame_ts_type:=realtime", "mipi_video_device:=default",
            ]
        if camera == "usb_camera":
            options = self.config["cameras"][camera]
            executable = ROS_SETUP.parent / "lib/hobot_usb_cam/hobot_usb_cam"
            driver = [str(executable)] if executable.is_file() else ["ros2", "run", "hobot_usb_cam", "hobot_usb_cam"]
            return [
                *driver, "--ros-args",
                "--log-level", "warn",
                "-p", f"video_device:={options['device_path']}",
                "-p", "pixel_format:=mjpeg",
                "-p", f"image_width:={options['width']}",
                "-p", f"image_height:={options['height']}",
                "-p", f"framerate:={options['capture_fps_target']}",
                "-p", "io_method:=mmap",
                "-p", "zero_copy:=False",
                "-p", "frame_id:=usb_camera_optical_frame",
                "-r", f"/image:={options['topic']}",
                "-r", f"/camera_info:={options['camera_info_topic']}",
            ]
        return [
            "ros2", "launch", "realsense2_camera", "rs_launch.py",
            "enable_color:=true", "enable_depth:=false",
            "enable_infra1:=true", "enable_infra2:=true",
            "depth_module.infra_profile:=640x480x30",
            "rgb_camera.color_profile:=1280x720x30",
            "enable_gyro:=true", "enable_accel:=true",
            "gyro_fps:=200", "accel_fps:=250", "unite_imu_method:=2",
        ]

    def _bootstrap_default_usb_preview(self) -> None:
        """Warm the default USB preview independently of ROS graph discovery."""
        options = self.config["cameras"].get("usb_camera", {})
        if (self.active_camera != "usb_camera" or not options.get("enabled", True)
                or not options.get("autostart_on_boot", False)):
            return
        device = Path(options["device_path"])
        topic = options["topic"]
        next_attempt = 0.0
        while not self.stopping.is_set():
            if device.exists() and time.monotonic() >= next_attempt:
                try:
                    with self.lock:
                        if (self.stopping.is_set() or self.active_camera != "usb_camera"
                                or self.display_mode != "single" or self.preview_sessions):
                            return
                        if self._has_recent_camera_frame(topic):
                            self._start_preview(["usb_camera"], start_yolo=False)
                            return
                        self._ensure_usb_camera_node()
                except (ApiError, OSError) as exc:
                    print(f"[usb-bootstrap] startup deferred: {exc}", flush=True)
                    next_attempt = time.monotonic() + 2.0
            self.stopping.wait(0.5)

    def _ensure_camera_nodes_once(self) -> None:
        # Discover graph state before starting a driver. If graph discovery
        # fails, fail closed: an empty string must never be interpreted as an
        # empty graph and used to start a second camera process.
        if self.stopping.wait(2.0):
            return
        # Give the primary camera a head start before probing optional ROS
        # drivers. Continue with the watchdog even when USB is unplugged.
        self.usb_bootstrap.join(timeout=8.0)
        missing_since: dict[str, float] = {}
        retry_after: dict[str, float] = {}
        drivers = {
            "imx219": ("camera_imx219", "mipi_cam"),
        }
        if self.config["cameras"].get("d435i", {}).get("autostart_on_boot", False):
            drivers["d435i"] = ("camera_d435i", "camera/camera")
        if self.config["cameras"].get("usb_camera", {}).get("autostart_on_boot", False):
            drivers["usb_camera"] = ("camera_usb_camera", "hobot_usb_cam")
        while not self.stopping.is_set():
            now = time.monotonic()
            nodes = self._ros_listing("node")
            if self.stopping.is_set():
                return
            if nodes is None:
                self.stopping.wait(4.0)
                continue
            for camera, (process_key, node_marker) in drivers.items():
                if self.stopping.is_set():
                    return
                if not self.config["cameras"].get(camera, {}).get("enabled", True):
                    continue
                topic = self.config["cameras"][camera]["topic"]
                with self.lock:
                    child = self.processes.get(process_key)
                if self._has_recent_camera_frame(topic):
                    missing_since.pop(camera, None)
                    continue
                missing_since.setdefault(camera, now)
                if child and child.process.poll() is None:
                    if now - missing_since[camera] < 15.0:
                        continue
                    # A live ROS node can be temporarily silent (USB or DDS
                    # recovery). Leave it alone while the graph confirms it
                    # exists; never kill/relaunch it just because frames lag.
                    if node_marker in nodes:
                        continue
                    self._stop(child)
                    with self.lock:
                        if self.processes.get(process_key) is child:
                            self.processes.pop(process_key, None)
                    retry_after[camera] = now + 5.0
                    continue
                if child is not None:
                    # The launch leader exited; clean up any remaining group
                    # members before considering a fresh launch.
                    self._stop(child)
                    with self.lock:
                        if self.processes.get(process_key) is child:
                            self.processes.pop(process_key, None)
                    retry_after[camera] = now + 5.0
                    continue
                if now < retry_after.get(camera, 0.0) or node_marker in nodes:
                    continue
                with self.lock:
                    if self.stopping.is_set():
                        return
                    try:
                        if camera == "usb_camera":
                            # Reuse the same device-occupancy and child-process
                            # checks as an interactive USB camera selection.
                            self._ensure_usb_camera_node()
                        else:
                            command = self._camera_driver_command(camera)
                            self.processes[process_key] = self._spawn(process_key, command)
                    except Exception as exc:
                        # A missing/busy UVC device must not terminate the
                        # bootstrap loop or trigger duplicate driver launches.
                        print(f"[camera-bootstrap] {camera} start deferred: {exc}", flush=True)
                retry_after[camera] = now + 10.0
                missing_since[camera] = now
            self.stopping.wait(4.0)

    def _ensure_yolo_detector_on_boot(self) -> None:
        """Start USB-camera inference after boot camera frames are healthy.

        Previously, YOLO was started only from _start_preview(), so a headless
        boot had a live camera/API but no detections until a desktop connected.
        """
        camera_options = self.config["cameras"].get("usb_camera", {})
        topic = camera_options.get("topic")
        if not topic or not camera_options.get("enabled", True):
            print("[yolo-bootstrap] USB camera is disabled", flush=True)
            return
        if not self.yolo_enabled:
            print("[yolo-bootstrap] disabled by saved preference", flush=True)
            return
        if not self.YOLO_MODEL_PATH.is_file():
            print(f"[yolo-bootstrap] model missing: {self.YOLO_MODEL_PATH}", flush=True)
            return

        deadline = time.monotonic() + 120.0
        next_attempt = 0.0
        while not self.stopping.is_set() and time.monotonic() < deadline:
            if not self.yolo_enabled:
                return
            if self._has_recent_camera_frame(topic) and time.monotonic() >= next_attempt:
                try:
                    with self.lock:
                        if self.stopping.is_set() or not self.yolo_enabled:
                            return
                        self._start_yolo_detector()
                        child = self.processes.get(self.YOLO_PROCESS_NAME)
                    if child is not None and child.process.poll() is None:
                        print(f"[yolo-bootstrap] detector started: {self.YOLO_MODEL_PATH}", flush=True)
                        return
                    print("[yolo-bootstrap] detector did not start; retrying", flush=True)
                except (ApiError, OSError, RuntimeError) as exc:
                    print(f"[yolo-bootstrap] start failed; retrying: {exc}", flush=True)
                next_attempt = time.monotonic() + 5.0
            self.stopping.wait(1.0)
        if not self.stopping.is_set():
            print("[yolo-bootstrap] timed out waiting for camera/model readiness", flush=True)

    def _camera_snapshot(self) -> dict:
        try:
            data = json.loads(STATUS_FILE.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            data = {}
        now = time.time()
        result = {}
        for camera, options in self.config["cameras"].items():
            if not options.get("enabled", True):
                continue
            item = data.get(camera, {})
            age = now - float(item.get("last", 0.0))
            available = 0.0 <= age < 2.5
            device_present = (
                Path(options["device_path"]).exists()
                if options.get("device_path")
                else available
            )
            result[camera] = {
                "id": camera,
                "name": options.get("name", camera),
                "topic": options["topic"],
                "available": available,
                "device_present": device_present,
                "fps": item.get("fps", 0.0) if available else 0.0,
                "width": item.get("width", 0) if available else 0,
                "height": item.get("height", 0) if available else 0,
                "encoding": item.get("encoding", "") if available else "",
                "frame_age_ms": round(age * 1000, 1) if available else None,
                "target_fps": options["capture_fps_target"],
                "working_fps": (
                    item.get("working_fps", 0.0)
                    if 0.0 <= now - float(item.get("working_last", 0.0)) < 2.5
                    else 0.0
                ),
                "working_fps_target": self.selected_fps,
                "working_topic": options.get("working_topic", ""),
                "working_active": bool(
                    (
                        self.frame_rate_gates.get(camera)
                        and self.frame_rate_gates[camera].process.poll() is None
                    )
                    or (
                        self.processes.get(f"preview_encoder_{camera}")
                        and self.processes[f"preview_encoder_{camera}"].process.poll() is None
                    )
                ),
                "sensor_mode": options["sensor_mode"],
            }
        return result

    def _ensure_source_available(self, camera: str) -> dict:
        cameras = self._camera_snapshot()
        if camera not in cameras:
            raise ApiError(400, f"未知摄像头：{camera}")
        item = cameras[camera]
        if not item["available"]:
            raise ApiError(409, f"{item['name']} ROS 图像话题当前没有新帧：{item['topic']}")
        expected = self.config["cameras"][camera]
        if item["width"] != expected["width"] or item["height"] != expected["height"]:
            raise ApiError(
                409,
                f"{item['name']} 当前输出为 {item['width']}x{item['height']}，要求 {expected['width']}x{expected['height']}；请检查相机/VPS 输出参数。",
            )
        return item

    def _ensure_usb_camera_node(self) -> ChildProcess:
        options = self.config["cameras"]["usb_camera"]
        device = Path(options["device_path"])
        if not device.exists():
            raise ApiError(409, f"USB 摄像头未连接：{device}")
        child = self.processes.get("camera_usb_camera")
        if child and child.process.poll() is None:
            return child
        if child is not None:
            self._stop(child)
            self.processes.pop("camera_usb_camera", None)

        # Avoid starting a second V4L2 reader if another terminal/service has
        # already opened this device. ROS graph discovery can take several
        # seconds on a loaded board, so use the kernel's open-file view here.
        try:
            device_users = subprocess.run(
                ["fuser", "-s", str(device)],
                capture_output=True,
                text=True,
                timeout=2,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise ApiError(503, f"无法检查 USB 摄像头设备占用状态，未启动新节点：{exc}") from exc
        if device_users.returncode == 0:
            raise ApiError(409, f"USB 摄像头设备已被其他进程占用：{device}")
        if device_users.returncode != 1:
            raise ApiError(503, f"检查 USB 摄像头设备占用失败，未启动新节点：{device_users.stderr.strip()}")

        child = self._spawn("camera_usb_camera", self._camera_driver_command("usb_camera"))
        self.processes["camera_usb_camera"] = child
        return child

    def _activate_camera_source(self, camera: str) -> dict:
        if camera != "usb_camera":
            return self._ensure_source_available(camera)

        child = self._ensure_usb_camera_node()
        deadline = time.monotonic() + 10.0
        last_error = ""
        while time.monotonic() < deadline:
            if child.process.poll() is not None:
                detail = child.log_path.read_text(encoding="utf-8", errors="replace")[-1200:]
                self.processes.pop("camera_usb_camera", None)
                raise ApiError(503, f"UVC 驱动启动失败：{detail}")
            try:
                return self._ensure_source_available(camera)
            except ApiError as exc:
                if exc.status != 409:
                    raise
                last_error = str(exc)
                time.sleep(0.25)
        raise ApiError(409, f"USB 摄像头在10秒内没有有效 ROS 图像帧：{last_error}")

    def _ensure_d435_normalizer(self, camera: str) -> None:
        if not camera.startswith("d435i"):
            return
        options = self.config["cameras"][camera]
        child = self.normalizers.get(camera)
        if child and child.process.poll() is None:
            return
        child = self._spawn(
            f"{camera}_nv12_normalizer",
            [
                sys.executable, str(ROOT / "d435i_nv12_bridge.py"),
                "--input-topic", options["topic"],
                "--output-topic", options["normalizer_topic"],
            ],
        )
        self.normalizers[camera] = child
        time.sleep(0.4)
        if child.process.poll() is not None:
            tail = child.log_path.read_text(encoding="utf-8", errors="replace")[-1200:]
            raise ApiError(503, f"{options.get('name', camera)}→NV12 归一化器启动失败：{tail}")

    def _stop_frame_rate_gate(self, camera: str) -> None:
        self._stop(self.frame_rate_gates.pop(camera, None))
        self.frame_rate_gate_targets.pop(camera, None)

    def _ensure_frame_rate_gate(self, camera: str) -> str:
        options = self.config["cameras"][camera]
        correction = self.config.get("preview_correction", {}).get(camera, {})
        if options.get("message_type") == "compressed" and not correction.get("enabled"):
            # With correction disabled, send the camera's original JPEG frames
            # straight to the WebSocket topic; don't decode/re-encode them.
            output_topic = self._jpeg_topic(camera)
        else:
            output_topic = options.get("sampled_topic") or options["working_topic"]
        child = self.frame_rate_gates.get(camera)
        if (
            child
            and child.process.poll() is None
            and self.frame_rate_gate_targets.get(camera) == self.selected_fps
        ):
            return output_topic

        self._stop_frame_rate_gate(camera)
        input_topic = options.get("normalizer_topic") or options["topic"]
        child = self._spawn(
            f"frame_rate_gate_{camera}",
            [
                sys.executable, str(ROOT / "frame_rate_gate.py"),
                "--camera", camera,
                "--input-topic", input_topic,
                "--output-topic", output_topic,
                "--fps", str(self.selected_fps),
                "--message-type", options.get("message_type", "image"),
            ],
        )
        self.frame_rate_gates[camera] = child
        self.frame_rate_gate_targets[camera] = self.selected_fps
        time.sleep(0.4)
        if child.process.poll() is not None:
            self.frame_rate_gates.pop(camera, None)
            self.frame_rate_gate_targets.pop(camera, None)
            tail = child.log_path.read_text(encoding="utf-8", errors="replace")[-1200:]
            raise ApiError(503, f"{camera} 帧率抽样器启动失败：{tail}")
        return output_topic

    def _input_topic(self, camera: str) -> str:
        if camera.startswith("d435i"):
            self._ensure_d435_normalizer(camera)
        return self._ensure_frame_rate_gate(camera)

    def _jpeg_topic(self, camera: str) -> str:
        return f"/rdk_vision_console/{camera}/preview/jpeg"

    def _write_jpeg_ws_active(self, cameras: list[str]) -> None:
        path = self.state_root / "jpeg_ws_active.json"
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps({"cameras": cameras}), encoding="utf-8")
        temp.replace(path)

    def _ensure_jpeg_ws_server(self) -> None:
        child = self.processes.get("jpeg_ws_server")
        if child and child.process.poll() is None:
            # ROS Python imports and node initialization can be slow on a cold
            # RDK boot. Keep the child alive while its health endpoint comes up.
            for _ in range(150):
                if self._port_open("127.0.0.1", int(self.config["jpeg_ws_port"])) and self._jpeg_ws_server_is_compatible():
                    return
                if child.process.poll() is not None:
                    break
                time.sleep(0.1)
            if child.process.poll() is None:
                self._stop(child)
            self.processes.pop("jpeg_ws_server", None)
        if self._port_open("127.0.0.1", int(self.config["jpeg_ws_port"])):
            if self._jpeg_ws_server_is_compatible():
                return
            raise ApiError(503, f"JPEG WebSocket 端口 {self.config['jpeg_ws_port']} 已被其他进程占用")
        child = self._spawn(
            "jpeg_ws_server",
            [
                sys.executable, str(ROOT / "jpeg_ws_server.py"),
                "--port", str(self.config["jpeg_ws_port"]),
                "--active-file", str(self.state_root / "jpeg_ws_active.json"),
                "--imx-topic", self._jpeg_topic("imx219"),
                "--d435-topic", self._jpeg_topic("d435i"),
                "--d435-rgb-topic", self._jpeg_topic("d435i_rgb"),
                "--usb-topic", self._jpeg_topic("usb_camera"),
            ],
        )
        self.processes["jpeg_ws_server"] = child
        for _ in range(150):
            if (
                self._port_open("127.0.0.1", int(self.config["jpeg_ws_port"]))
                and self._jpeg_ws_server_is_compatible()
            ):
                return
            if child.process.poll() is not None:
                break
            time.sleep(0.1)
        detail = child.log_path.read_text(encoding="utf-8", errors="replace")[-1200:]
        self._stop(child)
        self.processes.pop("jpeg_ws_server", None)
        raise ApiError(503, f"JPEG WebSocket 服务未启动：{detail}")

    def _jpeg_ws_server_is_compatible(self) -> bool:
        url = f"http://127.0.0.1:{self.config['jpeg_ws_port']}/health"
        try:
            with urllib.request.urlopen(url, timeout=0.25) as response:
                return response.headers.get("X-RDKVision-Preview") == "jpeg-ws-v3"
        except urllib.error.HTTPError:
            return False
        except (OSError, urllib.error.URLError):
            return False

    def _stop_jpeg_ws_server(self) -> None:
        self._stop(self.processes.pop("jpeg_ws_server", None))

    def close(self) -> None:
        """Stop service-owned camera and preview children before the API exits."""
        self.stopping.set()
        self.usb_bootstrap.join(timeout=3.0)
        self.camera_bootstrap.join(timeout=6.0)
        self.yolo_bootstrap.join(timeout=3.0)
        with self.lock:
            if self.recording:
                try:
                    self.stop_recording()
                except Exception:
                    pass
            self._write_jpeg_ws_active([])
            self._stop_preview()
            self._stop_jpeg_ws_server()
            for child in tuple(self.normalizers.values()):
                self._stop(child)
            self.normalizers.clear()
            for camera in tuple(self.frame_rate_gates):
                self._stop_frame_rate_gate(camera)
            self._stop(self.monitor)
            self.monitor = None
            for key in ("camera_imx219", "camera_d435i", "camera_usb_camera"):
                self._stop(self.processes.pop(key, None), timeout=8.0)

    def _start_jpeg_preview(self, camera: str, fps: int, channel: int) -> None:
        self._ensure_source_available(camera)
        camera_options = self.config["cameras"][camera]
        if camera_options.get("message_type") == "compressed":
            correction = self.config.get("preview_correction", {}).get(camera, {})
            if correction.get("enabled"):
                # Keep the camera and corrected NV12 branch at the sensor's
                # full 30 FPS. Only the final JPEG preview encoder is sampled.
                topic = camera_options.get("topic") or self._jpeg_topic(camera)
                backend = str(correction.get("backend", "opencv"))
                if backend not in ("opencv", "x5_gdc"):
                    raise ApiError(409, f"{camera} 畸变矫正后端不支持：{backend}")
                decoded_topic = (
                    camera_options["decoded_nv12_topic"] if backend == "x5_gdc"
                    else camera_options["decoded_topic"]
                )
                corrected_topic = (
                    camera_options["corrected_nv12_topic"] if backend == "x5_gdc"
                    else camera_options["corrected_topic"]
                )
                image_format = "nv12" if backend == "x5_gdc" else "bgr8"
                decoder_name = f"preview_decoder_{camera}"
                decoder = self._spawn(
                    decoder_name,
                    [
                        "ros2", "run", "hobot_codec", "hobot_codec_republish", "--ros-args",
                        "-r", f"__node:=rdk_{decoder_name}",
                        "--log-level", "warn",
                        "-p", f"channel:={int(correction['decoder_channel'])}",
                        "-p", "in_mode:=ros", "-p", "in_format:=jpeg",
                        "-p", "out_mode:=ros", "-p", f"out_format:={image_format}",
                        "-p", f"sub_topic:={topic}",
                        "-p", f"pub_topic:={decoded_topic}",
                        "-p", "dump_output:=False",
                    ],
                    child_env=self._hobot_codec_env(),
                )
                self.processes[decoder_name] = decoder
                time.sleep(0.4)
                if decoder.process.poll() is not None:
                    self._stop(decoder)
                    self.processes.pop(decoder_name, None)
                    detail = decoder.log_path.read_text(encoding="utf-8", errors="replace")[-1200:]
                    raise ApiError(503, f"{camera} 硬件 JPEG 解码器启动失败：{detail}")

                corrector_name = f"preview_corrector_{camera}"
                if backend == "x5_gdc":
                    corrector_args = [
                        str(ROOT / "gdc_nv12_ros_node"), "--ros-args",
                        "-p", f"input_topic:={decoded_topic}",
                        "-p", f"output_topic:={corrected_topic}",
                        "-p", f"config_path:={correction['gdc_bin_path']}",
                        "-p", f"width:={int(camera_options['width'])}",
                        "-p", f"height:={int(camera_options['height'])}",
                    ]
                else:
                    corrector_args = [
                        sys.executable, str(ROOT / "usb_lens_correction.py"),
                        "--input-topic", decoded_topic,
                        "--output-topic", corrected_topic,
                        "--strength", str(correction.get("strength", 1.6)),
                        "--zoom", str(correction.get("zoom", 1.0)),
                        "--x-corr", str(correction.get("x_corr", 0.0)),
                        "--y-corr", str(correction.get("y_corr", 0.0)),
                        "--cv-threads", str(correction.get("cv_threads", 2)),
                    ]
                corrector = self._spawn(corrector_name, corrector_args)
                self.processes[corrector_name] = corrector
                time.sleep(0.4)
                if corrector.process.poll() is not None:
                    self._stop(corrector)
                    self.processes.pop(corrector_name, None)
                    detail = corrector.log_path.read_text(encoding="utf-8", errors="replace")[-1200:]
                    raise ApiError(503, f"{camera} {backend} 畸变矫正节点启动失败：{detail}")

                encoder_name = f"preview_encoder_{camera}"
                encoder = self._spawn(
                    encoder_name,
                    [
                        "ros2", "run", "hobot_codec", "hobot_codec_republish", "--ros-args",
                        "-r", f"__node:=rdk_{encoder_name}",
                        "--log-level", "warn",
                        "-p", f"channel:={int(correction['encoder_channel'])}",
                        "-p", "in_mode:=ros", "-p", f"in_format:={image_format}",
                        "-p", "out_mode:=ros", "-p", "out_format:=jpeg",
                        "-p", f"jpg_quality:={float(correction['jpeg_quality']):.1f}",
                        "-p", f"sub_topic:={corrected_topic}",
                        "-p", f"pub_topic:={camera_options['working_topic']}",
                        "-p", "input_framerate:=30",
                        "-p", f"output_framerate:={fps}",
                        "-p", "dump_output:=False",
                    ],
                    child_env=self._hobot_codec_env(),
                )
                self.processes[encoder_name] = encoder
                time.sleep(0.4)
                if encoder.process.poll() is not None:
                    self._stop(encoder)
                    self.processes.pop(encoder_name, None)
                    detail = encoder.log_path.read_text(encoding="utf-8", errors="replace")[-1200:]
                    raise ApiError(503, f"{camera} 硬件 JPEG 编码器启动失败：{detail}")
                self.preview_sessions[camera] = {
                    "decoder": str(decoder.process.pid),
                    "corrector": str(corrector.process.pid),
                    "encoder": str(encoder.process.pid),
                    "correction_backend": backend,
                }
                return
            topic = self._ensure_frame_rate_gate(camera)
            gate = self.frame_rate_gates[camera]
            if topic != self._jpeg_topic(camera):
                raise ApiError(409, f"{camera} 的直通 JPEG 话题配置错误：{topic}")
            self.preview_sessions[camera] = {"direct_jpeg_gate": str(gate.process.pid)}
            return
        input_format = "nv12"
        if input_format not in ("nv12", "rgb8", "bgr8"):
            raise ApiError(409, f"JPEG 编码不支持 {camera} 当前图像格式 {input_format}")
        encoder = self._spawn(
            f"preview_encoder_{camera}",
            [
                "ros2", "run", "hobot_codec", "hobot_codec_republish", "--ros-args",
                "-r", f"__node:=rdk_preview_encoder_{camera}",
                "-p", f"channel:={channel}",
                "-p", "in_mode:=ros", "-p", f"in_format:={input_format}",
                "-p", "out_mode:=ros", "-p", "out_format:=jpeg",
                # hobot_codec declares jpg_quality as a ROS double parameter.
                "-p", f"jpg_quality:={float(self.config['preview']['jpeg_quality']):.1f}",
                "-p", f"sub_topic:={self._input_topic(camera)}",
                "-p", f"pub_topic:={self._jpeg_topic(camera)}",
                "-p", f"input_framerate:={self.selected_fps}", "-p", f"output_framerate:={fps}",
                "-p", "dump_output:=False",
            ],
            child_env=self._hobot_codec_env(),
        )
        time.sleep(0.4)
        if encoder.process.poll() is not None:
            self._stop(encoder)
            detail = encoder.log_path.read_text(encoding="utf-8", errors="replace")[-1200:]
            raise ApiError(503, f"{camera} 硬件 JPEG 编码器启动失败：{detail}")
        self.preview_sessions[camera] = {"encoder": str(encoder.process.pid)}
        self.processes[f"preview_encoder_{camera}"] = encoder

    def _stop_preview(self, camera: str | None = None, *, stop_yolo: bool = True) -> None:
        cameras = [camera] if camera else list(set(self.preview_sessions) | set(self.frame_rate_gates))
        for source in cameras:
            for prefix in ("preview_encoder_", "preview_corrector_", "preview_decoder_"):
                self._stop(self.processes.pop(f"{prefix}{source}", None))
            self.preview_sessions.pop(source, None)
            self._stop_frame_rate_gate(source)
        if stop_yolo and (camera is None or camera == "usb_camera"):
            self._stop(self.processes.pop(self.YOLO_PROCESS_NAME, None))
            self._stop(self.processes.pop("yolo_decoder_usb_camera", None))

    def _ensure_yolo_nv12_topic(self) -> str:
        camera_options = self.config["cameras"]["usb_camera"]
        correction = self.config.get("preview_correction", {}).get("usb_camera", {})
        if correction.get("enabled"):
            corrector = self.processes.get("preview_corrector_usb_camera")
            if not corrector or corrector.process.poll() is not None:
                raise ApiError(503, "USB YOLO需要先启动实时GDC矫正分支")
            return camera_options["corrected_nv12_topic"]

        decoder_name = "yolo_decoder_usb_camera"
        child = self.processes.get(decoder_name)
        if child and child.process.poll() is None:
            return camera_options["decoded_nv12_topic"]
        self.processes.pop(decoder_name, None)
        options = self.config.get("preview_correction", {}).get("usb_camera", {})
        decoder = self._spawn(
            decoder_name,
            [
                "ros2", "run", "hobot_codec", "hobot_codec_republish", "--ros-args",
                "-r", f"__node:={decoder_name}",
                "--log-level", "warn",
                "-p", f"channel:={int(options.get('decoder_channel', 2))}",
                "-p", "in_mode:=ros", "-p", "in_format:=jpeg",
                "-p", "out_mode:=ros", "-p", "out_format:=nv12",
                "-p", f"sub_topic:={camera_options['topic']}",
                "-p", f"pub_topic:={camera_options['decoded_nv12_topic']}",
                "-p", "dump_output:=False",
            ],
            child_env=self._hobot_codec_env(),
        )
        self.processes[decoder_name] = decoder
        time.sleep(0.4)
        if decoder.process.poll() is not None:
            self.processes.pop(decoder_name, None)
            detail = decoder.log_path.read_text(encoding="utf-8", errors="replace")[-1200:]
            raise ApiError(503, f"USB YOLO硬件JPEG解码器启动失败：{detail}")
        return camera_options["decoded_nv12_topic"]

    def _start_yolo_detector(self) -> None:
        child = self.processes.get(self.YOLO_PROCESS_NAME)
        if child and child.process.poll() is None:
            return
        self.processes.pop(self.YOLO_PROCESS_NAME, None)
        if not self.YOLO_MODEL_PATH.is_file():
            return
        try:
            topic = self._ensure_yolo_nv12_topic()
            command = [
                sys.executable, str(ROOT / "yolo_detector.py"),
                "--topic", topic,
                "--input-format", "nv12",
                "--model", str(self.YOLO_MODEL_PATH),
                "--class-names-json", json.dumps(list(model_profile(self.yolo_model_id)['classes'])),
                "--output", str(self.YOLO_DETECTIONS_PATH),
                "--conf", "0.5",
                "--nms", "0.7",
            ]
            if self.config.get("yolo_profile_enabled", False):
                command.append("--profile")
            self.processes[self.YOLO_PROCESS_NAME] = self._spawn(
                self.YOLO_PROCESS_NAME,
                command,
            )
        except OSError:
            # Detection is an optional preview feature and must not take down
            # the camera stream if the worker cannot be launched.
            return

    def detections(self) -> dict:
        child = self.processes.get(self.YOLO_PROCESS_NAME)
        if not self.yolo_enabled:
            return {"enabled": False, "status": "disabled", "detections": []}
        if child is None:
            return {"enabled": True, "status": "stopped", "detections": []}
        if child.process.poll() is not None:
            return {
                "enabled": True,
                "status": "failed",
                "detections": [],
                "error": child.log_path.read_text(encoding="utf-8", errors="replace")[-1200:],
            }
        try:
            value = json.loads(self.YOLO_DETECTIONS_PATH.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {"enabled": True, "status": "starting", "detections": []}
        if value.get('model') != str(self.YOLO_MODEL_PATH):
            return {'enabled': True, 'status': 'starting', 'detections': [], 'inspection_detections': [], 'delivery_safe_detections': []}
        updated = value.get("updated_monotonic")
        if not isinstance(updated, (int, float)):
            return {"enabled": True, "status": "starting", "detections": [],
                    'inspection_detections': [], 'delivery_safe_detections': [],
                    'model_id': self.yolo_model_id, 'block_flow_supported': False}
        age_ms = max(0.0, (time.monotonic() - float(updated)) * 1000.0)
        result = dict(value)
        result['model_id'] = self.yolo_model_id
        result['block_flow_supported'] = model_profile(self.yolo_model_id)['block_flow_supported']
        result["age_ms"] = round(age_ms, 1)
        if age_ms > 1000:
            result["status"] = "stale"
            result["detections"] = []
            result["inspection_detections"] = []
            result["delivery_safe_detections"] = []
        return result

    def models(self) -> dict:
        return {'selected_id': self.yolo_model_id, 'switching': self.model_switching,
                'models': [dict(model_profile(p['id']), available=Path(model_profile(p['id'])['path']).is_file()) for p in PROFILES]}

    def _save_yolo_preference(self) -> None:
        temporary = self.yolo_preference_path.with_suffix('.tmp')
        temporary.write_text(json.dumps({'enabled': self.yolo_enabled, 'model_id': self.yolo_model_id,
                                            'model_boot_id': self._model_boot_id}), encoding='utf-8')
        temporary.replace(self.yolo_preference_path)

    def _wait_model_ready(self, profile, timeout=20):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            data = self.detections()
            if data.get('status') == 'running' and data.get('inference_sequence', 0) >= 3 and data.get('age_ms', 10000) < 500:
                if data.get('class_names') != list(profile['classes']):
                    raise RuntimeError('模型类别回显与配置不一致')
                return
            if data.get('status') == 'failed':
                raise RuntimeError(data.get('error', '模型加载失败'))
            time.sleep(.1)
        raise RuntimeError('等待模型实时推理超时')

    def select_model(self, model_id: str) -> dict:
        try:
            profile = model_profile(model_id)
        except ValueError as exc:
            raise ApiError(400, str(exc)) from exc
        if not Path(profile['path']).is_file():
            raise ApiError(404, '模型BIN尚未上传')
        with self.lock:
            if self.recording:
                raise ApiError(409, '请先结束录像再切换模型')
            if not self.yolo_enabled:
                raise ApiError(409, '请先启用YOLO再切换模型')
            old_id = self.yolo_model_id
            if old_id == model_id and self.detections().get('status') == 'running':
                return dict(self.models(), ok=True)
            self.model_switching = True
            try:
                self._stop(self.processes.pop(self.YOLO_PROCESS_NAME, None))
                self.YOLO_DETECTIONS_PATH.unlink(missing_ok=True)
                self.yolo_model_id = model_id
                self.YOLO_MODEL_PATH = Path(profile['path'])
                self._start_yolo_detector()
                self._wait_model_ready(profile)
                self._save_yolo_preference()
                return dict(self.models(), ok=True, switching=False)
            except Exception as exc:
                self._stop(self.processes.pop(self.YOLO_PROCESS_NAME, None))
                self.YOLO_DETECTIONS_PATH.unlink(missing_ok=True)
                self.yolo_model_id = old_id
                old_profile = model_profile(old_id)
                self.YOLO_MODEL_PATH = Path(old_profile['path'])
                try:
                    self._start_yolo_detector()
                    self._wait_model_ready(old_profile, timeout=10)
                except Exception as recovery:
                    raise ApiError(503, f'切换失败，原模型尚未恢复推理，请检查视觉服务：{exc}；{recovery}') from exc
                raise ApiError(503, f'切换失败，原模型已恢复实时推理：{exc}') from exc
            finally:
                self.model_switching = False

    def set_yolo_enabled(self, enabled: bool) -> dict:
        with self.lock:
            temporary = self.yolo_preference_path.with_suffix(".tmp")
            try:
                temporary.write_text(json.dumps({'enabled': enabled, 'model_id': self.yolo_model_id,
                                            'model_boot_id': self._model_boot_id}), encoding="utf-8")
                temporary.replace(self.yolo_preference_path)
            except OSError as exc:
                raise ApiError(500, f"无法保存 YOLO 开关状态：{exc}") from exc
            self.yolo_enabled = enabled
            if enabled and "usb_camera" in self._active_sources():
                self._start_yolo_detector()
            elif not enabled:
                self._stop(self.processes.pop(self.YOLO_PROCESS_NAME, None))
                self._stop(self.processes.pop("yolo_decoder_usb_camera", None))
            return {"ok": True, "enabled": self.yolo_enabled, "status": self.detections().get("status")}

    def _start_preview(self, cameras: list[str], *, start_yolo: bool = True) -> None:
        if self.preview_sessions or self.frame_rate_gates or "usb_camera" not in cameras:
            self._stop_preview(stop_yolo=start_yolo)
        for camera in tuple(self.normalizers):
            if camera not in cameras:
                self._stop(self.normalizers.pop(camera, None))
        fps = int(self.config["preview"]["single_fps"])
        self._write_jpeg_ws_active(cameras)
        try:
            self._ensure_jpeg_ws_server()
            for index, camera in enumerate(cameras):
                self._start_jpeg_preview(camera, fps, index)
            if start_yolo and "usb_camera" in cameras and self.yolo_enabled:
                self._start_yolo_detector()
            if "usb_camera" not in cameras:
                self._stop(self.processes.pop("camera_usb_camera", None), timeout=5.0)
        except Exception:
            self._stop_preview(stop_yolo=start_yolo)
            self._write_jpeg_ws_active([])
            self._stop_jpeg_ws_server()
            if start_yolo:
                self._stop(self.processes.pop("camera_usb_camera", None), timeout=5.0)
            raise

    def _active_sources(self) -> list[str]:
        if self.active_camera not in self.config["cameras"] or not self.config["cameras"][self.active_camera].get("enabled", True):
            self.active_camera = next(
                camera for camera, options in self.config["cameras"].items()
                if options.get("enabled", True)
            )
        if self.display_mode == "dual":
            return [camera for camera in ("imx219", self.dual_camera)
                    if camera in self.config["cameras"] and self.config["cameras"][camera].get("enabled", True)]
        return [self.active_camera]

    def _stream_descriptor(self, camera: str, host: str) -> dict:
        url = f"ws://{host}:{self.config['jpeg_ws_port']}/ws/{camera}"
        fps = int(self.config["preview"]["single_fps"])
        return {
            "camera": camera,
            "url": url,
            "jpeg_ws_url": f"ws://{host}:{self.config['jpeg_ws_port']}/ws/{camera}",
            "stream_mode": "jpeg_ws",
            "resolution": f"{self.config['cameras'][camera]['width']}x{self.config['cameras'][camera]['height']}",
            "preview_fps_target": fps,
        }

    def _refresh_preview(self) -> list[str]:
        sources = self._active_sources()
        for camera in sources:
            self._ensure_source_available(camera)
        self._start_preview(sources)
        return sources

    def select_camera(self, camera: str, host: str) -> dict:
        with self.lock:
            if self.recording:
                raise ApiError(409, "录像进行中，停止录像后才能切换摄像头")
            if camera not in self.config["cameras"] or not self.config["cameras"][camera].get("enabled", True):
                raise ApiError(400, f"未启用摄像头：{camera}")
            self._activate_camera_source(camera)
            if camera == self.active_camera == "usb_camera" and self.display_mode == "single":
                gate = self.frame_rate_gates.get(camera)
                session = self.preview_sessions.get(camera, {})
                if (gate and gate.process.poll() is None
                        and session.get("direct_jpeg_gate") == str(gate.process.pid)
                        and self._jpeg_ws_server_is_compatible()):
                    if self.yolo_enabled:
                        try:
                            self._start_yolo_detector()
                        except ApiError as exc:
                            print(f"[yolo] startup deferred: {exc}", flush=True)
                    self.dual_camera = camera
                    return self._response([camera], host)
            self.active_camera = camera
            if camera != "imx219":
                self.dual_camera = camera
            self.display_mode = "single"
            sources = self._refresh_preview()
            return self._response(sources, host)

    def select_dual_display(self, host: str, secondary_camera: str | None = None) -> dict:
        with self.lock:
            if self.recording:
                raise ApiError(409, "录像进行中，停止录像后才能切换显示模式")
            if secondary_camera is not None:
                if secondary_camera not in self.config["cameras"] or secondary_camera == "imx219":
                    raise ApiError(400, "双画面右侧只支持 D435i 或 USB 摄像头图像源")
                self.dual_camera = secondary_camera
            cameras = ("imx219", self.dual_camera)
            if any(camera not in self.config["cameras"] or not self.config["cameras"][camera].get("enabled", True)
                   for camera in cameras):
                raise ApiError(409, "双画面需要启用 IMX219 和一个 D435i 图像源")
            for camera in cameras:
                self._activate_camera_source(camera)
            self.display_mode = "dual"
            self.active_camera = self.dual_camera
            sources = self._refresh_preview()
            return self._response(sources, host)

    def select_frame_rate(self, fps: int) -> dict:
        with self.lock:
            if self.recording:
                raise ApiError(409, "录像进行中，停止录像后才能切换帧率")
            if fps not in self.frame_rate_options:
                supported = ", ".join(str(value) for value in self.frame_rate_options)
                raise ApiError(400, f"不支持的帧率 {fps}；可选值：{supported} FPS")
            if fps == self.selected_fps:
                return self.frame_rate_status()

            self.selected_fps = fps
            self._apply_frame_rate_profile()
            self._save_frame_rate_profile()
            # Apply the new sampler target and restart only the active preview
            # branch. Leaving it stopped makes the client reconnect to an
            # empty WebSocket stream after every FPS change.
            self._refresh_preview()
            return self.frame_rate_status()

    def frame_rate_status(self) -> dict:
        return {
            "ok": True,
            "selected_fps": self.selected_fps,
            "supported_fps": list(self.frame_rate_options),
            "capture_fps_target": 30,
            "yolo_input_fps_target": 30,
            "working_fps_target": self.selected_fps,
            "recording_fps_target": self.selected_fps,
            "preview_fps_target": self.selected_fps,
            "camera_restart_pending": False,
        }

    def _response(self, sources: list[str], host: str) -> dict:
        return {
            "ok": True,
            "display_mode": self.display_mode,
            "stream_mode": "jpeg_ws",
            "active_camera": self.active_camera,
            "dual_camera": self.dual_camera,
            "streams": [self._stream_descriptor(camera, host) for camera in sources],
        }

    def start_recording(self, camera: str) -> dict:
        with self.lock:
            if self.recording:
                raise ApiError(409, "已有录像正在进行")
            source_status = self._ensure_source_available(camera)
            storage = storage_status(self.record_root)
            if storage["free_gb"] < float(self.config["min_free_gb"]):
                raise ApiError(507, f"剩余空间不足 {self.config['min_free_gb']} GB")
            if camera.startswith("d435i"):
                self._ensure_d435_normalizer(camera)
            session_id, session_dir, started = new_recording_dir(self.record_root)
            camera_dir = session_dir / camera
            camera_dir.mkdir(parents=True, exist_ok=True)
            filename = f"{camera}_{started.strftime('%Y%m%d_%H%M%S_%f')[:-3]}.mp4"
            output = camera_dir / filename
            camera_options = self.config["cameras"][camera]
            topic = camera_options["topic"]
            # Feed the source-rate image topic to the hardware encoder and use
            # hobot_codec's supported input->output FPS control for recording.
            # The preview gate remains a separate branch; low-rate input frames
            # otherwise leave the H.264 encoder without a usable parameter set.
            if camera == "usb_camera":
                correction = self.config.get("preview_correction", {}).get(camera, {})
                if correction.get("enabled"):
                    raise ApiError(409, "请先关闭 USB 预览矫正以录制原始图像")
                recording_input_topic = camera_options["topic"] if self.selected_fps == 30 else self._jpeg_topic(camera)
                ready_file = self.log_root / f"record_mjpeg_{time.monotonic_ns()}.ready"
                bridge = self._spawn("record_mux", [sys.executable, str(ROOT / "mjpeg_record.py"),
                    "--input-topic", recording_input_topic, "--output", str(output),
                    "--fps", str(self.selected_fps), "--ready-file", str(ready_file),
                    "--min-free-gb", str(self.config["min_free_gb"])])
                deadline = time.monotonic() + 15.0
                while time.monotonic() < deadline and not ready_file.exists() and bridge.process.poll() is None:
                    time.sleep(0.05)
                if not ready_file.exists():
                    self._stop(bridge)
                    raise ApiError(503, "USB 录像进程启动失败：" + bridge.log_path.read_text(encoding="utf-8", errors="replace")[-1200:])
                first_frame_time = ready_file.read_text(encoding="utf-8").strip()
                ready_file.unlink(missing_ok=True)
                self.processes["record_mux"] = bridge
            else:
                recording_input_topic = camera_options["normalizer_topic"]
                h264_topic = f"/rdk_vision_console/{camera}/record/h264"
                ready_file = self.log_root / f"record_mux_{time.monotonic_ns()}.ready"
                bridge = self._spawn(
                    "record_mux",
                    [sys.executable, str(ROOT / "h264_mux_bridge.py"), "--mode", "mp4", "--input-topic", h264_topic,
                     "--output", str(output), "--fps", str(self.selected_fps), "--ready-file", str(ready_file)],
                )
                ready_deadline = time.monotonic() + 8.0
                while time.monotonic() < ready_deadline and not ready_file.exists():
                    if bridge.process.poll() is not None:
                        break
                    time.sleep(0.05)
                if not ready_file.exists():
                    self._stop(bridge)
                    ready_file.unlink(missing_ok=True)
                    detail = bridge.log_path.read_text(encoding="utf-8", errors="replace")[-1200:]
                    raise ApiError(503, f"录像封装器未能及时订阅 H.264 话题：{detail}")
                encoder = self._spawn(
                    "record_encoder",
                    [
                        "ros2", "run", "hobot_codec", "hobot_codec_republish", "--ros-args",
                        "-p", "channel:=2",
                        "-p", "in_mode:=ros", "-p", "in_format:=nv12",
                        "-p", "out_mode:=ros", "-p", "out_format:=h264",
                        "-p", f"sub_topic:={recording_input_topic}", "-p", f"pub_topic:={h264_topic}",
                        "-p", "input_framerate:=30",
                        "-p", f"output_framerate:={self.selected_fps}",
                        "-p", "dump_output:=False",
                    ],
                )
                time.sleep(0.5)
                ready_file.unlink(missing_ok=True)
                if encoder.process.poll() is not None or bridge.process.poll() is not None:
                    self._stop(encoder)
                    self._stop(bridge)
                    logs = "\n".join(
                        path.read_text(encoding="utf-8", errors="replace")[-1200:]
                        for path in (encoder.log_path, bridge.log_path)
                    )
                    raise ApiError(503, f"本地录像编码器启动失败：{logs}")
                self.processes["record_encoder"] = encoder
                self.processes["record_mux"] = bridge
            metadata = {
                "first_frame_time": first_frame_time if camera == "usb_camera" else None,
                "session_id": session_id,
                "camera_source": camera,
                "start_time": started.isoformat(timespec="milliseconds"),
                "stop_time": None,
                "duration_seconds": None,
                "duration": None,
                "resolution": "1280x720",
                "capture_fps": source_status["fps"],
                "capture_fps_target": 30,
                "working_fps_target": self.selected_fps,
                "recording_fps": self.selected_fps,
                "preview_fps": int(self.config["preview"]["single_fps"]),
                "codec": "mjpeg" if camera == "usb_camera" else "h264",
                "bitrate_kbps_target": int(self.config["recording"]["bitrate_kbps_target"]),
                "bitrate_kbps_actual": None,
                "recording_fps_actual": None,
                "ros_topic": topic,
                "recording_input_topic": recording_input_topic,
                "preview_working_topic": camera_options.get("working_topic", ""),
                "file_path": str(output),
                "recording_id": output.relative_to(self.record_root).as_posix(),
                "metadata_path": str(session_dir / "metadata.json"),
            }
            if camera == "imx219":
                metadata["sensor_input"] = "1920x1080@30"
                metadata["vps_output"] = "1280x720@30 source; sampled to the selected working FPS"
                metadata["working_output"] = f"1280x720@{self.selected_fps}"
            else:
                metadata["color"] = "1280x720@30 source"
                metadata["working_output"] = f"1280x720@{self.selected_fps}"
            write_metadata(session_dir / "metadata.json", metadata)
            self.recording = {
                "camera": camera,
                "started_epoch": time.time(),
                "started": started,
                "session_dir": str(session_dir),
                "metadata_path": str(session_dir / "metadata.json"),
                "file_path": str(output),
                "metadata": metadata,
            }
            return self.recording_status()

    def stop_recording(self) -> dict:
        with self.lock:
            if not self.recording:
                raise ApiError(409, "当前没有录像")
            info = self.recording
            self._stop(self.processes.pop("record_encoder", None))
            time.sleep(0.15)
            mux = self.processes.pop("record_mux", None)
            self._stop(mux, timeout=20.0)
            stopped = datetime.now().astimezone()
            duration = max(0.0, time.time() - info["started_epoch"])
            metadata = info["metadata"]
            metadata["stop_time"] = stopped.isoformat(timespec="milliseconds")
            metadata["duration_seconds"] = round(duration, 3)
            metadata["duration"] = format_duration(duration)
            output = Path(info["file_path"])
            if mux and mux.process.returncode not in (0, None):
                metadata["recording_error"] = "录像进程异常退出，请检查录制日志"
            elif not output.exists() or output.stat().st_size == 0:
                metadata["recording_error"] = "no camera frames were written"
            elif shutil.which("ffprobe"):
                metadata.update(self._probe_recording(output))
            else:
                metadata["probe_status"] = "ffprobe unavailable; actual media properties were not measured"
            recording_id = output.relative_to(self.record_root).as_posix()
            if output.exists() and output.stat().st_size > 0:
                metadata["pc_transfer"] = {"status": "pending"}
            write_metadata(Path(info["metadata_path"]), metadata)
            result = {
                "active": False,
                "camera": info["camera"],
                "duration_seconds": round(duration, 1),
                "duration_text": format_duration(duration),
                "file_path": str(output),
                "recording_id": recording_id,
                "session_dir": info["session_dir"],
                "size_bytes": output.stat().st_size if output.exists() else 0,
                "metadata": metadata,
            }
            self.recording = None
            if metadata.get("recording_error"):
                raise ApiError(500, f"{metadata['recording_error']}；录像目录：{output.parent}")
            return result

    @staticmethod
    def _probe_recording(path: Path) -> dict:
        """Read actual container/stream properties after the muxer finalizes the MP4."""
        command = [
            shutil.which("ffprobe") or "ffprobe",
            "-v", "error",
            "-select_streams", "v:0",
            "-show_entries", "stream=codec_name,width,height,avg_frame_rate,bit_rate:format=duration,bit_rate",
            "-of", "json",
            str(path),
        ]
        try:
            run = subprocess.run(command, capture_output=True, text=True, timeout=10, check=True)
            data = json.loads(run.stdout)
            stream = (data.get("streams") or [{}])[0]
            media = data.get("format") or {}
            fps_text = stream.get("avg_frame_rate", "")
            numerator, separator, denominator = str(fps_text).partition("/")
            fps = float(numerator) / float(denominator) if separator and float(denominator) else None
            stream_bitrate = stream.get("bit_rate") or media.get("bit_rate")
            return {
                "probe_status": "measured",
                "codec_actual": stream.get("codec_name"),
                "resolution_actual": (
                    f"{stream['width']}x{stream['height']}"
                    if stream.get("width") and stream.get("height") else None
                ),
                "recording_fps_actual": round(fps, 3) if fps is not None else None,
                "duration_seconds_media": float(media["duration"]) if media.get("duration") else None,
                "bitrate_kbps_actual": round(int(stream_bitrate) / 1000, 1) if stream_bitrate else None,
            }
        except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError, ZeroDivisionError) as exc:
            return {"probe_status": f"ffprobe failed: {exc}"}

    def recording_status(self) -> dict:
        if not self.recording:
            return {"active": False, "duration_seconds": 0.0, "duration_text": "00:00:00", "file_path": ""}
        duration = max(0.0, time.time() - self.recording["started_epoch"])
        return {
            "active": True,
            "first_frame_time": self.recording["metadata"].get("first_frame_time"),
            "error": ("录像进程已异常退出，请停止录像并检查设备与存储" if self.processes.get("record_mux") and self.processes["record_mux"].process.poll() is not None else None),
            "camera": self.recording["camera"],
            "duration_seconds": round(duration, 1),
            "duration_text": format_duration(duration),
            "file_path": self.recording["file_path"],
            "session_dir": self.recording["session_dir"],
        }

    def take_snapshot(self, camera: str) -> dict:
        with self.lock:
            self._ensure_source_available(camera)
            options = self.config["cameras"][camera]
            topic = options["topic"]
            day = self.record_root / datetime.now().astimezone().strftime("%Y-%m-%d") / "snapshots"
            day.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S_%f")[:-3]
            output = day / f"{camera}_{stamp}.jpg"
            command_args = [sys.executable, str(ROOT / "snapshot_capture.py"), "--topic", topic, "--output", str(output)]
            if camera == "usb_camera":
                command_args.append("--compressed")
            command = self._source_cmd(command_args)
            try:
                run = subprocess.run(command, capture_output=True, text=True, timeout=10)
            except subprocess.TimeoutExpired as exc:
                raise ApiError(504, f"等待相机新帧抓拍超时：{topic}") from exc
            if run.returncode != 0 or not output.exists():
                detail = (run.stderr or run.stdout or "未知抓拍错误")[-1200:]
                raise ApiError(503, f"抓拍失败：{detail}")
            return {"ok": True, "camera": camera, "file_path": str(output), "size_bytes": output.stat().st_size}

    def _system_status(self) -> dict:
        def read_cpu():
            fields = Path("/proc/stat").read_text().splitlines()[0].split()[1:]
            numbers = [int(value) for value in fields]
            idle = numbers[3] + (numbers[4] if len(numbers) > 4 else 0)
            return sum(numbers), idle

        try:
            total1, idle1 = read_cpu()
            time.sleep(0.05)
            total2, idle2 = read_cpu()
            cpu = round(100 * (1 - (idle2 - idle1) / max(1, total2 - total1)), 1)
        except (OSError, ValueError, IndexError):
            cpu = None
        memory = {}
        try:
            values = {}
            for line in Path("/proc/meminfo").read_text().splitlines():
                key, value = line.split(":", 1)
                values[key] = int(value.strip().split()[0]) * 1024
            total = values.get("MemTotal", 0)
            available = values.get("MemAvailable", 0)
            memory = {"total_mb": round(total / 1048576, 1), "available_mb": round(available / 1048576, 1)}
        except (OSError, ValueError):
            pass
        temperature = None
        for path in Path("/sys/class/thermal").glob("thermal_zone*/temp"):
            try:
                raw = float(path.read_text().strip())
                temperature = round(raw / 1000 if raw > 1000 else raw, 1)
                break
            except (OSError, ValueError):
                continue
        return {"cpu_percent": cpu, "memory": memory, "temperature_c": temperature}

    def status(self, host: str) -> dict:
        cameras = self._camera_snapshot()
        streams = [
            self._stream_descriptor(camera, host)
            for camera in self._active_sources()
            if camera in self.preview_sessions
        ]
        active_options = self.config["cameras"].get(self.active_camera, {})
        return {
            "ok": True,
            "service": "rdk-vision-console",
            "api_version": "1",
            "board": {"os": "Ubuntu 22.04 / TROS Humble", "hostname": socket.gethostname()},
            "connected": True,
            "active_camera": self.active_camera,
            "dual_camera": self.dual_camera,
            "display_mode": self.display_mode,
            "stream_mode": "jpeg_ws",
            "preview_fps_target": self.config["preview"]["single_fps"],
            "source_resolution": f"{active_options.get('width', 0)}x{active_options.get('height', 0)}",
            "capture_fps_target": 30,
            "yolo_input_fps_target": 30,
            "working_fps_target": self.selected_fps,
            "recording_fps_target": self.selected_fps,
            "supported_fps": list(self.frame_rate_options),
            "fps_profile": self.frame_rate_status(),
            "usb_preview_correction_enabled": bool(
                self.config.get("preview_correction", {}).get("usb_camera", {}).get("enabled", False)
            ),
            "usb_preview_correction_backend": self.config.get("preview_correction", {}).get("usb_camera", {}).get("backend", ""),
            "cameras": cameras,
            "streams": streams,
            "recording": self.recording_status(),
            "yolo_enabled": self.yolo_enabled,
            "storage": storage_status(self.record_root),
            "system": self._system_status(),
        }

    def storage(self) -> dict:
        return storage_status(self.record_root)

    def recordings(self) -> list[dict]:
        with self.lock:
            recordings = list_recordings(self.record_root)
            active_path = None
            if self.recording:
                active_path = Path(self.recording["file_path"]).resolve(strict=False)
            for item in recordings:
                recording_id = item.get("recording_id")
                if not recording_id:
                    continue
                path = self.record_root / Path(*PurePosixPath(recording_id).parts)
                if active_path is not None and path.resolve(strict=False) == active_path:
                    item["pc_transfer"] = {"status": "recording"}
                elif path.is_file() and (item.get("pc_transfer") or {}).get("status") != "complete":
                    if item.get("stop_time") and not item.get("recording_error"):
                        item["pc_transfer"] = {"status": "pending"}
                    else:
                        # A file left by power loss or a failed recording is
                        # not treated as a completed dataset video.
                        item["pc_transfer"] = {"status": "incomplete"}
                elif not path.is_file() and item.get("pc_transfer", {}).get("status") == "verified_on_pc":
                    item["pc_transfer"] = {"status": "complete", "file_removed_after_transfer": True}
            return recordings

    def _recording_path(self, recording_id: str, *, strict: bool = True) -> Path:
        relative = PurePosixPath(str(recording_id))
        if (
            relative.is_absolute()
            or len(relative.parts) != 4
            or any(part in ("", ".", "..") for part in relative.parts)
            or relative.suffix.lower() != ".mp4"
        ):
            raise ApiError(400, "invalid recording id")
        root = self.record_root.resolve(strict=False)
        candidate = self.record_root.joinpath(*relative.parts).resolve(strict=strict)
        if candidate == root or root not in candidate.parents or not candidate.is_file():
            raise ApiError(404, "recording file not found")
        return candidate

    @staticmethod
    def _file_sha256(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as source:
            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    @staticmethod
    def _read_recording_metadata(path: Path) -> tuple[Path, dict]:
        metadata_path = path.parents[1] / "metadata.json"
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ApiError(500, "recording metadata is missing or invalid; original was kept") from exc
        recorded_path = metadata.get("file_path")
        if not recorded_path or Path(recorded_path).resolve(strict=False) != path:
            raise ApiError(409, "recording metadata does not match this file; original was kept")
        if not metadata.get("stop_time") or metadata.get("recording_error"):
            raise ApiError(409, "recording is not finalized successfully; original was kept")
        return metadata_path, metadata

    def open_recording_download(self, recording_id: str) -> dict:
        with self.lock:
            path = self._recording_path(recording_id)
            if self.recording and path == Path(self.recording["file_path"]).resolve(strict=False):
                raise ApiError(409, "recording is still active")
            self._read_recording_metadata(path)
            size_bytes = path.stat().st_size
            if size_bytes <= 0:
                raise ApiError(409, "recording file is empty")
            digest = self._file_sha256(path)
            token = secrets.token_urlsafe(32)
            now = time.time()
            self.transfer_tokens = {
                key: value for key, value in self.transfer_tokens.items()
                if value["expires_at"] > now
            }
            self.transfer_tokens[token] = {
                "recording_id": PurePosixPath(recording_id).as_posix(),
                "sha256": digest,
                "size_bytes": size_bytes,
                "expires_at": now + 1800.0,
            }
            source = path.open("rb")
            return {
                "source": source,
                "filename": path.name,
                "size_bytes": size_bytes,
                "sha256": digest,
                "transfer_token": token,
            }

    def delete_recording_after_transfer(
        self, recording_id: str, sha256: str, size_bytes: int, transfer_token: str
    ) -> dict:
        with self.lock:
            grant = self.transfer_tokens.get(transfer_token)
            if not grant or grant["expires_at"] <= time.time():
                self.transfer_tokens.pop(transfer_token, None)
                raise ApiError(403, "download verification token is missing or expired")
            normalized_id = PurePosixPath(str(recording_id)).as_posix()
            if (
                grant["recording_id"] != normalized_id
                or grant["sha256"] != str(sha256).lower()
                or grant["size_bytes"] != int(size_bytes)
            ):
                raise ApiError(403, "transfer verification does not match this file")

            path = self._recording_path(normalized_id, strict=False)
            if self.recording and path == Path(self.recording["file_path"]).resolve(strict=False):
                raise ApiError(409, "recording is still active")
            actual_size = path.stat().st_size
            actual_sha = self._file_sha256(path)
            if actual_size != int(size_bytes) or not hmac.compare_digest(actual_sha, str(sha256).lower()):
                raise ApiError(409, "RDK file changed after download; original was kept")

            metadata_path, metadata = self._read_recording_metadata(path)

            transfer = {
                "status": "verified_on_pc",
                "sha256": actual_sha,
                "size_bytes": actual_size,
            }
            metadata["pc_transfer"] = transfer
            write_metadata(metadata_path, metadata)
            try:
                path.unlink()
            except OSError as exc:
                raise ApiError(503, f"PC copy verified but RDK cleanup failed: {exc}") from exc

            transfer["status"] = "complete"
            transfer["file_removed_after_transfer"] = True
            write_metadata(metadata_path, metadata)
            self.transfer_tokens.pop(transfer_token, None)
            return {
                "ok": True,
                "deleted": True,
                "recording_id": normalized_id,
                "size_bytes": actual_size,
                "sha256": actual_sha,
            }
