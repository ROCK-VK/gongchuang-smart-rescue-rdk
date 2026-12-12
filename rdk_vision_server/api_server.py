#!/usr/bin/env python3
from __future__ import annotations

import json
import signal
import socket
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from runtime import ApiError, RuntimeManager
from camera_exposure import CameraExposure


ROOT = Path(__file__).resolve().parent
STATE8_LAB_CONFIG_PATH = Path("/run/rdk_vision_console/state8_lab_config.json")


def _load_state8_controller(runtime):
    """Load the competition controller from the deployment or this workspace."""
    candidates = (
        Path("/userdata/rescue_app"),
        ROOT.parents[1] / "rdk代码" / "rescue_app",
    )
    for candidate in candidates:
        if (candidate / "state8_controller.py").is_file():
            path = str(candidate)
            if path not in sys.path:
                sys.path.insert(0, path)
            from state8_controller import State8Controller

            controller = State8Controller(
                detections_provider=runtime.detections,
                gateway_host="127.0.0.1",
                gateway_port=8768,
                logs_dir=Path("/userdata/rescue_app/logs"),
                configure_delivery_lab=lambda ranges: _write_state8_lab_config(True, ranges),
            )
            controller._model_ready_provider = lambda: (
                not runtime.model_switching and
                next(p for p in runtime.models()['models'] if p['id'] == runtime.yolo_model_id)['block_flow_supported'] and
                runtime.detections().get('status') == 'running')
            controller.start()
            return controller
    return None


def _write_state8_lab_config(enabled: bool, ranges: dict | None = None) -> float:
    STATE8_LAB_CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    temporary = STATE8_LAB_CONFIG_PATH.with_suffix(f".{threading.get_ident()}.tmp")
    configured_at = time.monotonic()
    temporary.write_text(json.dumps({"enabled": bool(enabled), "ranges": ranges or {}, "configured_at": configured_at}), encoding="utf-8")
    temporary.replace(STATE8_LAB_CONFIG_PATH)
    return configured_at


class DiscoveryResponder(threading.Thread):
    def __init__(self, port: int):
        super().__init__(name="rdk-vision-discovery", daemon=True)
        self.port = port
        self.stop_event = threading.Event()
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.bind(("0.0.0.0", port))
        self.sock.settimeout(0.5)

    def run(self):
        while not self.stop_event.is_set():
            try:
                data, address = self.sock.recvfrom(2048)
            except socket.timeout:
                continue
            except OSError:
                break
            if data != b"RDKVISION_DISCOVER_V1":
                continue
            probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            try:
                probe.connect((address[0], 9))
                local_ip = probe.getsockname()[0]
            except OSError:
                local_ip = ""
            finally:
                probe.close()
            reply = json.dumps({"type": "rdk-vision-console", "ip": local_ip, "port": 8765}).encode("utf-8")
            try:
                self.sock.sendto(reply, address)
            except OSError:
                pass

    def close(self):
        self.stop_event.set()
        try:
            self.sock.close()
        except OSError:
            pass


class ApiHandler(BaseHTTPRequestHandler):
    server: "VisionHttpServer"

    def log_message(self, fmt, *args):
        self.server.logger.write((fmt % args) + "\n")
        self.server.logger.flush()

    def _send(self, status: int, data: dict | list):
        payload = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(payload)

    def _body(self) -> dict:
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError as exc:
            raise ApiError(400, "invalid Content-Length") from exc
        if length > 65536:
            raise ApiError(413, "request body is too large")
        if length == 0:
            return {}
        try:
            value = json.loads(self.rfile.read(length).decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as exc:
            raise ApiError(400, "invalid JSON body") from exc
        if not isinstance(value, dict):
            raise ApiError(400, "JSON body must be an object")
        return value

    def _request_host(self) -> str:
        host = self.headers.get("Host", "")
        parsed = urlsplit(f"http://{host}")
        return parsed.hostname or self.client_address[0]

    def do_GET(self):  # noqa: N802
        try:
            path = urlsplit(self.path).path
            if path == "/health":
                self._send(200, {"ok": True, "service": "rdk-vision-console"})
            elif path == "/api/status":
                self._send(200, self.server.runtime.status(self._request_host()))
            elif path == "/api/detections":
                detections = self.server.runtime.detections()
                if self.server.state8 is not None:
                    detections = self.server.state8.vision_preview_detections(detections)
                self._send(200, detections)
            elif path == '/api/camera/exposure':
                self._send(200, self.server.camera_exposure.get())
            elif path == '/api/models':
                self._send(200, self.server.runtime.models())
            elif path == "/api/state8/status":
                if self.server.state8 is None:
                    raise ApiError(503, "RDK 本地状态8模块未安装")
                self._send(200, self.server.state8.status())
            elif path == "/api/storage":
                self._send(200, self.server.runtime.storage())
            elif path == "/api/recordings":
                self._send(200, {"recordings": self.server.runtime.recordings()})
            elif path == "/api/recordings/download":
                recording_id = parse_qs(urlsplit(self.path).query).get("path", [""])[0]
                download = self.server.runtime.open_recording_download(recording_id)
                try:
                    self.send_response(200)
                    self.send_header("Content-Type", "video/mp4")
                    self.send_header("Content-Length", str(download["size_bytes"]))
                    self.send_header("Content-Disposition", f'attachment; filename="{download["filename"]}"')
                    self.send_header("X-File-SHA256", download["sha256"])
                    self.send_header("X-Transfer-Token", download["transfer_token"])
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    while True:
                        chunk = download["source"].read(1024 * 1024)
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                except OSError:
                    # The client may cancel a large transfer. The source MP4
                    # remains untouched because cleanup is a separate request.
                    pass
                finally:
                    download["source"].close()
            else:
                self._send(404, {"error": "not found"})
        except ApiError as exc:
            self._send(exc.status, {"error": str(exc)})
        except Exception as exc:
            self._send(500, {"error": str(exc)})

    def do_POST(self):  # noqa: N802
        try:
            path = urlsplit(self.path).path
            body = self._body()
            host = self._request_host()
            runtime = self.server.runtime
            if path == "/api/camera/select":
                result = runtime.select_camera(str(body.get("camera", "")), host)
            elif path == "/api/camera/exposure":
                result = self.server.camera_exposure.set(body)
            elif path == "/api/display/single":
                result = runtime.select_camera(str(body.get("camera", runtime.active_camera)), host)
            elif path == "/api/display/dual":
                secondary_camera = body.get("secondary_camera", body.get("d435_camera", ""))
                result = runtime.select_dual_display(host, str(secondary_camera) or None)
            elif path == "/api/capture/fps":
                try:
                    fps = int(body.get("fps", -1))
                except (TypeError, ValueError) as exc:
                    raise ApiError(400, "fps must be an integer") from exc
                result = runtime.select_frame_rate(fps)
            elif path == "/api/yolo":
                if not isinstance(body.get("enabled"), bool):
                    raise ApiError(400, "enabled must be boolean")
                result = runtime.set_yolo_enabled(body["enabled"])
            elif path == '/api/models/select':
                controller = self.server.state8
                if controller is None:
                    raise ApiError(503, '本地控制器不可用，无法确认停车状态')
                with controller._lock:
                    if getattr(controller, '_model_selection_reserved', False):
                        raise ApiError(409, '已有模型切换请求正在执行')
                    status = controller.status()
                    if status['local_control_active'] or status['state'] in ('CONFIGURED', 'RUNNING', 'ARMING', 'STOPPING'):
                        raise ApiError(409, '请停车并退出RDK本地接管后切换模型')
                    now = time.monotonic()
                    if (not controller._connected or not controller._motion or
                            now - controller._motion_at > .5 or controller._motion.get('state') not in (0, 3)):
                        raise ApiError(409, '底盘尚无新鲜空闲回执，不能切换模型')
                    controller._model_selection_reserved = True
                try:
                    result = runtime.select_model(str(body.get('model_id', '')))
                finally:
                    with controller._lock:
                        controller._model_selection_reserved = False
            elif path == "/api/record/start":
                result = runtime.start_recording(str(body.get("camera", runtime.active_camera)))
            elif path == "/api/record/stop":
                result = runtime.stop_recording()
            elif path == "/api/recordings/delete-after-transfer":
                try:
                    size_bytes = int(body.get("size_bytes", -1))
                except (TypeError, ValueError) as exc:
                    raise ApiError(400, "size_bytes must be an integer") from exc
                result = runtime.delete_recording_after_transfer(
                    str(body.get("recording_id", "")),
                    str(body.get("sha256", "")),
                    size_bytes,
                    str(body.get("transfer_token", "")),
                )
            elif path == "/api/snapshot":
                result = runtime.take_snapshot(str(body.get("camera", runtime.active_camera)))
            elif path == "/api/delivery/lab":
                controller = self.server.state8
                if controller is None:
                    raise ApiError(503, "RDK 送区视觉模块未安装")
                with self.server.delivery_lab_lock:
                    status = controller.status()
                    if status["local_control_active"] or status["state"] in ("CONFIGURED", "ARMING", "RUNNING", "STOPPING"):
                        raise ApiError(409, "RDK 状态8已配置或已接管，请退出状态8后进行PC送区")
                    ranges = controller._normalize_lab_ranges(body.get("lab_ranges", {}))
                    result = {"configured_at": _write_state8_lab_config(True, ranges)}
            elif path == "/api/state8/configure":
                if self.server.state8 is None:
                    raise ApiError(503, "RDK 本地状态8模块未安装")
                with self.server.delivery_lab_lock:
                    result = self.server.state8.configure(body)
            elif path == "/api/state8/start":
                if self.server.state8 is None:
                    raise ApiError(503, "RDK 本地状态8模块未安装")
                result = self.server.state8.request_start("PC状态8界面")
            elif path == "/api/state8/stop":
                if self.server.state8 is None:
                    raise ApiError(503, "RDK 本地状态8模块未安装")
                result = self.server.state8.request_stop("PC状态8界面")
            elif path == "/api/state8/disable":
                if self.server.state8 is None:
                    raise ApiError(503, "RDK 本地状态8模块未安装")
                with self.server.delivery_lab_lock:
                    result = self.server.state8.request_disable()
                    _write_state8_lab_config(False)
            else:
                self._send(404, {"error": "not found"})
                return
            self._send(200, result)
        except ApiError as exc:
            self._send(exc.status, {"error": str(exc)})
        except Exception as exc:
            self._send(500, {"error": str(exc)})


class VisionHttpServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address, runtime, logger):
        super().__init__(address, ApiHandler)
        self.runtime = runtime
        self.camera_exposure = CameraExposure(runtime.config["cameras"].get("usb_camera", {}).get("device_path"))
        self.logger = logger
        self.delivery_lab_lock = threading.Lock()
        try:
            _write_state8_lab_config(False)
        except OSError as exc:
            logger.write(f"state8 LAB config reset failed: {exc}\n")
            logger.flush()
        try:
            self.state8 = _load_state8_controller(runtime)
        except Exception as exc:
            self.state8 = None
            logger.write(f"state8 module load failed: {type(exc).__name__}: {exc}\n")
            logger.flush()


def main():
    config = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    runtime = RuntimeManager(ROOT / "config.json")
    log_path = Path("/userdata/rdk_vision_console/logs/api.log")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = open(log_path, "a", encoding="utf-8", buffering=1)
    server = VisionHttpServer((config["api_host"], int(config["api_port"])), runtime, logger)
    discovery = DiscoveryResponder(int(config["discovery_port"]))
    discovery.start()
    print(f"RDK Vision Console API listening on {config['api_host']}:{config['api_port']}", flush=True)

    def request_shutdown(_signum, _frame):
        # HTTPServer.shutdown() must run on a thread other than the one
        # executing serve_forever(). This also lets systemd SIGTERM clean up
        # the camera/encoder child processes before the unit restarts.
        threading.Thread(target=server.shutdown, name="api-shutdown", daemon=True).start()

    signal.signal(signal.SIGTERM, request_shutdown)
    signal.signal(signal.SIGINT, request_shutdown)
    try:
        server.serve_forever(poll_interval=0.5)
    finally:
        discovery.close()
        try:
            _write_state8_lab_config(False)
        except OSError:
            pass
        if server.state8 is not None:
            server.state8.close()
        server.server_close()
        runtime.close()
        logger.close()


if __name__ == "__main__":
    main()
