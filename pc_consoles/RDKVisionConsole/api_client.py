"""HTTP API client for RDK Vision Server."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any


class RdkApiClient:
    def __init__(self, host: str, port: int = 8765):
        self.host = host.strip()
        self.port = port
        self.base_url = f"http://{self.host}:{self.port}"
        # Bypass Windows system proxies for local/hotspot private IPs
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def update_host(self, host: str, port: int = 8765) -> None:
        self.host = host.strip()
        self.port = port
        self.base_url = f"http://{self.host}:{self.port}"

    def _request(self, path: str, method: str = "GET", payload: dict | None = None, timeout: float = 3.0) -> dict[str, Any]:
        url = self.base_url.rstrip("/") + path
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        req = urllib.request.Request(
            url,
            data=data,
            method=method,
            headers={"Content-Type": "application/json", "Accept": "application/json"},
        )
        try:
            with self.opener.open(req, timeout=timeout) as resp:
                raw = resp.read().decode("utf-8")
                return json.loads(raw)
        except urllib.error.HTTPError as exc:
            try:
                err_detail = json.loads(exc.read().decode("utf-8")).get("error", str(exc))
            except Exception:
                err_detail = str(exc)
            raise RuntimeError(f"HTTP {exc.code}: {err_detail}") from exc
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
            raise RuntimeError(f"网络连接错误: {exc}") from exc

    def check_health(self, timeout: float = 2.0) -> bool:
        try:
            data = self._request("/health", method="GET", timeout=timeout)
            return bool(data.get("ok"))
        except Exception:
            return False

    def get_status(self, timeout: float = 3.0) -> dict[str, Any]:
        return self._request("/api/status", method="GET", timeout=timeout)

    def select_usb_camera(self, timeout: float = 8.0) -> dict[str, Any]:
        return self._request("/api/camera/select", method="POST", payload={"camera": "usb_camera"}, timeout=timeout)

    def set_fps(self, fps: int, timeout: float = 5.0) -> dict[str, Any]:
        return self._request("/api/capture/fps", method="POST", payload={"fps": int(fps)}, timeout=timeout)

    def set_yolo(self, enabled: bool, timeout: float = 6.0) -> dict[str, Any]:
        return self._request("/api/yolo", method="POST", payload={"enabled": bool(enabled)}, timeout=timeout)

    def get_detections(self, timeout: float = 2.0) -> dict[str, Any]:
        return self._request("/api/detections", method="GET", timeout=timeout)
