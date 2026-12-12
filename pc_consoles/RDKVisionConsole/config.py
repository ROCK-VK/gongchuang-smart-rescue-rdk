"""Configuration and persistent settings for RDKVisionConsole."""

from __future__ import annotations

import json
from pathlib import Path


CONFIG_DIR = Path.home() / ".rdk_vision_console"
CONFIG_FILE = CONFIG_DIR / "settings.json"

DEFAULT_SETTINGS = {
    "last_ip": "192.168.1.100",
    "http_port": 8765,
    "ws_port": 8767,
    "target_fps": 30,
    "record_dir": str(Path.home() / "Videos" / "RDKVisionConsole"),
    "yolo_enabled": True,
    "lab_ranges": {
        "purple": {"l": [20, 250], "a": [138, 225], "b": [95, 205]},
        "black": {"l": [0, 92], "a": [88, 178], "b": [72, 188]},
    },
}


def load_settings() -> dict:
    settings = dict(DEFAULT_SETTINGS)
    if CONFIG_FILE.is_file():
        try:
            saved = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
            if isinstance(saved, dict):
                settings.update(saved)
        except Exception:
            pass
    return settings


def save_settings(settings: dict) -> None:
    try:
        CONFIG_DIR.mkdir(parents=True, exist_ok=True)
        CONFIG_FILE.write_text(json.dumps(settings, indent=2, ensure_ascii=False), encoding="utf-8")
    except Exception:
        pass
