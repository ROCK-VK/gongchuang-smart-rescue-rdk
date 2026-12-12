"""Main entry point for RDKVisionConsole application."""

from __future__ import annotations

import sys
import os
import traceback

from pathlib import Path

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import QApplication

try:
    from ui_main import MainWindow
except Exception:
    if os.environ.get("RDK_VISION_STARTUP_SMOKE") == "1":
        log_path = os.environ.get("RDK_VISION_STARTUP_SMOKE_LOG")
        if log_path:
            Path(log_path).write_text(traceback.format_exc(), encoding="utf-8")
        raise SystemExit(78)
    raise


def main() -> int:
    smoke_test = os.environ.get("RDK_VISION_STARTUP_SMOKE") == "1"
    try:
        # High DPI attributes
        QApplication.setHighDpiScaleFactorRoundingPolicy(
            Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
        )

        app = QApplication(sys.argv)
        app.setApplicationName("RDKVisionConsole")
        app.setApplicationDisplayName("RDK X5 Vision Console")
        app.setOrganizationName("GongChuang")

        icon_path = Path(__file__).parent / "app_icon.ico"
        if icon_path.exists():
            app.setWindowIcon(QIcon(str(icon_path)))

        window = MainWindow()
        if icon_path.exists():
            window.setWindowIcon(QIcon(str(icon_path)))
        window.show()
        if smoke_test:
            QTimer.singleShot(1200, app.quit)
        return app.exec()
    except Exception:
        if smoke_test:
            log_path = os.environ.get("RDK_VISION_STARTUP_SMOKE_LOG")
            if log_path:
                Path(log_path).write_text(traceback.format_exc(), encoding="utf-8")
            return 79
        raise

    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
