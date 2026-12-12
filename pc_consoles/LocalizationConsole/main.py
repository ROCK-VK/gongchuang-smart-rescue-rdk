"""Application Entry for Localization & Control Console."""

from __future__ import annotations

import sys
import os
import traceback
from pathlib import Path

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QFont, QIcon
from PySide6.QtWidgets import QApplication

try:
    from ui_main import MainWindow
except Exception:
    if os.environ.get("LOCALIZATION_CONSOLE_STARTUP_SMOKE") == "1":
        log_path = os.environ.get("LOCALIZATION_CONSOLE_STARTUP_SMOKE_LOG")
        if log_path:
            Path(log_path).write_text(traceback.format_exc(), encoding="utf-8")
        raise SystemExit(78)
    raise


def main():
    smoke_test = os.environ.get("LOCALIZATION_CONSOLE_STARTUP_SMOKE") == "1"
    try:
        # Enable High DPI scaling
        QApplication.setHighDpiScaleFactorRoundingPolicy(
            Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
        )

        app = QApplication(sys.argv)
        app.setApplicationName("LocalizationConsole")
        app.setOrganizationName("EngineeringCreation")

        # Set default modern font
        font = QFont("Microsoft YaHei", 9)
        app.setFont(font)

        icon_path = Path(__file__).parent / "app_icon.ico"
        if icon_path.exists():
            app.setWindowIcon(QIcon(str(icon_path)))

        window = MainWindow()
        window.setWindowTitle(window.windowTitle() + " | STOP流程修复版 20261116")
        if icon_path.exists():
            window.setWindowIcon(QIcon(str(icon_path)))
        window.show()
        if smoke_test:
            QTimer.singleShot(1200, app.quit)
        return app.exec()
    except Exception:
        if smoke_test:
            log_path = os.environ.get("LOCALIZATION_CONSOLE_STARTUP_SMOKE_LOG")
            if log_path:
                Path(log_path).write_text(traceback.format_exc(), encoding="utf-8")
            return 79
        raise


if __name__ == "__main__":
    sys.exit(main())
