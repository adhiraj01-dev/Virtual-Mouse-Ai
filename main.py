"""
GestureOS — AI Gesture-Controlled Desktop System
Entry point: launches GUI dashboard and initializes all subsystems.
"""

import sys
import os
import logging
from PyQt6.QtWidgets import QApplication
from PyQt6.QtCore import Qt

# Ensure project root is on path
sys.path.insert(0, os.path.dirname(__file__))

from utils.logger import setup_logger
from utils.config import Config
from gui.dashboard import MainDashboard


def main():
    setup_logger()
    logger = logging.getLogger("GestureOS")
    logger.info("Starting GestureOS...")

    config = Config()

    # High-DPI support
    app = QApplication(sys.argv)
    app.setApplicationName("GestureOS")
    app.setApplicationVersion("1.0.0")
    # AA_UseHighDpiPixmaps removed in PyQt6 (enabled by default)

    # Load global stylesheet
    qss_path = os.path.join(os.path.dirname(__file__), "assets", "style.qss")
    if os.path.exists(qss_path):
        with open(qss_path, "r") as f:
            app.setStyleSheet(f.read())

    window = MainDashboard(config)
    window.show()

    logger.info("GestureOS GUI launched.")
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
