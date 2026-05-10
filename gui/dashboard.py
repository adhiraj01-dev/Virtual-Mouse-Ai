"""
gui/dashboard.py — GestureOS main dashboard (PyQt6).

Cyberpunk dark UI with:
  • Live camera feed
  • FPS / gesture status panel
  • Sensitivity & smoothing sliders
  • Gesture profile editor
  • AI confidence meter
  • Performance monitor
  • Custom gesture training launcher
"""

from __future__ import annotations
import logging
import os
import sys
import time
from typing import Optional, List

import cv2
import numpy as np
from PyQt6.QtCore import (
    Qt, QTimer, QThread, pyqtSignal, QSize, QPropertyAnimation, QEasingCurve
)
from PyQt6.QtGui import (
    QImage, QPixmap, QFont, QColor, QPalette, QIcon, QPainter, QLinearGradient
)
from PyQt6.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QGridLayout,
    QLabel, QPushButton, QSlider, QComboBox, QGroupBox,
    QProgressBar, QTabWidget, QScrollArea, QSpinBox, QDoubleSpinBox,
    QSizePolicy, QFrame, QLineEdit, QTextEdit, QMessageBox, QFileDialog
)

from core.pipeline import GesturePipeline
from utils.config import Config

logger = logging.getLogger("GestureOS.gui")

# ── Palette constants ──────────────────────────────────────────────────────
BG_DEEP    = "#0a0c10"
BG_CARD    = "#0f1318"
BG_CARD2   = "#141920"
NEON_CYAN  = "#00f5d4"
NEON_BLUE  = "#00b4d8"
NEON_PINK  = "#ff006e"
NEON_GREEN = "#06d6a0"
ACCENT     = "#90e0ef"
TEXT_DIM   = "#4a5568"
TEXT_MED   = "#8892a4"
TEXT_BRIGHT= "#e2e8f0"
BORDER     = "#1e2a3a"


def _make_separator() -> QFrame:
    sep = QFrame()
    sep.setFrameShape(QFrame.Shape.HLine)
    sep.setStyleSheet(f"color: {BORDER};")
    return sep


def _cyber_stylesheet() -> str:
    return f"""
    QMainWindow, QWidget {{
        background: {BG_DEEP};
        color: {TEXT_BRIGHT};
        font-family: 'Courier New', monospace;
    }}
    QGroupBox {{
        background: {BG_CARD};
        border: 1px solid {BORDER};
        border-radius: 6px;
        margin-top: 14px;
        padding: 8px;
        font-size: 11px;
        color: {NEON_CYAN};
        font-weight: bold;
        letter-spacing: 1px;
    }}
    QGroupBox::title {{
        subcontrol-origin: margin;
        left: 10px;
        padding: 0 4px;
    }}
    QPushButton {{
        background: {BG_CARD2};
        color: {NEON_CYAN};
        border: 1px solid {NEON_CYAN};
        border-radius: 4px;
        padding: 6px 14px;
        font-family: 'Courier New';
        font-size: 11px;
        letter-spacing: 1px;
    }}
    QPushButton:hover {{
        background: {NEON_CYAN};
        color: {BG_DEEP};
    }}
    QPushButton:disabled {{
        color: {TEXT_DIM};
        border-color: {TEXT_DIM};
    }}
    QPushButton#dangerBtn {{
        color: {NEON_PINK};
        border-color: {NEON_PINK};
    }}
    QPushButton#dangerBtn:hover {{
        background: {NEON_PINK};
        color: {BG_DEEP};
    }}
    QSlider::groove:horizontal {{
        height: 4px;
        background: {BG_CARD2};
        border-radius: 2px;
    }}
    QSlider::handle:horizontal {{
        background: {NEON_CYAN};
        width: 14px;
        height: 14px;
        border-radius: 7px;
        margin: -5px 0;
    }}
    QSlider::sub-page:horizontal {{
        background: {NEON_BLUE};
        border-radius: 2px;
    }}
    QProgressBar {{
        background: {BG_CARD2};
        border: 1px solid {BORDER};
        border-radius: 3px;
        text-align: center;
        font-size: 10px;
        color: {NEON_CYAN};
    }}
    QProgressBar::chunk {{
        background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
            stop:0 {NEON_BLUE}, stop:1 {NEON_CYAN});
        border-radius: 3px;
    }}
    QComboBox {{
        background: {BG_CARD2};
        border: 1px solid {BORDER};
        border-radius: 4px;
        padding: 4px 8px;
        color: {TEXT_BRIGHT};
    }}
    QComboBox::drop-down {{ border: none; }}
    QTabWidget::pane {{
        border: 1px solid {BORDER};
        background: {BG_CARD};
    }}
    QTabBar::tab {{
        background: {BG_DEEP};
        color: {TEXT_MED};
        padding: 8px 16px;
        border-bottom: 2px solid transparent;
        font-size: 11px;
        letter-spacing: 1px;
    }}
    QTabBar::tab:selected {{
        color: {NEON_CYAN};
        border-bottom: 2px solid {NEON_CYAN};
    }}
    QLabel {{
        color: {TEXT_BRIGHT};
        font-size: 11px;
    }}
    QLabel#neon {{
        color: {NEON_CYAN};
        font-size: 22px;
        font-weight: bold;
        letter-spacing: 3px;
    }}
    QLabel#dim {{ color: {TEXT_DIM}; font-size: 10px; }}
    QLabel#gesture {{
        color: {NEON_GREEN};
        font-size: 18px;
        font-weight: bold;
        letter-spacing: 2px;
    }}
    QScrollArea {{ border: none; }}
    QTextEdit {{
        background: {BG_CARD2};
        border: 1px solid {BORDER};
        color: {NEON_GREEN};
        font-family: 'Courier New';
        font-size: 10px;
    }}
    QSpinBox, QDoubleSpinBox {{
        background: {BG_CARD2};
        border: 1px solid {BORDER};
        color: {TEXT_BRIGHT};
        padding: 2px 6px;
        border-radius: 3px;
    }}
    """


# ── Worker bridge ──────────────────────────────────────────────────────────

class PipelineWorker(QThread):
    """Bridges the GesturePipeline thread to Qt signals."""

    frame_ready   = pyqtSignal(object, object, str, float)   # frame, hands, gesture, fps
    gesture_event = pyqtSignal(str, float)                    # gesture, confidence
    error_signal  = pyqtSignal(str)

    def __init__(self, config: Config, parent=None):
        super().__init__(parent)
        self._config = config
        self._pipeline: Optional[GesturePipeline] = None

    def run(self):
        self._pipeline = GesturePipeline(
            config=self._config,
            on_frame=lambda f, h, g, fps: self.frame_ready.emit(f, h, g, fps),
            on_gesture=lambda g, c: self.gesture_event.emit(g, c),
            on_error=lambda e: self.error_signal.emit(e),
        )
        self._pipeline.start_pipeline()
        self._pipeline.join()

    def stop(self):
        if self._pipeline:
            self._pipeline.stop_pipeline()

    def set_sensitivity(self, v): self._pipeline and self._pipeline.set_sensitivity(v)
    def set_alpha(self, v):       self._pipeline and self._pipeline.set_alpha(v)
    def set_dead_zone(self, v):   self._pipeline and self._pipeline.set_dead_zone(v)


# ── Main window ────────────────────────────────────────────────────────────

class MainDashboard(QMainWindow):
    def __init__(self, config: Config):
        super().__init__()
        self._config = config
        self._worker: Optional[PipelineWorker] = None
        self._gesture_history: List[str] = []
        self._last_fps: float = 0.0
        self._running: bool = False

        self.setWindowTitle("GestureOS ⬡ Touchless Control System")
        self.setMinimumSize(1280, 760)
        self.setStyleSheet(_cyber_stylesheet())
        self._build_ui()

    # ── UI construction ────────────────────────────────────────────────────

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QHBoxLayout(central)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(10)

        # Left panel: camera + status
        left = QVBoxLayout()
        left.setSpacing(8)
        left.addWidget(self._build_header())
        left.addWidget(self._build_camera_panel(), 1)
        left.addWidget(self._build_status_bar())

        # Right panel: controls (tabbed)
        right = QVBoxLayout()
        right.setSpacing(8)
        right.addWidget(self._build_control_tabs(), 1)
        right.addWidget(self._build_action_buttons())

        root.addLayout(left, 3)
        root.addLayout(right, 2)

    def _build_header(self) -> QWidget:
        w = QWidget()
        lay = QHBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)

        title = QLabel("GESTURE//OS")
        title.setObjectName("neon")
        sub = QLabel("Neural Touchless Interface  v1.0")
        sub.setObjectName("dim")
        sub.setAlignment(Qt.AlignmentFlag.AlignBottom)

        self._status_dot = QLabel("●")
        self._status_dot.setStyleSheet(f"color: {TEXT_DIM}; font-size: 20px;")
        self._status_dot.setFixedWidth(24)

        lay.addWidget(self._status_dot)
        lay.addWidget(title)
        lay.addSpacing(12)
        lay.addWidget(sub)
        lay.addStretch()

        self._fps_label = QLabel("-- FPS")
        self._fps_label.setStyleSheet(f"color: {NEON_GREEN}; font-size: 13px; font-weight: bold;")
        lay.addWidget(self._fps_label)

        return w

    def _build_camera_panel(self) -> QGroupBox:
        gb = QGroupBox("LIVE FEED")
        lay = QVBoxLayout(gb)

        self._cam_label = QLabel("Camera not started")
        self._cam_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._cam_label.setMinimumSize(640, 420)
        self._cam_label.setStyleSheet(f"background: {BG_CARD2}; color: {TEXT_DIM}; border: 1px solid {BORDER};")
        lay.addWidget(self._cam_label)
        return gb

    def _build_status_bar(self) -> QGroupBox:
        gb = QGroupBox("GESTURE STATUS")
        lay = QHBoxLayout(gb)

        self._gesture_label = QLabel("── IDLE ──")
        self._gesture_label.setObjectName("gesture")
        self._gesture_label.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self._conf_bar = QProgressBar()
        self._conf_bar.setRange(0, 100)
        self._conf_bar.setValue(0)
        self._conf_bar.setFixedWidth(140)
        self._conf_bar.setFormat("CONF %p%")

        lay.addWidget(self._gesture_label, 1)
        lay.addWidget(QLabel("Confidence:"))
        lay.addWidget(self._conf_bar)
        return gb

    def _build_control_tabs(self) -> QTabWidget:
        tabs = QTabWidget()
        tabs.addTab(self._build_settings_tab(), "⚙  SETTINGS")
        tabs.addTab(self._build_mapping_tab(), "🗺  MAPPING")
        tabs.addTab(self._build_training_tab(), "🧠  TRAINING")
        tabs.addTab(self._build_log_tab(), "📋  LOG")
        return tabs

    # ── Settings tab ──────────────────────────────────────────────────────

    def _build_settings_tab(self) -> QWidget:
        w = QScrollArea()
        w.setWidgetResizable(True)
        inner = QWidget()
        lay = QVBoxLayout(inner)
        lay.setSpacing(12)

        # Smoothing
        smooth_gb = QGroupBox("CURSOR SMOOTHING")
        sg = QGridLayout(smooth_gb)

        sg.addWidget(QLabel("EMA Alpha (responsiveness)"), 0, 0)
        self._alpha_slider = QSlider(Qt.Orientation.Horizontal)
        self._alpha_slider.setRange(5, 95)
        self._alpha_slider.setValue(int(self._config.get("smoothing_alpha", 0.35) * 100))
        self._alpha_val = QLabel(f"{self._alpha_slider.value()/100:.2f}")
        self._alpha_slider.valueChanged.connect(self._on_alpha_change)
        sg.addWidget(self._alpha_slider, 0, 1)
        sg.addWidget(self._alpha_val, 0, 2)

        sg.addWidget(QLabel("Sensitivity"), 1, 0)
        self._sens_slider = QSlider(Qt.Orientation.Horizontal)
        self._sens_slider.setRange(50, 400)
        self._sens_slider.setValue(int(self._config.get("sensitivity", 1.5) * 100))
        self._sens_val = QLabel(f"{self._sens_slider.value()/100:.1f}×")
        self._sens_slider.valueChanged.connect(self._on_sens_change)
        sg.addWidget(self._sens_slider, 1, 1)
        sg.addWidget(self._sens_val, 1, 2)

        sg.addWidget(QLabel("Dead Zone (px)"), 2, 0)
        self._dz_spin = QSpinBox()
        self._dz_spin.setRange(0, 40)
        self._dz_spin.setValue(self._config.get("dead_zone", 8))
        self._dz_spin.valueChanged.connect(self._on_dz_change)
        sg.addWidget(self._dz_spin, 2, 1)

        lay.addWidget(smooth_gb)

        # Camera
        cam_gb = QGroupBox("CAMERA")
        cg = QGridLayout(cam_gb)
        cg.addWidget(QLabel("Camera Index"), 0, 0)
        self._cam_spin = QSpinBox()
        self._cam_spin.setRange(0, 10)
        self._cam_spin.setValue(self._config.get("camera_index", 0))
        cg.addWidget(self._cam_spin, 0, 1)

        cg.addWidget(QLabel("Target FPS"), 1, 0)
        self._fps_spin = QSpinBox()
        self._fps_spin.setRange(15, 120)
        self._fps_spin.setValue(self._config.get("target_fps", 60))
        cg.addWidget(self._fps_spin, 1, 1)
        lay.addWidget(cam_gb)

        # AI
        ai_gb = QGroupBox("AI RECOGNITION")
        ag = QGridLayout(ai_gb)
        ag.addWidget(QLabel("Confidence Threshold"), 0, 0)
        self._conf_slider = QSlider(Qt.Orientation.Horizontal)
        self._conf_slider.setRange(40, 99)
        self._conf_slider.setValue(int(self._config.get("confidence_threshold", 0.82) * 100))
        self._conf_val_lbl = QLabel(f"{self._conf_slider.value()}%")
        self._conf_slider.valueChanged.connect(
            lambda v: self._conf_val_lbl.setText(f"{v}%")
        )
        ag.addWidget(self._conf_slider, 0, 1)
        ag.addWidget(self._conf_val_lbl, 0, 2)

        ag.addWidget(QLabel("Hold Frames"), 1, 0)
        self._hold_spin = QSpinBox()
        self._hold_spin.setRange(1, 20)
        self._hold_spin.setValue(self._config.get("gesture_hold_frames", 6))
        ag.addWidget(self._hold_spin, 1, 1)
        lay.addWidget(ai_gb)

        # Save button
        save_btn = QPushButton("SAVE SETTINGS")
        save_btn.clicked.connect(self._save_settings)
        lay.addWidget(save_btn)
        lay.addStretch()

        w.setWidget(inner)
        return w

    # ── Mapping tab ────────────────────────────────────────────────────────

    def _build_mapping_tab(self) -> QWidget:
        w = QScrollArea()
        w.setWidgetResizable(True)
        inner = QWidget()
        lay = QVBoxLayout(inner)

        profiles = self._config.get("gesture_profiles", {})
        profile_name = self._config.get("active_profile", "default")
        mapping = profiles.get(profile_name, {})

        actions = [
            "move_cursor", "left_click", "right_click", "middle_click",
            "drag", "scroll_up", "scroll_down", "alt_tab_next", "alt_tab_prev",
            "screenshot", "volume_up", "volume_down",
            "brightness_up", "brightness_down",
            "media_play_pause", "media_next", "media_prev", "copy", "paste",
        ]

        self._mapping_combos = {}
        from core.gestures import G
        gesture_names = [
            G.OPEN_PALM, G.FIST, G.PINCH, G.PEACE, G.THUMBS_UP,
            G.THUMBS_DOWN, G.SWIPE_LEFT, G.SWIPE_RIGHT, G.SWIPE_UP,
            G.SWIPE_DOWN, G.TWO_FINGER_TAP, G.SPREAD, G.POINT, G.OK, G.NONE,
        ]

        gb = QGroupBox(f"PROFILE: {profile_name.upper()}")
        gg = QGridLayout(gb)
        gg.addWidget(QLabel("GESTURE"), 0, 0)
        gg.addWidget(QLabel("→ ACTION"), 0, 1)

        for row, gesture in enumerate(gesture_names, 1):
            gg.addWidget(QLabel(gesture.replace("_", " ").upper()), row, 0)
            combo = QComboBox()
            combo.addItems(["(none)"] + actions)
            current = mapping.get(gesture, "")
            if current in actions:
                combo.setCurrentText(current)
            gg.addWidget(combo, row, 1)
            self._mapping_combos[gesture] = combo

        lay.addWidget(gb)

        save_btn = QPushButton("APPLY MAPPING")
        save_btn.clicked.connect(self._save_mapping)
        lay.addWidget(save_btn)
        lay.addStretch()
        w.setWidget(inner)
        return w

    # ── Training tab ───────────────────────────────────────────────────────

    def _build_training_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)

        info = QLabel(
            "Record custom gesture samples via webcam, then train the AI model.\n"
            "Each gesture needs at least 100–300 samples for good accuracy."
        )
        info.setWordWrap(True)
        info.setStyleSheet(f"color: {TEXT_MED};")
        lay.addWidget(info)
        lay.addWidget(_make_separator())

        from core.gestures import G
        gesture_names = [
            G.OPEN_PALM, G.FIST, G.PINCH, G.PEACE, G.THUMBS_UP,
            G.THUMBS_DOWN, G.POINT, G.OK, G.SPREAD, G.TWO_FINGER_TAP,
        ]

        hl = QHBoxLayout()
        hl.addWidget(QLabel("Gesture to record:"))
        self._rec_gesture_combo = QComboBox()
        self._rec_gesture_combo.addItems(gesture_names)
        hl.addWidget(self._rec_gesture_combo)
        hl.addWidget(QLabel("Samples:"))
        self._rec_samples_spin = QSpinBox()
        self._rec_samples_spin.setRange(50, 500)
        self._rec_samples_spin.setValue(200)
        hl.addWidget(self._rec_samples_spin)
        lay.addLayout(hl)

        rec_btn = QPushButton("▶  START RECORDING")
        rec_btn.clicked.connect(self._start_recording)
        lay.addWidget(rec_btn)

        lay.addWidget(_make_separator())

        train_btn = QPushButton("🧠  TRAIN MODEL")
        train_btn.clicked.connect(self._train_model)
        lay.addWidget(train_btn)

        hl2 = QHBoxLayout()
        hl2.addWidget(QLabel("Epochs:"))
        self._epochs_spin = QSpinBox()
        self._epochs_spin.setRange(10, 300)
        self._epochs_spin.setValue(80)
        hl2.addWidget(self._epochs_spin)
        lay.addLayout(hl2)

        self._train_progress = QProgressBar()
        self._train_progress.setRange(0, 0)
        self._train_progress.setVisible(False)
        lay.addWidget(self._train_progress)

        lay.addStretch()
        return w

    # ── Log tab ────────────────────────────────────────────────────────────

    def _build_log_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        self._log_view = QTextEdit()
        self._log_view.setReadOnly(True)
        lay.addWidget(self._log_view)
        clear_btn = QPushButton("CLEAR LOG")
        clear_btn.clicked.connect(self._log_view.clear)
        lay.addWidget(clear_btn)
        return w

    def _build_action_buttons(self) -> QGroupBox:
        gb = QGroupBox("CONTROLS")
        lay = QHBoxLayout(gb)

        self._start_btn = QPushButton("▶  START")
        self._start_btn.clicked.connect(self._toggle_pipeline)
        self._start_btn.setFixedHeight(38)

        self._pause_btn = QPushButton("⏸  PAUSE")
        self._pause_btn.clicked.connect(self._toggle_pause)
        self._pause_btn.setEnabled(False)
        self._pause_btn.setFixedHeight(38)

        quit_btn = QPushButton("✕  QUIT")
        quit_btn.setObjectName("dangerBtn")
        quit_btn.clicked.connect(self.close)
        quit_btn.setFixedHeight(38)

        lay.addWidget(self._start_btn)
        lay.addWidget(self._pause_btn)
        lay.addWidget(quit_btn)
        return gb

    # ── Slots / handlers ───────────────────────────────────────────────────

    def _toggle_pipeline(self):
        if not self._running:
            self._start_pipeline()
        else:
            self._stop_pipeline()

    def _start_pipeline(self):
        self._worker = PipelineWorker(self._config)
        self._worker.frame_ready.connect(self._update_frame)
        self._worker.gesture_event.connect(self._update_gesture)
        self._worker.error_signal.connect(self._show_error)
        self._worker.start()

        self._running = True
        self._start_btn.setText("⏹  STOP")
        self._pause_btn.setEnabled(True)
        self._status_dot.setStyleSheet(f"color: {NEON_GREEN}; font-size: 20px;")
        self._log("Pipeline started.")

    def _stop_pipeline(self):
        if self._worker:
            self._worker.stop()
            self._worker.wait(3000)
        self._running = False
        self._start_btn.setText("▶  START")
        self._pause_btn.setEnabled(False)
        self._pause_btn.setText("⏸  PAUSE")
        self._status_dot.setStyleSheet(f"color: {TEXT_DIM}; font-size: 20px;")
        self._cam_label.setText("Camera stopped.")
        self._log("Pipeline stopped.")

    def _toggle_pause(self):
        if not self._worker:
            return
        if self._pause_btn.text().startswith("⏸"):
            self._worker._pipeline and self._worker._pipeline.pause()
            self._pause_btn.setText("▶  RESUME")
        else:
            self._worker._pipeline and self._worker._pipeline.resume()
            self._pause_btn.setText("⏸  PAUSE")

    def _update_frame(self, frame, hands, gesture: str, fps: float):
        """Receive BGR frame from pipeline and display in Qt label."""
        self._fps_label.setText(f"{fps:.0f} FPS")
        h, w, ch = frame.shape
        bytes_per_line = ch * w
        qimg = QImage(frame.data, w, h, bytes_per_line, QImage.Format.Format_BGR888)
        pix = QPixmap.fromImage(qimg)
        self._cam_label.setPixmap(
            pix.scaled(self._cam_label.size(),
                       Qt.AspectRatioMode.KeepAspectRatio,
                       Qt.TransformationMode.SmoothTransformation)
        )

    def _update_gesture(self, gesture: str, confidence: float):
        label = gesture.replace("_", " ").upper()
        self._gesture_label.setText(label)
        self._conf_bar.setValue(int(confidence * 100))
        self._gesture_history.append(gesture)
        if len(self._gesture_history) > 50:
            self._gesture_history.pop(0)

    def _on_alpha_change(self, v: int):
        self._alpha_val.setText(f"{v/100:.2f}")
        if self._worker:
            self._worker.set_alpha(v / 100)

    def _on_sens_change(self, v: int):
        self._sens_val.setText(f"{v/100:.1f}×")
        if self._worker:
            self._worker.set_sensitivity(v / 100)

    def _on_dz_change(self, v: int):
        if self._worker:
            self._worker.set_dead_zone(v)

    def _save_settings(self):
        self._config.update({
            "smoothing_alpha": self._alpha_slider.value() / 100,
            "sensitivity": self._sens_slider.value() / 100,
            "dead_zone": self._dz_spin.value(),
            "camera_index": self._cam_spin.value(),
            "target_fps": self._fps_spin.value(),
            "confidence_threshold": self._conf_slider.value() / 100,
            "gesture_hold_frames": self._hold_spin.value(),
        })
        self._log("Settings saved.")

    def _save_mapping(self):
        new_mapping = {}
        for gesture, combo in self._mapping_combos.items():
            action = combo.currentText()
            if action != "(none)":
                new_mapping[gesture] = action
        profiles = self._config.get("gesture_profiles", {})
        profile_name = self._config.get("active_profile", "default")
        profiles[profile_name] = new_mapping
        self._config.update({"gesture_profiles": profiles})
        self._log(f"Gesture mapping saved for profile '{profile_name}'.")

    def _start_recording(self):
        gesture = self._rec_gesture_combo.currentText()
        samples = self._rec_samples_spin.value()
        self._log(f"Recording {samples} samples for '{gesture}' — see new window.")
        import threading
        t = threading.Thread(
            target=self._run_recording,
            args=(gesture, samples),
            daemon=True,
        )
        t.start()

    def _run_recording(self, gesture: str, samples: int):
        from ai_model.train import record_samples
        record_samples("ai_model/dataset", gesture, samples)
        self._log(f"Recording complete for '{gesture}'.")

    def _train_model(self):
        self._train_progress.setVisible(True)
        import threading
        t = threading.Thread(target=self._run_training, daemon=True)
        t.start()

    def _run_training(self):
        from ai_model.train import load_dataset
        from core.classifier import build_classifier
        self._log("Loading dataset...")
        X, y = load_dataset("ai_model/dataset")
        if len(X) == 0:
            self._log("No dataset found. Record samples first.")
            self._train_progress.setVisible(False)
            return
        self._log(f"Training on {len(X)} samples...")
        clf = build_classifier()
        if clf is None:
            self._log("No ML backend available.")
            self._train_progress.setVisible(False)
            return
        clf.train(X, y, epochs=self._epochs_spin.value())
        clf.save(self._config.get("model_path", "ai_model/model.h5"))
        self._log("Training complete. Model saved.")
        self._train_progress.setVisible(False)

    def _show_error(self, msg: str):
        self._log(f"ERROR: {msg}")
        QMessageBox.critical(self, "GestureOS Error", msg)

    def _log(self, msg: str):
        ts = time.strftime("%H:%M:%S")
        self._log_view.append(f"[{ts}] {msg}")

    def closeEvent(self, event):
        self._stop_pipeline()
        event.accept()
