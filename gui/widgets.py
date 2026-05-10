"""
gui/widgets.py — Reusable custom PyQt6 widgets for GestureOS dashboard.

Includes:
  • NeonProgressRing  – circular confidence meter
  • GestureHistoryWidget – scrolling gesture log
  • PerformanceMonitor  – CPU/RAM sparkline graph
  • HotkeyBadge        – gesture→action badge pill
"""

from __future__ import annotations
import math
import time
from collections import deque
from typing import List

from PyQt6.QtCore import Qt, QTimer, QRectF, QPointF
from PyQt6.QtGui import (
    QPainter, QPen, QColor, QBrush, QFont, QPainterPath,
    QLinearGradient, QRadialGradient
)
from PyQt6.QtWidgets import QWidget, QSizePolicy, QLabel, QVBoxLayout, QHBoxLayout

NEON_CYAN  = QColor("#00f5d4")
NEON_BLUE  = QColor("#00b4d8")
NEON_PINK  = QColor("#ff006e")
NEON_GREEN = QColor("#06d6a0")
BG_DARK    = QColor("#0a0c10")
BG_CARD    = QColor("#0f1318")
TEXT_DIM   = QColor("#4a5568")


# ── Circular confidence ring ──────────────────────────────────────────────

class NeonProgressRing(QWidget):
    """
    Animated circular progress ring with neon glow effect.
    Value: 0–100.
    """

    def __init__(self, label: str = "CONF", parent=None):
        super().__init__(parent)
        self._value: float = 0.0
        self._target: float = 0.0
        self._label = label
        self.setFixedSize(120, 120)
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)

        self._anim_timer = QTimer(self)
        self._anim_timer.timeout.connect(self._animate)
        self._anim_timer.start(16)  # ~60 fps

    def set_value(self, v: float):
        """Set target value (0–100). Animates toward it."""
        self._target = max(0.0, min(100.0, v))

    def _animate(self):
        diff = self._target - self._value
        if abs(diff) > 0.5:
            self._value += diff * 0.15
            self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)

        w, h = self.width(), self.height()
        cx, cy = w / 2, h / 2
        r = min(w, h) / 2 - 10

        # Background ring
        pen = QPen(BG_CARD, 8)
        p.setPen(pen)
        p.drawEllipse(QRectF(cx - r, cy - r, r * 2, r * 2))

        # Value arc
        frac = self._value / 100.0
        color = self._arc_color(frac)
        pen2 = QPen(color, 8, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
        p.setPen(pen2)
        span = int(-frac * 360 * 16)
        p.drawArc(QRectF(cx - r, cy - r, r * 2, r * 2), 90 * 16, span)

        # Centre text
        p.setPen(QPen(color))
        font = QFont("Courier New", 14, QFont.Weight.Bold)
        p.setFont(font)
        p.drawText(QRectF(0, cy - 14, w, 24),
                   Qt.AlignmentFlag.AlignCenter,
                   f"{int(self._value)}%")

        font2 = QFont("Courier New", 7)
        p.setFont(font2)
        p.setPen(QPen(TEXT_DIM))
        p.drawText(QRectF(0, cy + 8, w, 16),
                   Qt.AlignmentFlag.AlignCenter, self._label)

        p.end()

    @staticmethod
    def _arc_color(frac: float) -> QColor:
        if frac > 0.75:
            return NEON_GREEN
        elif frac > 0.4:
            return NEON_CYAN
        else:
            return NEON_PINK


# ── Gesture history list ──────────────────────────────────────────────────

class GestureHistoryWidget(QWidget):
    """
    Scrolling list of recent gesture events with timestamps.
    Max 20 entries shown.
    """

    MAX = 20

    def __init__(self, parent=None):
        super().__init__(parent)
        self._entries: deque = deque(maxlen=self.MAX)
        self.setMinimumHeight(180)

    def add_gesture(self, name: str, confidence: float):
        ts = time.strftime("%H:%M:%S")
        self._entries.appendleft((ts, name, confidence))
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(), BG_CARD)

        font_head = QFont("Courier New", 9, QFont.Weight.Bold)
        font_body = QFont("Courier New", 9)

        row_h = 22
        pad = 8
        for i, (ts, name, conf) in enumerate(self._entries):
            y = pad + i * row_h
            if y > self.height():
                break

            alpha = max(30, 255 - i * 18)
            color = QColor(0, 245, 212, alpha)  # NEON_CYAN fading

            p.setFont(font_head)
            p.setPen(QPen(color))
            label = name.replace("_", " ").upper()
            p.drawText(pad, y + 14, label)

            p.setFont(font_body)
            p.setPen(QPen(QColor(72, 85, 104, alpha)))
            p.drawText(self.width() - 120, y + 14, f"{ts}  {conf:.0%}")

        p.end()


# ── Performance sparkline ─────────────────────────────────────────────────

class PerformanceMonitor(QWidget):
    """
    Real-time sparkline graph showing FPS over time.
    """

    def __init__(self, history_len: int = 60, parent=None):
        super().__init__(parent)
        self._fps_hist: deque = deque([0.0] * history_len, maxlen=history_len)
        self._max_fps: float = 60.0
        self.setMinimumHeight(80)
        self.setMinimumWidth(200)

    def push_fps(self, fps: float):
        self._fps_hist.append(fps)
        self._max_fps = max(self._max_fps, fps * 1.1, 30.0)
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(), BG_CARD)

        w, h = self.width(), self.height()
        pad = 6
        inner_w = w - 2 * pad
        inner_h = h - 2 * pad

        data = list(self._fps_hist)
        n = len(data)
        if n < 2:
            return

        # Build path
        path = QPainterPath()
        for i, fps in enumerate(data):
            x = pad + i * inner_w / (n - 1)
            y = pad + inner_h - (fps / self._max_fps) * inner_h
            if i == 0:
                path.moveTo(x, y)
            else:
                path.lineTo(x, y)

        # Filled area
        fill_path = QPainterPath(path)
        fill_path.lineTo(pad + inner_w, pad + inner_h)
        fill_path.lineTo(pad, pad + inner_h)
        fill_path.closeSubpath()

        grad = QLinearGradient(0, pad, 0, pad + inner_h)
        grad.setColorAt(0, QColor(0, 180, 216, 120))
        grad.setColorAt(1, QColor(0, 180, 216, 0))
        p.fillPath(fill_path, QBrush(grad))

        # Line
        pen = QPen(NEON_BLUE, 1.5, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
        p.setPen(pen)
        p.drawPath(path)

        # FPS label
        p.setPen(QPen(NEON_GREEN))
        p.setFont(QFont("Courier New", 8))
        current_fps = data[-1]
        p.drawText(pad + 2, pad + 12, f"FPS {current_fps:.0f}")
        p.drawText(pad + 2, h - pad - 2, f"0")
        p.drawText(w - 40, pad + 12, f"{self._max_fps:.0f}")

        p.end()


# ── Hotkey badge pill ─────────────────────────────────────────────────────

class HotkeyBadge(QWidget):
    """
    Small coloured pill showing gesture → action binding.
    """

    def __init__(self, gesture: str, action: str, parent=None):
        super().__init__(parent)
        self._gesture = gesture.replace("_", " ").upper()
        self._action  = action.replace("_", " ")
        self.setFixedHeight(28)
        self.setMinimumWidth(180)

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)

        w, h = self.width(), self.height()
        radius = h / 2

        # Background pill
        p.setBrush(QBrush(QColor("#141920")))
        p.setPen(QPen(NEON_CYAN, 1))
        p.drawRoundedRect(QRectF(0, 0, w, h), radius, radius)

        # Gesture label (left)
        p.setPen(QPen(NEON_CYAN))
        p.setFont(QFont("Courier New", 8, QFont.Weight.Bold))
        p.drawText(QRectF(8, 0, w * 0.45, h), Qt.AlignmentFlag.AlignVCenter, self._gesture)

        # Arrow
        p.setPen(QPen(QColor("#4a5568")))
        mid = w * 0.5
        p.drawText(QRectF(mid - 10, 0, 20, h), Qt.AlignmentFlag.AlignCenter, "→")

        # Action label (right)
        p.setPen(QPen(NEON_GREEN))
        p.setFont(QFont("Courier New", 8))
        p.drawText(QRectF(mid + 5, 0, w * 0.45, h), Qt.AlignmentFlag.AlignVCenter, self._action)

        p.end()
