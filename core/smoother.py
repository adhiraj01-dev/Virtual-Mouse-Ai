"""
core/smoother.py — Multi-stage cursor smoothing pipeline.

Pipeline:
  Raw landmark point
    → Dead-zone gate
    → Kalman filter (optional)
    → Exponential moving average
    → Moving average buffer
    → Adaptive sensitivity scaling
    → Final screen coordinate
"""

from __future__ import annotations
import logging
from collections import deque
from typing import Tuple

import numpy as np

logger = logging.getLogger("GestureOS.smoother")


# ─────────────────────────────────────────────
# Kalman Filter (2-D, constant velocity model)
# ─────────────────────────────────────────────

class KalmanFilter2D:
    """
    A simple 2-D Kalman filter for cursor position smoothing.
    State: [x, y, vx, vy]
    """

    def __init__(self, process_noise: float = 1e-3, measure_noise: float = 1e-1):
        # State transition matrix
        self.F = np.array([
            [1, 0, 1, 0],
            [0, 1, 0, 1],
            [0, 0, 1, 0],
            [0, 0, 0, 1],
        ], dtype=float)

        # Measurement matrix (we observe x, y only)
        self.H = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0],
        ], dtype=float)

        self.Q = np.eye(4) * process_noise   # process noise covariance
        self.R = np.eye(2) * measure_noise   # measurement noise covariance
        self.P = np.eye(4) * 1.0             # error covariance
        self.x = np.zeros((4, 1))            # state estimate

        self._initialized = False

    def update(self, mx: float, my: float) -> Tuple[float, float]:
        z = np.array([[mx], [my]])

        if not self._initialized:
            self.x[0, 0] = mx
            self.x[1, 0] = my
            self._initialized = True
            return mx, my

        # Predict
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q

        # Update
        y = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(4) - K @ self.H) @ self.P

        return float(self.x[0, 0]), float(self.x[1, 0])

    def reset(self):
        self._initialized = False
        self.P = np.eye(4)
        self.x = np.zeros((4, 1))


# ─────────────────────────────────────────────
# Main smoother
# ─────────────────────────────────────────────

class CursorSmoother:
    """
    Combines dead-zone, Kalman, EMA, and moving-average smoothing
    plus adaptive screen-space mapping.
    """

    def __init__(
        self,
        screen_w: int,
        screen_h: int,
        cam_w: int,
        cam_h: int,
        alpha: float = 0.35,       # EMA weight (lower = smoother, higher = faster)
        ma_window: int = 5,        # moving-average window size
        dead_zone: int = 8,        # px dead-zone radius
        sensitivity: float = 1.5,  # multiplier for cursor speed
        use_kalman: bool = True,
    ):
        self.screen_w = screen_w
        self.screen_h = screen_h
        self.cam_w = cam_w
        self.cam_h = cam_h
        self.alpha = alpha
        self.dead_zone = dead_zone
        self.sensitivity = sensitivity
        self.use_kalman = use_kalman

        self._kalman = KalmanFilter2D() if use_kalman else None
        self._ema_x: float | None = None
        self._ema_y: float | None = None
        self._ma_buf: deque = deque(maxlen=ma_window)
        self._prev_screen: Tuple[int, int] = (screen_w // 2, screen_h // 2)

        logger.info(
            "CursorSmoother: alpha=%.2f, dz=%d, sens=%.2f, kalman=%s",
            alpha, dead_zone, sensitivity, use_kalman
        )

    # ── public API ──────────────────────────────

    def smooth(self, norm_x: float, norm_y: float) -> Tuple[int, int]:
        """
        Convert normalised hand coordinate (0–1) to smoothed screen pixel.
        norm_x, norm_y: MediaPipe landmark in [0, 1] space.
        Returns (screen_x, screen_y).
        """
        # 1. Flip x for mirror effect
        norm_x = 1.0 - norm_x

        # 2. Kalman filter on normalised coords
        if self.use_kalman and self._kalman:
            norm_x, norm_y = self._kalman.update(norm_x, norm_y)

        # 3. EMA
        if self._ema_x is None:
            self._ema_x, self._ema_y = norm_x, norm_y
        else:
            self._ema_x = self.alpha * norm_x + (1 - self.alpha) * self._ema_x
            self._ema_y = self.alpha * norm_y + (1 - self.alpha) * self._ema_y

        # 4. Moving average buffer
        self._ma_buf.append((self._ema_x, self._ema_y))
        avg_x = sum(p[0] for p in self._ma_buf) / len(self._ma_buf)
        avg_y = sum(p[1] for p in self._ma_buf) / len(self._ma_buf)

        # 5. Map to screen with sensitivity
        # Center-biased mapping: expand the centre region
        cx = (avg_x - 0.5) * self.sensitivity + 0.5
        cy = (avg_y - 0.5) * self.sensitivity + 0.5
        cx = max(0.0, min(1.0, cx))
        cy = max(0.0, min(1.0, cy))

        target_x = int(cx * self.screen_w)
        target_y = int(cy * self.screen_h)

        # 6. Dead-zone: ignore tiny movements
        dx = target_x - self._prev_screen[0]
        dy = target_y - self._prev_screen[1]
        dist = (dx ** 2 + dy ** 2) ** 0.5
        if dist < self.dead_zone:
            return self._prev_screen

        self._prev_screen = (target_x, target_y)
        return self._prev_screen

    def set_alpha(self, alpha: float):
        self.alpha = max(0.05, min(1.0, alpha))

    def set_sensitivity(self, s: float):
        self.sensitivity = max(0.5, min(5.0, s))

    def set_dead_zone(self, dz: int):
        self.dead_zone = max(0, dz)

    def reset(self):
        if self._kalman:
            self._kalman.reset()
        self._ema_x = self._ema_y = None
        self._ma_buf.clear()
        self._prev_screen = (self.screen_w // 2, self.screen_h // 2)
