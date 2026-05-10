"""
core/pipeline.py — Main gesture processing loop.

Runs in a dedicated thread. Captures frames, runs tracking,
gesture recognition, smoothing, and dispatches controller actions.
Emits frame data via Qt signals for the GUI.
"""

from __future__ import annotations
import logging
import threading
import time
from typing import Optional, Callable

import cv2
import numpy as np
import pyautogui

from core.tracker import HandTracker
from core.smoother import CursorSmoother
from core.gestures import GestureEngine, G
from core.controller import DesktopController
from utils.fps import FPSCounter

logger = logging.getLogger("GestureOS.pipeline")


class GesturePipeline(threading.Thread):
    """
    Captures webcam frames in a loop, processes gesture recognition,
    and dispatches desktop actions.

    Provides:
      - on_frame(bgr_frame, hand_results, gesture_name, fps)  callback
      - on_gesture(gesture_name, confidence)                  callback
    """

    def __init__(
        self,
        config,
        on_frame: Optional[Callable] = None,
        on_gesture: Optional[Callable] = None,
        on_error: Optional[Callable] = None,
    ):
        super().__init__(daemon=True, name="GesturePipeline")
        self._cfg = config
        self._on_frame = on_frame
        self._on_gesture = on_gesture
        self._on_error = on_error

        self._running = threading.Event()
        self._paused = threading.Event()
        self._paused.set()  # not paused by default

        self._fps = FPSCounter(window=30)
        self._screen_w, self._screen_h = pyautogui.size()

        # Subsystems (initialised in run())
        self._tracker: Optional[HandTracker] = None
        self._smoother: Optional[CursorSmoother] = None
        self._engine: Optional[GestureEngine] = None
        self._controller: Optional[DesktopController] = None

        # Current state
        self.current_gesture: str = G.NONE
        self.current_fps: float = 0.0

        # Drag state
        self._drag_active: bool = False

        logger.info("GesturePipeline created.")

    # ─────────────────────────────────────────
    # Thread control
    # ─────────────────────────────────────────

    def start_pipeline(self):
        self._running.set()
        self.start()

    def stop_pipeline(self):
        self._running.clear()

    def pause(self):
        self._paused.clear()

    def resume(self):
        self._paused.set()

    @property
    def is_running(self) -> bool:
        return self._running.is_set()

    # ─────────────────────────────────────────
    # Runtime config updates (thread-safe)
    # ─────────────────────────────────────────

    def set_sensitivity(self, v: float):
        if self._smoother:
            self._smoother.set_sensitivity(v)

    def set_alpha(self, v: float):
        if self._smoother:
            self._smoother.set_alpha(v)

    def set_dead_zone(self, v: int):
        if self._smoother:
            self._smoother.set_dead_zone(v)

    # ─────────────────────────────────────────
    # Main loop
    # ─────────────────────────────────────────

    def run(self):
        cfg = self._cfg

        # Init tracker
        self._tracker = HandTracker(
            max_hands=2,
            detection_confidence=0.70,
            tracking_confidence=0.60,
        )

        # Init smoother
        cam_w = cfg.get("frame_width", 640)
        cam_h = cfg.get("frame_height", 480)
        self._smoother = CursorSmoother(
            screen_w=self._screen_w,
            screen_h=self._screen_h,
            cam_w=cam_w,
            cam_h=cam_h,
            alpha=cfg.get("smoothing_alpha", 0.35),
            dead_zone=cfg.get("dead_zone", 8),
            sensitivity=cfg.get("sensitivity", 1.5),
            use_kalman=cfg.get("kalman_enabled", True),
        )

        # Init gesture engine
        ai_classifier = None
        model_path = cfg.get("model_path", "ai_model/model.h5")
        try:
            from core.classifier import build_classifier
            ai_classifier = build_classifier(model_path)
        except Exception as e:
            logger.warning("AI classifier not loaded: %s", e)

        self._engine = GestureEngine(
            hold_frames=cfg.get("gesture_hold_frames", 6),
            confidence_threshold=cfg.get("confidence_threshold", 0.82),
            ai_classifier=ai_classifier,
        )

        # Init controller
        self._controller = DesktopController(
            scroll_speed=cfg.get("scroll_speed", 3),
            volume_step=cfg.get("volume_step", 5),
            brightness_step=cfg.get("brightness_step", 5),
        )

        # Open camera
        cam_idx = cfg.get("camera_index", 0)
        cap = cv2.VideoCapture(cam_idx)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, cam_w)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cam_h)
        cap.set(cv2.CAP_PROP_FPS, cfg.get("target_fps", 60))

        if not cap.isOpened():
            logger.error("Cannot open camera %d", cam_idx)
            if self._on_error:
                self._on_error(f"Cannot open camera {cam_idx}")
            return

        logger.info("Pipeline running (cam=%d, %dx%d)", cam_idx, cam_w, cam_h)
        target_period = 1.0 / cfg.get("target_fps", 60)

        try:
            while self._running.is_set():
                t0 = time.perf_counter()

                # Pause support
                if not self._paused.is_set():
                    time.sleep(0.05)
                    continue

                ret, frame = cap.read()
                if not ret:
                    logger.warning("Frame read failure.")
                    time.sleep(0.01)
                    continue

                # Detect hands
                hands = self._tracker.process(frame)

                # Draw landmarks if enabled
                if cfg.get("show_landmarks", True):
                    for h in hands:
                        self._tracker.draw(frame, h)

                # Process gestures
                events = self._engine.update(hands)

                # Act on primary hand
                gesture_name = G.NONE
                if hands:
                    primary = hands[0]
                    ix, iy = primary.landmarks[8][:2]   # index tip
                    sx, sy = self._smoother.smooth(ix, iy)

                    if events:
                        ev = events[0]
                        gesture_name = ev.name
                        self._dispatch_gesture(ev, sx, sy)
                    else:
                        gesture_name = G.NONE
                        # Only move cursor when open_palm / point
                        if self.current_gesture in (G.OPEN_PALM, G.POINT, G.NONE):
                            self._controller.move_cursor(sx, sy)

                        # End drag if was dragging
                        if self._drag_active:
                            self._controller.end_drag(sx, sy)
                            self._drag_active = False

                self.current_gesture = gesture_name

                # FPS
                self._fps.tick()
                self.current_fps = self._fps.fps

                # FPS overlay
                if cfg.get("show_fps", True):
                    cv2.putText(
                        frame, f"FPS: {self.current_fps:.0f}",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (0, 255, 100), 2, cv2.LINE_AA
                    )
                    if gesture_name != G.NONE:
                        cv2.putText(
                            frame, gesture_name.upper().replace("_", " "),
                            (10, 60), cv2.FONT_HERSHEY_SIMPLEX,
                            0.65, (0, 200, 255), 2, cv2.LINE_AA
                        )

                # Callbacks
                if self._on_frame:
                    self._on_frame(frame, hands, gesture_name, self.current_fps)
                if self._on_gesture and gesture_name != G.NONE:
                    conf = events[0].confidence if events else 0.0
                    self._on_gesture(gesture_name, conf)

                # Frame-rate cap
                elapsed = time.perf_counter() - t0
                sleep_t = target_period - elapsed
                if sleep_t > 0:
                    time.sleep(sleep_t)

        finally:
            cap.release()
            self._tracker.close()
            logger.info("Pipeline stopped.")

    # ─────────────────────────────────────────
    # Gesture → action dispatch
    # ─────────────────────────────────────────

    def _dispatch_gesture(self, event, sx: int, sy: int):
        """Map gesture to controller action using active profile."""
        cfg = self._cfg
        profile_name = cfg.get("active_profile", "default")
        profiles = cfg.get("gesture_profiles", {})
        mapping = profiles.get(profile_name, {})

        action = mapping.get(event.name)
        if not action:
            return

        ctrl = self._controller

        # Special handling for cursor / drag
        if action == "move_cursor":
            ctrl.move_cursor(sx, sy)

        elif action == "drag":
            if not self._drag_active:
                ctrl.start_drag(sx, sy)
                self._drag_active = True
            else:
                ctrl.update_drag(sx, sy)

        else:
            # End any active drag first
            if self._drag_active:
                ctrl.end_drag(sx, sy)
                self._drag_active = False
            ctrl.dispatch(action, x=sx, y=sy)
