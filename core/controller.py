"""
core/controller.py — Maps GestureEvents to desktop actions.

Wraps PyAutoGUI + pynput + platform-specific volume/brightness APIs.
All actions are non-blocking; heavy operations use a background thread.
"""

from __future__ import annotations
import logging
import os
import platform
import subprocess
import threading
import time
from typing import Tuple

import pyautogui

logger = logging.getLogger("GestureOS.controller")

# Safety: allow edge movement, disable fail-safe corner
pyautogui.FAILSAFE = False
pyautogui.PAUSE = 0.0  # we handle timing ourselves


class DesktopController:
    """
    Executes system-level actions triggered by gesture events.

    Public methods match gesture action strings defined in config:
      move_cursor, left_click, right_click, middle_click, drag,
      scroll_up, scroll_down, alt_tab_prev, alt_tab_next,
      screenshot, volume_up, volume_down, brightness_up, brightness_down,
      media_play_pause, media_next, media_prev, copy, paste
    """

    def __init__(self, scroll_speed: int = 3, volume_step: int = 5, brightness_step: int = 5):
        self._scroll_speed = scroll_speed
        self._volume_step = volume_step
        self._brightness_step = brightness_step

        self._dragging = False
        self._drag_origin: Tuple[int, int] = (0, 0)

        self._screen_w, self._screen_h = pyautogui.size()
        self._platform = platform.system()  # "Windows" | "Linux" | "Darwin"

        self._last_click_time: float = 0.0
        self._click_cooldown: float = 0.35   # seconds between auto-clicks

        logger.info("DesktopController initialised (%s, %dx%d)",
                    self._platform, self._screen_w, self._screen_h)

    # ─────────────────────────────────────────
    # Cursor control
    # ─────────────────────────────────────────

    def move_cursor(self, x: int, y: int):
        """Move cursor to absolute screen position."""
        try:
            pyautogui.moveTo(x, y, _pause=False)
        except Exception:
            pass

    def left_click(self, x: int = None, y: int = None):
        now = time.time()
        if now - self._last_click_time < self._click_cooldown:
            return
        self._last_click_time = now
        try:
            if x is not None:
                pyautogui.click(x, y, button="left", _pause=False)
            else:
                pyautogui.click(button="left", _pause=False)
        except Exception:
            pass

    def right_click(self, x: int = None, y: int = None):
        now = time.time()
        if now - self._last_click_time < self._click_cooldown:
            return
        self._last_click_time = now
        try:
            if x is not None:
                pyautogui.click(x, y, button="right", _pause=False)
            else:
                pyautogui.click(button="right", _pause=False)
        except Exception:
            pass

    def middle_click(self):
        try:
            pyautogui.click(button="middle", _pause=False)
        except Exception:
            pass

    def double_click(self):
        try:
            pyautogui.doubleClick(_pause=False)
        except Exception:
            pass

    # ─────────────────────────────────────────
    # Drag & drop
    # ─────────────────────────────────────────

    def start_drag(self, x: int, y: int):
        if not self._dragging:
            self._drag_origin = (x, y)
            self._dragging = True
            pyautogui.mouseDown(x, y, button="left", _pause=False)
            logger.debug("Drag started at (%d, %d)", x, y)

    def update_drag(self, x: int, y: int):
        if self._dragging:
            pyautogui.moveTo(x, y, _pause=False)

    def end_drag(self, x: int = None, y: int = None):
        if self._dragging:
            if x is not None:
                pyautogui.mouseUp(x, y, button="left", _pause=False)
            else:
                pyautogui.mouseUp(button="left", _pause=False)
            self._dragging = False
            logger.debug("Drag ended")

    # ─────────────────────────────────────────
    # Scrolling
    # ─────────────────────────────────────────

    def scroll_up(self):
        pyautogui.scroll(self._scroll_speed, _pause=False)

    def scroll_down(self):
        pyautogui.scroll(-self._scroll_speed, _pause=False)

    # ─────────────────────────────────────────
    # Window management
    # ─────────────────────────────────────────

    def alt_tab_next(self):
        pyautogui.hotkey("alt", "tab")

    def alt_tab_prev(self):
        pyautogui.hotkey("alt", "shift", "tab")

    # ─────────────────────────────────────────
    # Clipboard
    # ─────────────────────────────────────────

    def copy(self):
        key = "command" if self._platform == "Darwin" else "ctrl"
        pyautogui.hotkey(key, "c")

    def paste(self):
        key = "command" if self._platform == "Darwin" else "ctrl"
        pyautogui.hotkey(key, "v")

    # ─────────────────────────────────────────
    # Screenshot
    # ─────────────────────────────────────────

    def screenshot(self):
        threading.Thread(target=self._screenshot_async, daemon=True).start()

    def _screenshot_async(self):
        try:
            from datetime import datetime
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            path = os.path.expanduser(f"~/Desktop/gesture_screenshot_{ts}.png")
            img = pyautogui.screenshot()
            img.save(path)
            logger.info("Screenshot saved: %s", path)
        except Exception as e:
            logger.error("Screenshot failed: %s", e)

    # ─────────────────────────────────────────
    # Volume
    # ─────────────────────────────────────────

    def volume_up(self):
        threading.Thread(target=self._vol, args=(+self._volume_step,), daemon=True).start()

    def volume_down(self):
        threading.Thread(target=self._vol, args=(-self._volume_step,), daemon=True).start()

    def _vol(self, delta: int):
        try:
            if self._platform == "Windows":
                from ctypes import cast, POINTER
                from comtypes import CLSCTX_ALL
                from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume
                devices = AudioUtilities.GetSpeakers()
                iface = devices.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
                vol = cast(iface, POINTER(IAudioEndpointVolume))
                current = int(vol.GetMasterVolumeLevelScalar() * 100)
                new_vol = max(0, min(100, current + delta))
                vol.SetMasterVolumeLevelScalar(new_vol / 100, None)
            elif self._platform == "Darwin":
                current = int(subprocess.check_output(
                    ["osascript", "-e", "output volume of (get volume settings)"]).decode().strip())
                new_vol = max(0, min(100, current + delta))
                subprocess.run(["osascript", "-e", f"set volume output volume {new_vol}"])
            else:
                # Linux: amixer
                action = "+" if delta > 0 else "-"
                subprocess.run(["amixer", "-q", "sset", "Master", f"{abs(delta)}%{action}"])
        except Exception as e:
            logger.warning("Volume control error: %s", e)

    # ─────────────────────────────────────────
    # Brightness
    # ─────────────────────────────────────────

    def brightness_up(self):
        threading.Thread(target=self._bright, args=(+self._brightness_step,), daemon=True).start()

    def brightness_down(self):
        threading.Thread(target=self._bright, args=(-self._brightness_step,), daemon=True).start()

    def _bright(self, delta: int):
        try:
            import screen_brightness_control as sbc
            current = sbc.get_brightness(display=0)
            if isinstance(current, list):
                current = current[0]
            sbc.set_brightness(max(0, min(100, current + delta)), display=0)
        except Exception as e:
            logger.warning("Brightness control error: %s", e)

    # ─────────────────────────────────────────
    # Media keys
    # ─────────────────────────────────────────

    def media_play_pause(self):
        pyautogui.press("playpause")

    def media_next(self):
        pyautogui.press("nexttrack")

    def media_prev(self):
        pyautogui.press("prevtrack")

    # ─────────────────────────────────────────
    # Generic dispatch
    # ─────────────────────────────────────────

    def dispatch(self, action: str, x: int = None, y: int = None):
        """
        Dispatch a named action (string from gesture profile mapping).
        Called by the main processing loop.
        """
        method = getattr(self, action, None)
        if callable(method):
            if x is not None and action in ("move_cursor", "left_click", "right_click"):
                method(x, y)
            else:
                method()
        else:
            logger.warning("Unknown action: %s", action)
