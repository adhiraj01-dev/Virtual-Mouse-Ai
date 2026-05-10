"""
utils/config.py — Centralized configuration management.
Loads from config/settings.json and exposes typed properties.
"""

import json
import os
import logging

DEFAULTS = {
    "camera_index": 0,
    "frame_width": 640,
    "frame_height": 480,
    "target_fps": 60,
    "smoothing_alpha": 0.35,
    "kalman_enabled": True,
    "dead_zone": 8,
    "sensitivity": 1.5,
    "confidence_threshold": 0.82,
    "gesture_hold_frames": 6,
    "scroll_speed": 3,
    "volume_step": 5,
    "brightness_step": 5,
    "gpu_acceleration": False,
    "dark_mode": True,
    "show_landmarks": True,
    "show_fps": True,
    "model_path": "ai_model/model.h5",
    "active_profile": "default",
    "gesture_profiles": {
        "default": {
            "open_palm": "move_cursor",
            "fist": "left_click",
            "pinch": "drag",
            "peace": "right_click",
            "thumbs_up": "scroll_up",
            "thumbs_down": "scroll_down",
            "swipe_left": "alt_tab_prev",
            "swipe_right": "alt_tab_next",
            "two_finger_tap": "middle_click",
            "spread": "screenshot"
        }
    }
}

CONFIG_PATH = os.path.join(
    os.path.dirname(os.path.dirname(__file__)), "config", "settings.json"
)


class Config:
    def __init__(self):
        self._data = dict(DEFAULTS)
        self._load()

    def _load(self):
        if os.path.exists(CONFIG_PATH):
            try:
                with open(CONFIG_PATH, "r") as f:
                    saved = json.load(f)
                self._data.update(saved)
                logging.getLogger("GestureOS").info("Config loaded from disk.")
            except Exception as e:
                logging.getLogger("GestureOS").warning(f"Config load failed: {e}")

    def save(self):
        os.makedirs(os.path.dirname(CONFIG_PATH), exist_ok=True)
        with open(CONFIG_PATH, "w") as f:
            json.dump(self._data, f, indent=2)

    def get(self, key, default=None):
        return self._data.get(key, default)

    def set(self, key, value):
        self._data[key] = value
        self.save()

    def __getattr__(self, key):
        if key.startswith("_"):
            raise AttributeError(key)
        return self._data.get(key)

    def update(self, d: dict):
        self._data.update(d)
        self.save()
