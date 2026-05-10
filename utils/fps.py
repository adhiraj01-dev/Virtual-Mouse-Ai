"""
utils/fps.py — High-precision FPS counter with rolling average.
"""

import time
from collections import deque


class FPSCounter:
    """
    Tracks frames per second using a sliding window of timestamps.
    Thread-safe enough for single-producer use.
    """

    def __init__(self, window: int = 30):
        self._window = window
        self._timestamps: deque = deque(maxlen=window)

    def tick(self):
        """Call once per frame."""
        self._timestamps.append(time.perf_counter())

    @property
    def fps(self) -> float:
        if len(self._timestamps) < 2:
            return 0.0
        elapsed = self._timestamps[-1] - self._timestamps[0]
        if elapsed <= 0:
            return 0.0
        return (len(self._timestamps) - 1) / elapsed

    def reset(self):
        self._timestamps.clear()
