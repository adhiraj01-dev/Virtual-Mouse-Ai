"""
core/gestures.py — Rule-based + AI-assisted gesture definitions.

Provides:
  GestureEngine   – analyses HandResult objects and emits named gestures
  GestureEvent    – dataclass emitted by the engine
"""

from __future__ import annotations
import logging
import math
import time
from dataclasses import dataclass, field
from typing import Optional, List, Tuple

from core.tracker import HandResult

logger = logging.getLogger("GestureOS.gestures")

# ── Landmark indices ─────────────────────────
WRIST = 0
THUMB_CMC, THUMB_MCP, THUMB_IP, THUMB_TIP = 1, 2, 3, 4
INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP = 5, 6, 7, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP = 9, 10, 11, 12
RING_MCP, RING_PIP, RING_DIP, RING_TIP = 13, 14, 15, 16
PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP = 17, 18, 19, 20


# ── Public gesture names (canonical strings) ─
class G:
    NONE          = "none"
    OPEN_PALM     = "open_palm"
    FIST          = "fist"
    PINCH         = "pinch"
    PEACE         = "peace"
    THUMBS_UP     = "thumbs_up"
    THUMBS_DOWN   = "thumbs_down"
    SWIPE_LEFT    = "swipe_left"
    SWIPE_RIGHT   = "swipe_right"
    SWIPE_UP      = "swipe_up"
    SWIPE_DOWN    = "swipe_down"
    TWO_FINGER_TAP = "two_finger_tap"
    SPREAD        = "spread"
    POINT         = "point"
    OK            = "ok"
    DRAG          = "drag"
    HOLD          = "hold"


@dataclass
class GestureEvent:
    name: str
    confidence: float
    hand_index: int          # 0 = first detected hand
    position: Tuple[float, float]   # normalised (x, y) of index tip
    timestamp: float = field(default_factory=time.time)
    extra: dict = field(default_factory=dict)


# ── Helpers ──────────────────────────────────

def _dist(a: Tuple[float, float, float], b: Tuple[float, float, float]) -> float:
    return math.sqrt((a[0]-b[0])**2 + (a[1]-b[1])**2)


def _finger_extended(lm: list, tip: int, pip: int) -> bool:
    """Finger is extended if TIP y < PIP y (higher on screen = smaller y)."""
    return lm[tip][1] < lm[pip][1]


def _thumb_extended(lm: list) -> bool:
    """Thumb is extended if tip x is significantly past IP joint."""
    return abs(lm[THUMB_TIP][0] - lm[THUMB_IP][0]) > 0.04


def _finger_states(lm: list) -> Tuple[bool, bool, bool, bool, bool]:
    """Returns (thumb, index, middle, ring, pinky) extended booleans."""
    thumb  = _thumb_extended(lm)
    index  = _finger_extended(lm, INDEX_TIP, INDEX_PIP)
    middle = _finger_extended(lm, MIDDLE_TIP, MIDDLE_PIP)
    ring   = _finger_extended(lm, RING_TIP, RING_PIP)
    pinky  = _finger_extended(lm, PINKY_TIP, PINKY_PIP)
    return thumb, index, middle, ring, pinky


def _pinch_distance(lm: list) -> float:
    """Distance between thumb tip and index tip (normalised 0-1)."""
    return _dist(lm[THUMB_TIP], lm[INDEX_TIP])


# ── Core rule engine ─────────────────────────

class GestureEngine:
    """
    Classifies hand pose from landmark data using geometric rules,
    optionally blending with an AI model confidence score.

    Gesture stability: a gesture must be detected for `hold_frames`
    consecutive frames before it is emitted, reducing false positives.
    """

    PINCH_THRESH = 0.055
    SPREAD_THRESH = 0.28

    def __init__(
        self,
        hold_frames: int = 6,
        confidence_threshold: float = 0.82,
        ai_classifier=None,       # optional AIClassifier instance
    ):
        self._hold_frames = hold_frames
        self._conf_thresh = confidence_threshold
        self._ai = ai_classifier

        # Stability state
        self._candidate: str = G.NONE
        self._candidate_count: int = 0
        self._current: str = G.NONE

        # Swipe tracking
        self._swipe_history: List[Tuple[float, float, float]] = []  # (x, y, t)
        self._swipe_cooldown: float = 0.0

        logger.info("GestureEngine initialised (hold=%d, thresh=%.2f)", hold_frames, confidence_threshold)

    def update(self, hands: List[HandResult]) -> List[GestureEvent]:
        """
        Call every frame with the list of detected hands.
        Returns a list of GestureEvents (may be empty).
        """
        events: List[GestureEvent] = []

        for idx, hand in enumerate(hands):
            raw = self._classify_hand(hand)
            gesture = self._stabilise(raw)

            # Swipe detection (stateful, uses index tip trajectory)
            ix, iy = hand.landmarks[INDEX_TIP][:2]
            swipe = self._detect_swipe(ix, iy)
            if swipe:
                gesture = swipe

            if gesture != G.NONE:
                conf = hand.confidence
                if self._ai:
                    ai_conf = self._ai.predict_confidence(hand, gesture)
                    conf = 0.4 * conf + 0.6 * ai_conf

                if conf >= self._conf_thresh:
                    events.append(GestureEvent(
                        name=gesture,
                        confidence=conf,
                        hand_index=idx,
                        position=(hand.landmarks[INDEX_TIP][0],
                                  hand.landmarks[INDEX_TIP][1]),
                        extra={"pinch_dist": _pinch_distance(hand.landmarks)}
                    ))

        return events

    # ── Internal classifiers ─────────────────

    def _classify_hand(self, hand: HandResult) -> str:
        lm = hand.landmarks
        t, i, m, r, p = _finger_states(lm)
        pinch = _pinch_distance(lm)

        # Pinch
        if pinch < self.PINCH_THRESH:
            return G.PINCH

        # OK gesture (thumb+index ring, rest extended)
        if pinch < 0.09 and m and r and p:
            return G.OK

        # Open palm – all five extended
        if t and i and m and r and p:
            spread = _dist(lm[THUMB_TIP], lm[PINKY_TIP])
            if spread > self.SPREAD_THRESH:
                return G.SPREAD
            return G.OPEN_PALM

        # Fist – none extended
        if not i and not m and not r and not p:
            return G.FIST

        # Point (only index)
        if i and not m and not r and not p:
            return G.POINT

        # Peace (index + middle)
        if i and m and not r and not p:
            return G.PEACE

        # Two-finger tap (index + middle, both bent slightly)
        if not i and not m and not r and not p and t:
            return G.THUMBS_UP

        # Thumbs down
        if not t and not i and not m and not r and not p:
            return G.FIST

        # Thumbs up
        if t and not i and not m and not r and not p:
            return G.THUMBS_UP

        # Three fingers
        if i and m and r and not p:
            return G.TWO_FINGER_TAP

        return G.NONE

    def _stabilise(self, raw: str) -> str:
        """Require gesture to persist for hold_frames before emitting."""
        if raw == self._candidate:
            self._candidate_count += 1
        else:
            self._candidate = raw
            self._candidate_count = 1

        if self._candidate_count >= self._hold_frames:
            self._current = raw
        return self._current

    def _detect_swipe(self, x: float, y: float) -> Optional[str]:
        now = time.time()
        if now < self._swipe_cooldown:
            return None

        self._swipe_history.append((x, y, now))
        # Keep only last 0.4 s
        self._swipe_history = [(xx, yy, tt) for xx, yy, tt in self._swipe_history
                                if now - tt < 0.4]

        if len(self._swipe_history) < 6:
            return None

        first_x, first_y, _ = self._swipe_history[0]
        last_x, last_y, _ = self._swipe_history[-1]
        dx = last_x - first_x
        dy = last_y - first_y

        THRESH = 0.18
        if abs(dx) > THRESH and abs(dx) > abs(dy) * 1.5:
            self._swipe_history.clear()
            self._swipe_cooldown = now + 0.5
            return G.SWIPE_LEFT if dx < 0 else G.SWIPE_RIGHT

        if abs(dy) > THRESH and abs(dy) > abs(dx) * 1.5:
            self._swipe_history.clear()
            self._swipe_cooldown = now + 0.5
            return G.SWIPE_UP if dy < 0 else G.SWIPE_DOWN

        return None

    def set_hold_frames(self, n: int):
        self._hold_frames = max(1, n)

    def set_confidence_threshold(self, t: float):
        self._conf_thresh = max(0.0, min(1.0, t))

    def reset(self):
        self._candidate = G.NONE
        self._candidate_count = 0
        self._current = G.NONE
        self._swipe_history.clear()
