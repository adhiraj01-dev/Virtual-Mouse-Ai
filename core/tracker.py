from __future__ import annotations
import logging
from dataclasses import dataclass
from typing import List, Tuple

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision as mp_vision
from mediapipe.tasks.python.components.containers import landmark as mp_landmark
import urllib.request
import os

logger = logging.getLogger("GestureOS.tracker")

# Auto-download the hand landmarker model if not present
MODEL_PATH = os.path.join(os.path.dirname(__file__), "hand_landmarker.task")
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"

def _ensure_model():
    if not os.path.exists(MODEL_PATH):
        print("Downloading MediaPipe hand model (~25MB)...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print("Model downloaded.")

WRIST      = 0
THUMB_TIP  = 4
INDEX_TIP  = 8
MIDDLE_TIP = 12
RING_TIP   = 16
PINKY_TIP  = 20

CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (0,9),(9,10),(10,11),(11,12),
    (0,13),(13,14),(14,15),(15,16),
    (0,17),(17,18),(18,19),(19,20),
    (5,9),(9,13),(13,17),
]


@dataclass
class HandResult:
    landmarks: List[Tuple[float, float, float]]
    handedness: str
    landmark_px: List[Tuple[int, int]]
    bbox: Tuple[int, int, int, int]
    confidence: float

    def tip(self, idx: int) -> Tuple[float, float]:
        return self.landmarks[idx][0], self.landmarks[idx][1]

    def tip_px(self, idx: int) -> Tuple[int, int]:
        return self.landmark_px[idx]


class HandTracker:
    def __init__(
        self,
        max_hands: int = 2,
        detection_confidence: float = 0.7,
        tracking_confidence: float = 0.6,
    ):
        _ensure_model()

        base_options = mp_tasks.BaseOptions(model_asset_path=MODEL_PATH)
        options = mp_vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=mp_vision.RunningMode.VIDEO,
            num_hands=max_hands,
            min_hand_detection_confidence=detection_confidence,
            min_hand_presence_confidence=detection_confidence,
            min_tracking_confidence=tracking_confidence,
        )
        self._detector = mp_vision.HandLandmarker.create_from_options(options)
        self._frame_timestamp_ms = 0
        logger.info("HandTracker initialised (max_hands=%d)", max_hands)

    def process(self, bgr_frame: np.ndarray) -> List[HandResult]:
        h, w = bgr_frame.shape[:2]
        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        self._frame_timestamp_ms += 33
        raw = self._detector.detect_for_video(mp_image, self._frame_timestamp_ms)

        results: List[HandResult] = []
        if not raw.hand_landmarks:
            return results

        for lm_list, handedness_list in zip(raw.hand_landmarks, raw.handedness):
            landmarks = [(lm.x, lm.y, lm.z) for lm in lm_list]
            landmark_px = [(int(lm.x * w), int(lm.y * h)) for lm in lm_list]

            xs = [p[0] for p in landmark_px]
            ys = [p[1] for p in landmark_px]
            bx = max(0, min(xs) - 20)
            by = max(0, min(ys) - 20)
            bw = min(w, max(xs) + 20) - bx
            bh = min(h, max(ys) + 20) - by

            side = handedness_list[0].category_name
            conf = handedness_list[0].score

            results.append(HandResult(
                landmarks=landmarks,
                handedness=side,
                landmark_px=landmark_px,
                bbox=(bx, by, bw, bh),
                confidence=conf,
            ))

        return results

    def draw(self, frame: np.ndarray, hand: HandResult) -> np.ndarray:
        for start_idx, end_idx in CONNECTIONS:
            p1 = hand.landmark_px[start_idx]
            p2 = hand.landmark_px[end_idx]
            cv2.line(frame, p1, p2, (0, 140, 220), 1, cv2.LINE_AA)

        for px in hand.landmark_px:
            cv2.circle(frame, px, 4, (0, 255, 180), -1, cv2.LINE_AA)

        bx, by, bw, bh = hand.bbox
        cv2.rectangle(frame, (bx, by), (bx + bw, by + bh), (0, 220, 255), 1)

        label = f"{hand.handedness} {hand.confidence:.0%}"
        cv2.putText(frame, label, (bx, by - 8),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 220, 255), 1, cv2.LINE_AA)
        return frame

    def close(self):
        self._detector.close()
        logger.info("HandTracker closed.")