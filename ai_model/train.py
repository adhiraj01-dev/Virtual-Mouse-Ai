"""
ai_model/train.py — Gesture model training pipeline.

Usage:
    python -m ai_model.train --dataset ai_model/dataset --output ai_model/model.h5 --epochs 80

Dataset format:
    ai_model/dataset/<gesture_name>/<sample_id>.json
    Each JSON: {"landmarks": [[x,y,z], ...] × 21}

The script also supports recording new samples via webcam (--record mode).
"""

from __future__ import annotations
import argparse
import glob
import json
import logging
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from core.classifier import (
    landmarks_to_feature, GESTURE_LABELS, build_classifier
)

logger = logging.getLogger("GestureOS.train")
logging.basicConfig(level=logging.INFO)


# ── Dataset loading ────────────────────────────

def load_dataset(dataset_dir: str):
    X, y = [], []
    for label_idx, label in enumerate(GESTURE_LABELS):
        folder = os.path.join(dataset_dir, label)
        if not os.path.isdir(folder):
            continue
        files = glob.glob(os.path.join(folder, "*.json"))
        logger.info("  %-20s  %d samples", label, len(files))
        for fpath in files:
            try:
                with open(fpath) as f:
                    data = json.load(f)
                lm = data["landmarks"]
                X.append(landmarks_to_feature(lm))
                y.append(label_idx)
            except Exception as e:
                logger.warning("Skip %s: %s", fpath, e)
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.int32)


# ── Recording mode ─────────────────────────────

def record_samples(dataset_dir: str, gesture: str, n_samples: int = 200):
    """
    Open webcam and record `n_samples` landmark snapshots for `gesture`.
    Press SPACE to capture, Q to quit early.
    """
    import mediapipe as mp

    if gesture not in GESTURE_LABELS:
        logger.error("Unknown gesture '%s'. Valid: %s", gesture, GESTURE_LABELS)
        return

    save_dir = os.path.join(dataset_dir, gesture)
    os.makedirs(save_dir, exist_ok=True)

    mp_hands = mp.solutions.hands
    hands_model = mp_hands.Hands(max_num_hands=1,
                                  min_detection_confidence=0.7,
                                  min_tracking_confidence=0.6)

    cap = cv2.VideoCapture(0)
    count = 0
    logger.info("Recording '%s'. Press SPACE to capture, Q to quit.", gesture)

    while cap.isOpened() and count < n_samples:
        ret, frame = cap.read()
        if not ret:
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        results = hands_model.process(rgb)
        rgb.flags.writeable = True

        landmarks = None
        if results.multi_hand_landmarks:
            lm_list = results.multi_hand_landmarks[0]
            landmarks = [(lm.x, lm.y, lm.z) for lm in lm_list.landmark]
            # Draw
            mp.solutions.drawing_utils.draw_landmarks(
                frame, lm_list, mp_hands.HAND_CONNECTIONS
            )

        status = f"Gesture: {gesture} | Captured: {count}/{n_samples}"
        cv2.putText(frame, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (0, 255, 0), 2)
        cv2.putText(frame, "SPACE=capture  Q=quit", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        cv2.imshow("GestureOS — Recording", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord(" ") and landmarks:
            fname = os.path.join(save_dir, f"{count:04d}.json")
            with open(fname, "w") as f:
                json.dump({"landmarks": landmarks, "gesture": gesture}, f)
            count += 1
            logger.info("Saved sample %d", count)

    cap.release()
    cv2.destroyAllWindows()
    hands_model.close()
    logger.info("Recording complete. %d samples saved to %s", count, save_dir)


# ── Main ───────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="GestureOS AI Model Training")
    subparsers = parser.add_subparsers(dest="mode")

    # Train subcommand
    train_p = subparsers.add_parser("train", help="Train the gesture classifier")
    train_p.add_argument("--dataset", default="ai_model/dataset")
    train_p.add_argument("--output", default="ai_model/model.h5")
    train_p.add_argument("--epochs", type=int, default=80)

    # Record subcommand
    rec_p = subparsers.add_parser("record", help="Record gesture samples via webcam")
    rec_p.add_argument("--dataset", default="ai_model/dataset")
    rec_p.add_argument("--gesture", required=True)
    rec_p.add_argument("--samples", type=int, default=200)

    args = parser.parse_args()

    if args.mode == "record":
        record_samples(args.dataset, args.gesture, args.samples)

    elif args.mode == "train":
        logger.info("Loading dataset from %s ...", args.dataset)
        X, y = load_dataset(args.dataset)
        if len(X) == 0:
            logger.error("No samples found. Run 'python -m ai_model.train record' first.")
            sys.exit(1)

        logger.info("Dataset: %d samples, %d classes", len(X), len(set(y.tolist())))

        classifier = build_classifier()
        if classifier is None:
            logger.error("No ML backend available (install tensorflow or torch).")
            sys.exit(1)

        logger.info("Training for %d epochs...", args.epochs)
        classifier.train(X, y, epochs=args.epochs)
        classifier.save(args.output)
        logger.info("✓ Model saved to %s", args.output)

    else:
        parser.print_help()


if __name__ == "__main__":
    main()
