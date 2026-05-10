"""
core/classifier.py — Neural-network gesture classifier.

Architecture: Dense MLP on 63-dimensional landmark input (21 points × 3 coords).
Supports TensorFlow (Keras) primary, PyTorch fallback.
Provides training, saving, loading and inference.
"""

from __future__ import annotations
import logging
import os
import json
import numpy as np
from typing import Optional, List, Dict, Tuple

logger = logging.getLogger("GestureOS.classifier")

GESTURE_LABELS: List[str] = [
    "none", "open_palm", "fist", "pinch", "peace",
    "thumbs_up", "thumbs_down", "point", "ok",
    "spread", "two_finger_tap", "drag", "hold",
]
NUM_CLASSES = len(GESTURE_LABELS)
INPUT_DIM = 63  # 21 landmarks × 3 (x, y, z)


# ── Feature extraction ────────────────────────

def landmarks_to_feature(landmarks) -> np.ndarray:
    """
    Flatten 21 (x, y, z) landmarks into a 63-dim normalised vector.
    Normalisation: translate so wrist=origin, scale by max extent.
    """
    arr = np.array([(lm[0], lm[1], lm[2]) for lm in landmarks], dtype=np.float32)
    # Translate
    arr -= arr[0]
    # Scale
    scale = np.max(np.abs(arr)) + 1e-6
    arr /= scale
    return arr.flatten()


# ── TensorFlow classifier ─────────────────────

def _build_keras_model() -> "tf.keras.Model":
    import tensorflow as tf
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(INPUT_DIM,)),
        tf.keras.layers.Dense(256, activation="relu"),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(128, activation="relu"),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dense(NUM_CLASSES, activation="softmax"),
    ])
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


class TFClassifier:
    def __init__(self, model_path: Optional[str] = None):
        import tensorflow as tf
        self._tf = tf
        self._model = _build_keras_model()
        self._trained = False
        if model_path and os.path.exists(model_path):
            self.load(model_path)

    def predict(self, landmarks) -> Tuple[str, float]:
        feat = landmarks_to_feature(landmarks).reshape(1, -1)
        probs = self._model.predict(feat, verbose=0)[0]
        idx = int(np.argmax(probs))
        return GESTURE_LABELS[idx], float(probs[idx])

    def predict_confidence(self, hand, gesture_name: str) -> float:
        feat = landmarks_to_feature(hand.landmarks).reshape(1, -1)
        probs = self._model.predict(feat, verbose=0)[0]
        if gesture_name in GESTURE_LABELS:
            return float(probs[GESTURE_LABELS.index(gesture_name)])
        return 0.5

    def train(self, X: np.ndarray, y: np.ndarray, epochs: int = 50, val_split: float = 0.2):
        history = self._model.fit(
            X, y,
            epochs=epochs,
            validation_split=val_split,
            batch_size=32,
            verbose=1,
        )
        self._trained = True
        return history

    def save(self, path: str):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self._model.save(path)
        logger.info("Model saved to %s", path)

    def load(self, path: str):
        self._model = self._tf.keras.models.load_model(path)
        self._trained = True
        logger.info("Model loaded from %s", path)


# ── PyTorch fallback ──────────────────────────

class TorchClassifier:
    def __init__(self, model_path: Optional[str] = None):
        import torch
        import torch.nn as nn

        class MLP(nn.Module):
            def __init__(self):
                super().__init__()
                self.net = nn.Sequential(
                    nn.Linear(INPUT_DIM, 256), nn.ReLU(), nn.BatchNorm1d(256), nn.Dropout(0.3),
                    nn.Linear(256, 128), nn.ReLU(), nn.BatchNorm1d(128), nn.Dropout(0.2),
                    nn.Linear(128, 64), nn.ReLU(),
                    nn.Linear(64, NUM_CLASSES),
                )
            def forward(self, x):
                return self.net(x)

        self._torch = torch
        self._nn = nn
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._model = MLP().to(self._device)
        self._trained = False

        if model_path and os.path.exists(model_path.replace(".h5", ".pt")):
            self.load(model_path.replace(".h5", ".pt"))

    def predict(self, landmarks) -> Tuple[str, float]:
        import torch.nn.functional as F
        feat = self._torch.tensor(
            landmarks_to_feature(landmarks), dtype=self._torch.float32
        ).unsqueeze(0).to(self._device)
        self._model.eval()
        with self._torch.no_grad():
            logits = self._model(feat)
            probs = F.softmax(logits, dim=1)[0].cpu().numpy()
        idx = int(np.argmax(probs))
        return GESTURE_LABELS[idx], float(probs[idx])

    def predict_confidence(self, hand, gesture_name: str) -> float:
        _, conf = self.predict(hand.landmarks)
        return conf

    def train(self, X: np.ndarray, y: np.ndarray, epochs: int = 50):
        import torch, torch.nn.functional as F
        from torch.utils.data import TensorDataset, DataLoader

        dataset = TensorDataset(
            torch.tensor(X, dtype=torch.float32),
            torch.tensor(y, dtype=torch.long)
        )
        loader = DataLoader(dataset, batch_size=32, shuffle=True)
        opt = torch.optim.Adam(self._model.parameters(), lr=1e-3)

        for epoch in range(epochs):
            self._model.train()
            total_loss = 0.0
            for xb, yb in loader:
                xb, yb = xb.to(self._device), yb.to(self._device)
                opt.zero_grad()
                loss = F.cross_entropy(self._model(xb), yb)
                loss.backward()
                opt.step()
                total_loss += loss.item()
            if (epoch + 1) % 10 == 0:
                logger.info("Epoch %d/%d — loss %.4f", epoch+1, epochs, total_loss/len(loader))

        self._trained = True

    def save(self, path: str):
        pt_path = path.replace(".h5", ".pt")
        self._torch.save(self._model.state_dict(), pt_path)
        logger.info("PyTorch model saved to %s", pt_path)

    def load(self, path: str):
        self._model.load_state_dict(self._torch.load(path, map_location=self._device))
        self._trained = True
        logger.info("PyTorch model loaded from %s", path)


# ── Auto-select backend ───────────────────────

def build_classifier(model_path: Optional[str] = None):
    """
    Returns a TFClassifier if TensorFlow is available, else TorchClassifier.
    """
    try:
        import tensorflow as tf  # noqa
        logger.info("Using TensorFlow backend for gesture AI.")
        return TFClassifier(model_path)
    except ImportError:
        pass

    try:
        import torch  # noqa
        logger.info("Using PyTorch backend for gesture AI.")
        return TorchClassifier(model_path)
    except ImportError:
        logger.warning("Neither TensorFlow nor PyTorch found — AI classifier disabled.")
        return None
