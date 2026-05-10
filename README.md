# GestureOS ⬡
## AI-Powered Gesture-Controlled Desktop System

> Control your entire computer with hand gestures. No touch required.

---

```
   ██████╗ ███████╗███████╗████████╗██╗   ██╗██████╗ ███████╗ ██████╗ ███████╗
  ██╔════╝ ██╔════╝██╔════╝╚══██╔══╝██║   ██║██╔══██╗██╔════╝██╔═══██╗██╔════╝
  ██║  ███╗█████╗  ███████╗   ██║   ██║   ██║██████╔╝█████╗  ██║   ██║███████╗
  ██║   ██║██╔══╝  ╚════██║   ██║   ██║   ██║██╔══██╗██╔══╝  ██║   ██║╚════██║
  ╚██████╔╝███████╗███████║   ██║   ╚██████╔╝██║  ██║███████╗╚██████╔╝███████║
   ╚═════╝ ╚══════╝╚══════╝   ╚═╝    ╚═════╝ ╚═╝  ╚═╝╚══════╝ ╚═════╝ ╚══════╝
```

---

## Features

| Feature | Details |
|---|---|
| **Real-time tracking** | MediaPipe Hands — 21 landmarks, up to 2 hands, 45–60 FPS |
| **Ultra-smooth cursor** | Kalman filter + EMA + moving average pipeline |
| **AI gesture recognition** | TensorFlow/PyTorch MLP classifier, trainable |
| **Full desktop control** | Mouse, keyboard, volume, brightness, media, screenshots |
| **Cyberpunk GUI** | PyQt6 dashboard with live camera, gesture log, sliders |
| **Custom training** | Record → label → train your own gestures in-app |
| **Gesture profiles** | default / media / gaming — hot-swappable |
| **Cross-platform** | Windows · macOS · Linux |

---

## Gestures (Default Profile)

| Gesture | Action |
|---|---|
| ✋ Open Palm | Move cursor |
| ✊ Fist | Left click |
| 🤏 Pinch | Drag & drop |
| ✌️ Peace | Right click |
| 👍 Thumbs Up | Scroll up |
| 👎 Thumbs Down | Scroll down |
| 👉 Swipe Right | Alt+Tab next |
| 👈 Swipe Left | Alt+Tab previous |
| 🖖 Three Fingers | Middle click |
| 🖐️ Spread | Screenshot |

---

## Project Structure

```
GestureOS/
├── main.py                  ← Entry point
├── requirements.txt
├── README.md
│
├── core/
│   ├── tracker.py           ← MediaPipe hand tracking
│   ├── smoother.py          ← Kalman + EMA + moving average
│   ├── gestures.py          ← Rule-based gesture engine
│   ├── classifier.py        ← TF/PyTorch neural classifier
│   ├── controller.py        ← Desktop action dispatcher
│   └── pipeline.py          ← Main processing loop (thread)
│
├── ai_model/
│   ├── train.py             ← CLI training & recording tool
│   └── dataset/             ← Recorded gesture samples (.json)
│       └── <gesture_name>/
│           └── 0001.json
│
├── gui/
│   ├── dashboard.py         ← PyQt6 main window
│   └── widgets.py           ← Custom widgets (ring, sparkline, etc.)
│
├── utils/
│   ├── config.py            ← JSON config manager
│   ├── fps.py               ← FPS counter
│   └── logger.py            ← Rotating log setup
│
├── config/
│   └── settings.json        ← User settings (auto-saved)
│
└── assets/
    └── style.qss            ← Global Qt stylesheet
```

---

## Installation

### Prerequisites

- Python 3.9–3.11 (3.10 recommended)
- Webcam
- ~4 GB RAM (8 GB recommended)
- NVIDIA GPU optional (for GPU-accelerated TF)

### Step 1 — Clone / download

```bash
git clone https://github.com/yourname/GestureOS.git
cd GestureOS
```

### Step 2 — Create virtual environment

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### Step 3 — Install dependencies

```bash
pip install -r requirements.txt
```

> **Windows extra:** For hardware volume control, also run:
> ```bash
> pip install pycaw comtypes
> ```

> **GPU acceleration:** Replace `tensorflow` with `tensorflow-gpu` in requirements.txt and install CUDA 11.8 + cuDNN 8.6.

### Step 4 — Run

```bash
python main.py
```

---

## Training Your Own Gestures

### Step 1 — Record samples

```bash
python -m ai_model.train record --gesture open_palm --samples 200
```

Hold the gesture in front of your webcam. Press **SPACE** to capture each sample, **Q** to quit.

Repeat for every gesture you want to recognise:
```bash
python -m ai_model.train record --gesture fist --samples 200
python -m ai_model.train record --gesture pinch --samples 200
# ... etc.
```

### Step 2 — Train the model

```bash
python -m ai_model.train train --epochs 80
```

The model is saved to `ai_model/model.h5` and loaded automatically on next launch.

### Step 3 — In-app training

You can also record and train entirely within the GUI using the **🧠 TRAINING** tab.

---

## Configuration

All settings are stored in `config/settings.json` and editable via the GUI **⚙ SETTINGS** tab.

| Key | Default | Description |
|---|---|---|
| `smoothing_alpha` | `0.35` | EMA weight — lower = smoother, higher = faster |
| `sensitivity` | `1.5` | Cursor speed multiplier |
| `dead_zone` | `8` | Minimum pixel movement before cursor moves |
| `kalman_enabled` | `true` | Enable Kalman filter |
| `confidence_threshold` | `0.82` | Minimum gesture confidence to act |
| `gesture_hold_frames` | `6` | Frames gesture must persist before firing |
| `target_fps` | `60` | Camera capture target |
| `active_profile` | `"default"` | Active gesture profile name |

---

## Gesture Profiles

Three built-in profiles, fully editable via the **🗺 MAPPING** tab:

- **default** — General desktop control
- **media** — Music/video focused (play, next, volume)
- **gaming** — Low-latency click/drag optimised

---

## Architecture

```
Webcam
  │
  ▼
HandTracker (MediaPipe)
  │  21 landmarks × 2 hands
  ▼
GestureEngine (rules + AI)
  │  gesture name + confidence
  ├──→ CursorSmoother (Kalman → EMA → MA)
  │         │
  │         ▼
  │    screen (x, y)
  │
  ▼
DesktopController (PyAutoGUI + pynput)
  │
  ▼
System action (click, scroll, hotkey, volume…)
```

All subsystems run in a dedicated `GesturePipeline` thread. The PyQt6 GUI receives frame and gesture data via thread-safe Qt signals.

---

## Performance Tips

- **Lighting:** Even, front-facing light gives the best tracking
- **Background:** Plain, non-cluttered backgrounds help MediaPipe
- **Distance:** Keep hand 40–80 cm from camera
- **GPU:** Enable TF GPU for ~10 ms faster inference per frame
- **FPS cap:** Lower `target_fps` to 30 on slower machines
- **Smoothing:** Increase `smoothing_alpha` for faster response at cost of shakiness

---

## Platform Notes

### Windows
- Volume control via `pycaw` (install separately)
- Brightness via `screen-brightness-control`
- Run as admin if brightness control fails

### macOS
- Volume via `osascript` (built-in, no extras needed)
- May require **Accessibility** and **Camera** permissions in System Settings

### Linux
- Volume via `amixer` (install `alsa-utils`)
- Brightness via `screen-brightness-control` (may need `sudo`)
- Wayland: use XWayland or set `QT_QPA_PLATFORM=xcb`

---

## Troubleshooting

| Problem | Fix |
|---|---|
| "Cannot open camera" | Check `camera_index` in settings (try 0, 1, 2) |
| Cursor jitters | Lower `smoothing_alpha` (e.g. 0.2) or increase `dead_zone` |
| Gestures not detected | Improve lighting; re-record training samples |
| Low FPS | Lower `target_fps` to 30; disable GPU if causing issues |
| PyQt6 not found | `pip install PyQt6` |
| TensorFlow import error | `pip install tensorflow` or use PyTorch fallback |

---

## Contributing

1. Fork the repo
2. Create a feature branch: `git checkout -b feat/my-feature`
3. Commit: `git commit -m "feat: add my feature"`
4. Push and open a PR

---

## Licence

MIT — free for personal and commercial use.

---

## Credits

Built with:
- [MediaPipe](https://mediapipe.dev/) — hand landmark detection
- [OpenCV](https://opencv.org/) — computer vision pipeline
- [TensorFlow](https://tensorflow.org/) / [PyTorch](https://pytorch.org/) — gesture AI
- [PyAutoGUI](https://pyautogui.readthedocs.io/) — desktop automation
- [PyQt6](https://www.riverbankcomputing.com/software/pyqt/) — GUI framework

---

*GestureOS — Because touching your keyboard is so last decade.*
