# ASLproject

Real-time ASL fingerspelling teacher using webcam hand tracking (MediaPipe + OpenCV).

## Features

- Live hand landmark tracking (up to 2 hands)
- Rule-based ASL letter detection (A, B, C, D, E, F, I, K, L, O, R, T, U, V, W, Y)
- Fingerspelled word building with practice prompts
- Hidden Naruto easter eggs: Fireball Jutsu combo and Shadow Clone pose

## Setup

```bash
python -m pip install -r requirements.txt
python scripts/download_model.py
python main.py
```

Press **Q** or **Esc** to quit.

## Requirements

- Python 3.11+
- Webcam
- Windows/macOS/Linux

## Project layout

| File | Purpose |
|------|---------|
| `main.py` | Webcam loop and HUD |
| `asl.py` | ASL letter detection rules |
| `teacher.py` | Word speller and practice coach |
| `hands.py` | MediaPipe hand tracker wrapper |
| `naruto.py` | Easter-egg jutsu detection |
| `config.py` | Tunable thresholds |

## CI

GitHub Actions runs on every push to `main` and on pull requests: installs deps, downloads the model, and verifies imports.
