"""MediaPipe Hand Landmarker wrapper (tasks API)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import (
    HandLandmarker,
    HandLandmarkerOptions,
    HandLandmarksConnections,
    RunningMode,
)

import config
from landmarks import WRIST

MODEL_PATH = Path(__file__).resolve().parent / "models" / "hand_landmarker.task"

HAND_COLORS = ((0, 255, 0), (255, 128, 0))


@dataclass
class TrackedHand:
    landmarks: list
    label: str  # "Left" or "Right" (camera-relative after mirror flip)


class HandTracker:
    def __init__(self) -> None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Missing model at {MODEL_PATH}. "
                "Download hand_landmarker.task into the models/ folder."
            )

        # IMAGE mode re-detects every frame — much better for two hands than
        # VIDEO mode, which often latches onto a single hand.
        options = HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(MODEL_PATH)),
            running_mode=RunningMode.IMAGE,
            num_hands=config.MAX_NUM_HANDS,
            min_hand_detection_confidence=config.MIN_DETECTION_CONFIDENCE,
            min_hand_presence_confidence=config.MIN_HAND_PRESENCE_CONFIDENCE,
            min_tracking_confidence=config.MIN_TRACKING_CONFIDENCE,
        )
        self._landmarker = HandLandmarker.create_from_options(options)

    def process(self, rgb_frame: np.ndarray) -> list[TrackedHand]:
        rgb_frame = np.ascontiguousarray(rgb_frame)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        result = self._landmarker.detect(mp_image)
        if not result.hand_landmarks:
            return []

        hands: list[TrackedHand] = []
        for i, landmarks in enumerate(result.hand_landmarks):
            label = "?"
            if result.handedness and i < len(result.handedness):
                label = result.handedness[i][0].category_name
            hands.append(TrackedHand(landmarks=landmarks, label=label))

        hands.sort(key=lambda h: h.landmarks[WRIST].x)
        return hands

    def close(self) -> None:
        self._landmarker.close()


def draw_landmarks(frame, hand: TrackedHand, *, color_index: int = 0) -> None:
    h, w = frame.shape[:2]
    landmarks = hand.landmarks
    color = HAND_COLORS[color_index % len(HAND_COLORS)]
    points = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]

    for connection in HandLandmarksConnections.HAND_CONNECTIONS:
        start = points[connection.start]
        end = points[connection.end]
        cv2.line(frame, start, end, color, 2)

    for x, y in points:
        cv2.circle(frame, (x, y), 4, color, -1)

    wrist_x, wrist_y = points[WRIST]
    cv2.putText(
        frame,
        hand.label,
        (wrist_x - 20, wrist_y - 12),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        color,
        1,
        cv2.LINE_AA,
    )
