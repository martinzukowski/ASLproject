"""Visual overlay effects triggered by combo matches."""

from __future__ import annotations

import math
import time

import cv2
import numpy as np

import config


class FireballEffect:
    """Procedural fireball burst drawn on the frame center."""

    def __init__(self, duration_ms: int = config.FIREBALL_DURATION_MS) -> None:
        self.duration_ms = duration_ms
        self._started_at: float | None = None
        self.label: str = ""

    @property
    def active(self) -> bool:
        if self._started_at is None:
            return False
        elapsed = (time.time() - self._started_at) * 1000
        return elapsed < self.duration_ms

    def trigger(self, combo_name: str) -> None:
        self._started_at = time.time()
        self.label = combo_name

    def render(self, frame: np.ndarray) -> np.ndarray:
        if not self.active or self._started_at is None:
            return frame

        elapsed_ms = (time.time() - self._started_at) * 1000
        progress = min(elapsed_ms / self.duration_ms, 1.0)

        h, w = frame.shape[:2]
        cx, cy = w // 2, h // 2
        overlay = frame.copy()

        # Expanding core
        radius = int(40 + progress * 180)
        cv2.circle(overlay, (cx, cy), radius, (0, 140, 255), -1)
        cv2.circle(overlay, (cx, cy), max(radius - 20, 1), (0, 220, 255), -1)

        # Particle ring
        for i in range(16):
            angle = (i / 16) * 2 * math.pi + progress * 4
            dist = radius + 30 + progress * 60
            px = int(cx + math.cos(angle) * dist)
            py = int(cy + math.sin(angle) * dist)
            cv2.circle(overlay, (px, py), 8, (0, 100, 255), -1)

        alpha = 0.65 * (1.0 - progress * 0.5)
        cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)

        cv2.putText(
            frame,
            self.label,
            (cx - 120, cy - radius - 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )
        return frame


class ShadowCloneEffect:
    """Mirrored clone duplicate of the user."""

    def __init__(self, duration_ms: int = config.SHADOW_CLONE_DURATION_MS) -> None:
        self.duration_ms = duration_ms
        self._started_at: float | None = None
        self.label: str = "Shadow Clone"

    @property
    def active(self) -> bool:
        if self._started_at is None:
            return False
        elapsed = (time.time() - self._started_at) * 1000
        return elapsed < self.duration_ms

    def trigger(self) -> None:
        self._started_at = time.time()

    def render(self, frame: np.ndarray) -> np.ndarray:
        if not self.active or self._started_at is None:
            return frame

        elapsed_ms = (time.time() - self._started_at) * 1000
        progress = min(elapsed_ms / self.duration_ms, 1.0)

        h, w = frame.shape[:2]
        output = frame.copy()

        if progress < 0.2:
            intensity = progress / 0.2
        elif progress > 0.75:
            intensity = (1.0 - progress) / 0.25
        else:
            intensity = 1.0

        offset = int(60 + 140 * min(progress / 0.5, 1.0))
        clone = cv2.flip(frame, 1)
        tinted = clone.astype(np.float32)
        tinted[:, :, 0] = np.clip(tinted[:, :, 0] * 1.35, 0, 255)
        tinted[:, :, 1] = np.clip(tinted[:, :, 1] * 0.85, 0, 255)
        tinted[:, :, 2] = np.clip(tinted[:, :, 2] * 1.15, 0, 255)
        clone = tinted.astype(np.uint8)

        alpha = 0.55 * intensity
        for dx in range(-2, 3):
            x_start = offset + dx * 3
            if x_start >= w:
                continue
            visible_w = w - x_start
            if visible_w <= 0:
                continue
            roi_out = output[:, x_start:]
            roi_clone = clone[:, :visible_w]
            cv2.addWeighted(roi_clone, alpha, roi_out, 1 - alpha, 0, roi_out)

        cx = w // 2
        glow = output.copy()
        cv2.circle(glow, (cx, h // 2), int(80 + 40 * intensity), (180, 80, 255), -1)
        cv2.addWeighted(glow, 0.25 * intensity, output, 1 - 0.25 * intensity, 0, output)

        cv2.putText(
            output,
            self.label,
            (cx - 130, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (220, 180, 255),
            2,
            cv2.LINE_AA,
        )
        return output
