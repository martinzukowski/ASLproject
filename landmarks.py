"""Helpers for interpreting MediaPipe hand landmark arrays."""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

# MediaPipe hand landmark indices
WRIST = 0
THUMB_TIP = 4
INDEX_TIP = 8
INDEX_PIP = 6
MIDDLE_TIP = 12
MIDDLE_PIP = 10
RING_TIP = 16
RING_PIP = 14
PINKY_TIP = 20
PINKY_PIP = 18

FINGERTIPS = (THUMB_TIP, INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP)


def _pt(landmarks: Sequence, idx: int) -> np.ndarray:
    lm = landmarks[idx]
    z = getattr(lm, "z", 0.0)
    return np.array([lm.x, lm.y, z], dtype=float)


def distance(a: Sequence, b: Sequence) -> float:
    return float(np.linalg.norm(np.array(a[:3]) - np.array(b[:3])))


def finger_extended(
    landmarks: Sequence,
    tip_idx: int,
    pip_idx: int,
    wrist_idx: int = WRIST,
    *,
    extended_ratio: float,
    curled_ratio: float,
) -> bool | None:
    """Return True if extended, False if curled, None if ambiguous."""
    tip_dist = distance(_pt(landmarks, tip_idx), _pt(landmarks, wrist_idx))
    pip_dist = distance(_pt(landmarks, pip_idx), _pt(landmarks, wrist_idx))

    if tip_dist > pip_dist * extended_ratio:
        return True
    if tip_dist < pip_dist * curled_ratio:
        return False
    return None


def fingertips_clustered(landmarks: Sequence, threshold: float) -> bool:
    tips = [_pt(landmarks, idx) for idx in FINGERTIPS]
    max_dist = 0.0
    for i, a in enumerate(tips):
        for b in tips[i + 1 :]:
            max_dist = max(max_dist, distance(a, b))
    return max_dist < threshold


def fingers_spread(landmarks: Sequence, threshold: float) -> bool:
    tips = [_pt(landmarks, idx) for idx in FINGERTIPS]
    min_dist = math.inf
    for i, a in enumerate(tips):
        for b in tips[i + 1 :]:
            min_dist = min(min_dist, distance(a, b))
    return min_dist > threshold


def index_middle_crossed(landmarks: Sequence, threshold: float) -> bool:
    return distance(_pt(landmarks, INDEX_TIP), _pt(landmarks, MIDDLE_TIP)) < threshold


def index_middle_together(landmarks: Sequence, threshold: float) -> bool:
    return distance(_pt(landmarks, INDEX_TIP), _pt(landmarks, MIDDLE_TIP)) < threshold


def thumb_index_touch(landmarks: Sequence, threshold: float) -> bool:
    return distance(_pt(landmarks, THUMB_TIP), _pt(landmarks, INDEX_TIP)) < threshold


def thumb_near_middle(landmarks: Sequence, threshold: float) -> bool:
    return distance(_pt(landmarks, THUMB_TIP), _pt(landmarks, MIDDLE_TIP)) < threshold


def count_partial_fingers(
    landmarks: Sequence,
    finger_pairs: Sequence[tuple[int, int]],
    *,
    extended_ratio: float,
    curled_ratio: float,
) -> int:
    """Count fingers that are neither clearly extended nor clearly curled."""
    count = 0
    for tip_idx, pip_idx in finger_pairs:
        state = finger_extended(
            landmarks,
            tip_idx,
            pip_idx,
            extended_ratio=extended_ratio,
            curled_ratio=curled_ratio,
        )
        if state is None:
            count += 1
    return count


def palm_center(landmarks: Sequence) -> tuple[float, float]:
    xs = [landmarks[i].x for i in (WRIST, INDEX_PIP, MIDDLE_PIP, RING_PIP, PINKY_PIP)]
    ys = [landmarks[i].y for i in (WRIST, INDEX_PIP, MIDDLE_PIP, RING_PIP, PINKY_PIP)]
    return sum(xs) / len(xs), sum(ys) / len(ys)


def hand_peace_axis(landmarks: Sequence) -> tuple[float, float]:
    """Direction from wrist through the index+middle pair."""
    wrist = _pt(landmarks, WRIST)
    index_middle = (_pt(landmarks, INDEX_TIP) + _pt(landmarks, MIDDLE_TIP)) / 2
    vec = index_middle - wrist
    length = float(np.linalg.norm(vec[:2]))
    if length < 1e-6:
        return 0.0, 0.0
    return float(vec[0] / length), float(vec[1] / length)


def angle_between_2d(a: tuple[float, float], b: tuple[float, float]) -> float:
    dot = a[0] * b[0] + a[1] * b[1]
    dot = max(-1.0, min(1.0, dot))
    return math.degrees(math.acos(dot))
