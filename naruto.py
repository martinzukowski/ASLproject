"""Hidden Naruto easter-egg detection."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Sequence

import config
import landmarks as lm


def _extended(landmarks: Sequence, tip: int, pip: int) -> bool | None:
    return lm.finger_extended(
        landmarks,
        tip,
        pip,
        extended_ratio=config.FINGER_EXTENDED_RATIO,
        curled_ratio=config.FINGER_CURLED_RATIO,
    )


def peace_fingers_together(landmarks: Sequence) -> bool:
    """Index + middle extended and touching; ring + pinky curled."""
    index_up = _extended(landmarks, lm.INDEX_TIP, lm.INDEX_PIP)
    middle_up = _extended(landmarks, lm.MIDDLE_TIP, lm.MIDDLE_PIP)
    ring_up = _extended(landmarks, lm.RING_TIP, lm.RING_PIP)
    pinky_up = _extended(landmarks, lm.PINKY_TIP, lm.PINKY_PIP)

    return (
        index_up is True
        and middle_up is True
        and lm.index_middle_together(landmarks, config.INDEX_MIDDLE_TOGETHER_THRESHOLD)
        and ring_up is False
        and pinky_up is False
    )


def _palm_distance(a: Sequence, b: Sequence) -> float:
    return lm.distance(lm.palm_center(a), lm.palm_center(b))


def _hands_plus_shaped(hand_a: Sequence, hand_b: Sequence) -> bool:
    axis_a = lm.hand_peace_axis(hand_a)
    axis_b = lm.hand_peace_axis(hand_b)
    if axis_a == (0.0, 0.0) or axis_b == (0.0, 0.0):
        return False
    angle = lm.angle_between_2d(axis_a, axis_b)
    return config.SHADOW_CLONE_AXIS_ANGLE_MIN <= angle <= config.SHADOW_CLONE_AXIS_ANGLE_MAX


def _both_hands_peace_apart(hands: Sequence[Sequence]) -> bool:
    if len(hands) < 2:
        return False
    hand_a, hand_b = hands[0], hands[1]
    if not peace_fingers_together(hand_a) or not peace_fingers_together(hand_b):
        return False
    dist = _palm_distance(hand_a, hand_b)
    return config.SHADOW_CLONE_APART_MIN <= dist <= config.SHADOW_CLONE_APART_MAX


def _merge_pose(hands: Sequence[Sequence]) -> bool:
    """
    Merge step — works while hands are close OR when the back hand is occluded
    and only the front hand remains visible.
    """
    if len(hands) >= 2:
        hand_a, hand_b = hands[0], hands[1]
        if not peace_fingers_together(hand_a) or not peace_fingers_together(hand_b):
            return False
        dist = _palm_distance(hand_a, hand_b)
        if dist > config.SHADOW_CLONE_MERGE_DISTANCE:
            return False
        if dist <= config.SHADOW_CLONE_VERY_CLOSE_DISTANCE:
            return True
        return _hands_plus_shaped(hand_a, hand_b)

    if len(hands) == 1:
        hand = hands[0]
        if not peace_fingers_together(hand):
            return False
        cx, cy = lm.palm_center(hand)
        return (
            abs(cx - 0.5) <= config.SHADOW_CLONE_CENTER_X_MAX
            and abs(cy - 0.5) <= config.SHADOW_CLONE_CENTER_Y_MAX
        )

    return False


def detect_naruto(landmarks: Sequence | None) -> str | None:
    """Single-hand signs for the Fireball Jutsu combo."""
    if landmarks is None:
        return None

    index_up = _extended(landmarks, lm.INDEX_TIP, lm.INDEX_PIP)
    middle_up = _extended(landmarks, lm.MIDDLE_TIP, lm.MIDDLE_PIP)
    ring_up = _extended(landmarks, lm.RING_TIP, lm.RING_PIP)
    pinky_up = _extended(landmarks, lm.PINKY_TIP, lm.PINKY_PIP)

    if lm.fingertips_clustered(landmarks, config.FINGERTIP_CLUSTER_THRESHOLD):
        return "boar"

    if (
        lm.index_middle_crossed(landmarks, config.INDEX_MIDDLE_CROSS_THRESHOLD)
        and ring_up is False
        and pinky_up is False
    ):
        return "tiger"

    if (
        index_up
        and middle_up is False
        and ring_up is False
        and pinky_up is False
        and not lm.index_middle_crossed(landmarks, config.INDEX_MIDDLE_CROSS_THRESHOLD)
    ):
        return "rat"

    return None


@dataclass
class ShadowCloneDetector:
    """
    Two-phase Shadow Clone detection that handles hand occlusion.

    1. Charge: both hands visible, peace fingers, held apart
    2. Merge: bring hands together within a short window — triggers even if
       the back hand disappears behind the front one
    """

    _pair_since: float | None = field(default=None, init=False)
    _armed_until: float | None = field(default=None, init=False)
    _merge_since: float | None = field(default=None, init=False)
    _cooldown_until: float | None = field(default=None, init=False)

    def update(self, hands: Sequence[Sequence] | None, now: float | None = None) -> bool:
        now = time.time() if now is None else now
        hand_list = list(hands) if hands else []

        if self._cooldown_until and now < self._cooldown_until:
            return False

        if self._armed_until and now > self._armed_until:
            self._clear_armed()

        if _both_hands_peace_apart(hand_list):
            if self._pair_since is None:
                self._pair_since = now
            elif (now - self._pair_since) * 1000 >= config.SHADOW_CLONE_PAIR_HOLD_MS:
                self._armed_until = now + config.SHADOW_CLONE_MERGE_WINDOW_MS / 1000
        elif not self._armed_until:
            self._pair_since = None

        if not self._armed_until:
            self._merge_since = None
            return False

        if _merge_pose(hand_list):
            if self._merge_since is None:
                self._merge_since = now
            elif (now - self._merge_since) * 1000 >= config.SHADOW_CLONE_MERGE_HOLD_MS:
                self._cooldown_until = now + config.SHADOW_CLONE_COOLDOWN_MS / 1000
                self._clear_all()
                return True
        else:
            self._merge_since = None

        return False

    @property
    def charged(self) -> bool:
        if self._armed_until is None:
            return False
        return time.time() < self._armed_until

    def _clear_armed(self) -> None:
        self._armed_until = None
        self._merge_since = None
        self._pair_since = None

    def _clear_all(self) -> None:
        self._clear_armed()
        self._pair_since = None
