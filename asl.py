"""ASL fingerspelling letter detection from hand landmarks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import config
import landmarks as lm

_FINGER_PAIRS = (
    (lm.INDEX_TIP, lm.INDEX_PIP),
    (lm.MIDDLE_TIP, lm.MIDDLE_PIP),
    (lm.RING_TIP, lm.RING_PIP),
    (lm.PINKY_TIP, lm.PINKY_PIP),
)


@dataclass(frozen=True)
class AslLetter:
    id: str
    char: str
    description: str


ASL_LETTERS: dict[str, AslLetter] = {
    "a": AslLetter("a", "A", "Closed fist, thumb beside fingers"),
    "b": AslLetter("b", "B", "Flat hand, fingers up, thumb across palm"),
    "c": AslLetter("c", "C", "Curved hand, fingers partially bent"),
    "d": AslLetter("d", "D", "Index up, others curled"),
    "e": AslLetter("e", "E", "Fingers curled, thumb across knuckles"),
    "f": AslLetter("f", "F", "Index + thumb circle, other fingers up"),
    "i": AslLetter("i", "I", "Pinky extended only"),
    "k": AslLetter("k", "K", "Index up, middle angled, thumb out"),
    "l": AslLetter("l", "L", "Index + thumb extended (L shape)"),
    "o": AslLetter("o", "O", "Fingertips touching in an O"),
    "r": AslLetter("r", "R", "Index + middle crossed"),
    "t": AslLetter("t", "T", "Thumb tucked between index and middle"),
    "u": AslLetter("u", "U", "Index + middle together, up"),
    "v": AslLetter("v", "V", "Index + middle spread (peace sign)"),
    "w": AslLetter("w", "W", "Index, middle, ring extended"),
    "y": AslLetter("y", "Y", "Thumb + pinky extended"),
}


def _extended(landmarks: Sequence, tip: int, pip: int) -> bool | None:
    return lm.finger_extended(
        landmarks,
        tip,
        pip,
        extended_ratio=config.FINGER_EXTENDED_RATIO,
        curled_ratio=config.FINGER_CURLED_RATIO,
    )


def _all_curled(landmarks: Sequence) -> bool:
    return all(
        _extended(landmarks, tip, pip) is False
        for tip, pip in _FINGER_PAIRS
    )


def detect_asl(landmarks: Sequence | None) -> str | None:
    """Return ASL letter id if a rule matches, else None."""
    if landmarks is None:
        return None

    index_up = _extended(landmarks, lm.INDEX_TIP, lm.INDEX_PIP)
    middle_up = _extended(landmarks, lm.MIDDLE_TIP, lm.MIDDLE_PIP)
    ring_up = _extended(landmarks, lm.RING_TIP, lm.RING_PIP)
    pinky_up = _extended(landmarks, lm.PINKY_TIP, lm.PINKY_PIP)
    thumb_up = _extended(landmarks, lm.THUMB_TIP, lm.INDEX_PIP)

    index_middle_crossed = lm.index_middle_crossed(landmarks, config.INDEX_MIDDLE_CROSS_THRESHOLD)
    index_middle_together = lm.index_middle_together(landmarks, config.INDEX_MIDDLE_TOGETHER_THRESHOLD)
    partial_fingers = lm.count_partial_fingers(
        landmarks,
        _FINGER_PAIRS,
        extended_ratio=config.FINGER_EXTENDED_RATIO,
        curled_ratio=config.FINGER_CURLED_RATIO,
    )

    # O — fingertips form a circle
    if lm.fingertips_clustered(landmarks, config.FINGERTIP_CLUSTER_THRESHOLD):
        return "o"

    # F — thumb + index touch, middle/ring/pinky extended
    if (
        middle_up
        and ring_up
        and pinky_up
        and lm.thumb_index_touch(landmarks, config.THUMB_INDEX_TOUCH_THRESHOLD)
    ):
        return "f"

    # R — crossed index and middle
    if index_middle_crossed and ring_up is False and pinky_up is False:
        return "r"

    # K — index up, middle partially bent, ring/pinky down, thumb out
    if (
        index_up
        and middle_up is None
        and ring_up is False
        and pinky_up is False
        and thumb_up
    ):
        return "k"

    # T — index up, thumb tucked between index and middle
    if (
        index_up
        and middle_up is False
        and ring_up is False
        and pinky_up is False
        and thumb_up
        and lm.thumb_near_middle(landmarks, config.THUMB_MIDDLE_TOUCH_THRESHOLD)
    ):
        return "t"

    # I — pinky only
    if pinky_up and index_up is False and middle_up is False and ring_up is False:
        return "i"

    # Y — thumb + pinky
    if thumb_up and pinky_up and index_up is False and middle_up is False and ring_up is False:
        return "y"

    # W — three fingers up
    if index_up and middle_up and ring_up and pinky_up is False:
        return "w"

    # V — peace sign
    if (
        index_up
        and middle_up
        and not index_middle_together
        and ring_up is False
        and pinky_up is False
    ):
        return "v"

    # U — index + middle together
    if index_up and middle_up and index_middle_together and ring_up is False and pinky_up is False:
        return "u"

    # L — index + thumb
    if index_up and thumb_up and middle_up is False and ring_up is False and pinky_up is False:
        return "l"

    # B — flat four fingers, thumb tucked
    if index_up and middle_up and ring_up and pinky_up and thumb_up is False:
        return "b"

    # C — curved hand, fingers partially bent
    if (
        partial_fingers >= config.C_PARTIAL_FINGER_MIN
        and not lm.fingertips_clustered(landmarks, config.FINGERTIP_CLUSTER_THRESHOLD)
        and not (index_up and middle_up and ring_up and pinky_up)
        and not _all_curled(landmarks)
    ):
        return "c"

    # D — index only
    if (
        index_up
        and middle_up is False
        and ring_up is False
        and pinky_up is False
        and not index_middle_crossed
        and not lm.thumb_near_middle(landmarks, config.THUMB_MIDDLE_TOUCH_THRESHOLD)
    ):
        return "d"

    # E — fingers curled, thumb across knuckles
    if _all_curled(landmarks) and thumb_up is not False:
        return "e"

    # A — closed fist
    if (
        index_up is False
        and middle_up is False
        and ring_up is False
        and pinky_up is False
        and thumb_up is False
    ):
        return "a"

    return None


def letter_char(letter_id: str | None) -> str:
    if letter_id is None:
        return "—"
    return ASL_LETTERS[letter_id].char


def letter_description(letter_id: str | None) -> str:
    if letter_id is None:
        return ""
    return ASL_LETTERS[letter_id].description
