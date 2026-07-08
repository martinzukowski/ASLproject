"""ASL fingerspelling letter detection from hand landmarks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import config
import landmarks as lm


@dataclass(frozen=True)
class AslLetter:
    id: str
    char: str
    description: str


# Starter set — expand and tune rules over time
ASL_LETTERS: dict[str, AslLetter] = {
    "a": AslLetter("a", "A", "Closed fist, thumb beside fingers"),
    "b": AslLetter("b", "B", "Flat hand, fingers up, thumb across palm"),
    "d": AslLetter("d", "D", "Index up, others curled"),
    "i": AslLetter("i", "I", "Pinky extended only"),
    "l": AslLetter("l", "L", "Index + thumb extended (L shape)"),
    "o": AslLetter("o", "O", "Fingertips touching in an O"),
    "r": AslLetter("r", "R", "Index + middle crossed"),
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

    # O — fingertips form a circle
    if lm.fingertips_clustered(landmarks, config.FINGERTIP_CLUSTER_THRESHOLD):
        return "o"

    # R — crossed index and middle
    if index_middle_crossed and ring_up is False and pinky_up is False:
        return "r"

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

    # D — index only
    if (
        index_up
        and middle_up is False
        and ring_up is False
        and pinky_up is False
        and not index_middle_crossed
    ):
        return "d"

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
