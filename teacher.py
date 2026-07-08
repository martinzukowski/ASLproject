"""Sign stabilization and fingerspelled word building."""

from __future__ import annotations

import random
import time
from dataclasses import dataclass, field

import config
from asl import ASL_LETTERS


@dataclass
class SignStabilizer:
    """Hold + debounce gate before a detected sign counts as locked."""

    hold_ms: int = config.SIGN_HOLD_MS
    debounce_ms: int = config.SIGN_DEBOUNCE_MS

    _candidate: str | None = None
    _candidate_since: float | None = None
    _last_registered: tuple[str, float] | None = None

    def update(self, sign_id: str | None, now: float | None = None) -> str | None:
        now = time.time() if now is None else now

        if sign_id is None:
            self._candidate = None
            self._candidate_since = None
            return None

        if sign_id != self._candidate:
            self._candidate = sign_id
            self._candidate_since = now
            return None

        assert self._candidate_since is not None
        if (now - self._candidate_since) * 1000 < self.hold_ms:
            return None

        if self._last_registered is not None:
            last_sign, last_time = self._last_registered
            if sign_id == last_sign and (now - last_time) * 1000 < self.debounce_ms:
                return None

        self._last_registered = (sign_id, now)
        self._candidate = None
        self._candidate_since = None
        return sign_id

    @property
    def pending_sign(self) -> str | None:
        return self._candidate


@dataclass
class SpellerUpdate:
    completed_word: str | None = None
    locked_letter_id: str | None = None


@dataclass
class WordSpeller:
    """Accumulates stabilized ASL letters into words separated by pauses."""

    gap_ms: int = config.WORD_GAP_MS
    stabilizer: SignStabilizer = field(default_factory=SignStabilizer)
    letters: list[str] = field(default_factory=list)
    last_word: str = ""
    _last_activity: float | None = None

    def update(self, letter_id: str | None, now: float | None = None) -> SpellerUpdate:
        now = time.time() if now is None else now
        result = SpellerUpdate()

        if letter_id is None and self.letters and self._last_activity is not None:
            if (now - self._last_activity) * 1000 >= self.gap_ms:
                result.completed_word = self._finish_word()

        locked = self.stabilizer.update(letter_id, now)
        if locked:
            self.letters.append(ASL_LETTERS[locked].char)
            self._last_activity = now
            result.locked_letter_id = locked

        return result

    @property
    def current_word(self) -> str:
        return "".join(self.letters)

    @property
    def pending_letter(self) -> str | None:
        pending = self.stabilizer.pending_sign
        if pending is None:
            return None
        return ASL_LETTERS[pending].char

    def _finish_word(self) -> str:
        word = self.current_word
        self.last_word = word
        self.letters.clear()
        self._last_activity = None
        return word


@dataclass
class PracticeCoach:
    """Prompts the user to practice a random ASL letter."""

    enabled: bool = config.PRACTICE_MODE
    _target_id: str | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        if self.enabled:
            self.next_prompt()

    def next_prompt(self) -> None:
        self._target_id = random.choice(list(ASL_LETTERS.keys()))

    @property
    def target_char(self) -> str | None:
        if not self.enabled or self._target_id is None:
            return None
        return ASL_LETTERS[self._target_id].char

    @property
    def target_description(self) -> str | None:
        if not self.enabled or self._target_id is None:
            return None
        return ASL_LETTERS[self._target_id].description

    def check(self, letter_id: str | None) -> bool:
        if not self.enabled or self._target_id is None or letter_id != self._target_id:
            return False
        self.next_prompt()
        return True
