"""Rolling sign buffer with hold, debounce, and combo matching."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import config


@dataclass
class ComboEvent:
    combo_name: str
    signs: list[str]
    timestamp: float


@dataclass
class ComboMatcher:
    combos: dict[str, list[str]] = field(default_factory=lambda: dict(config.NARUTO_COMBOS))
    hold_ms: int = config.SIGN_HOLD_MS
    debounce_ms: int = config.SIGN_DEBOUNCE_MS
    window_ms: int = config.NARUTO_COMBO_WINDOW_MS

    buffer: list[tuple[str, float]] = field(default_factory=list)
    _candidate: str | None = None
    _candidate_since: float | None = None
    _last_registered: tuple[str, float] | None = None

    def update(self, sign_id: str | None, now: float | None = None) -> ComboEvent | None:
        now = time.time() if now is None else now
        self._expire_old_entries(now)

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

        self._register(sign_id, now)
        return self._check_combos(now)

    def _register(self, sign_id: str, now: float) -> None:
        self.buffer.append((sign_id, now))
        self._last_registered = (sign_id, now)
        self._candidate = None
        self._candidate_since = None

    def _expire_old_entries(self, now: float) -> None:
        cutoff = now - self.window_ms / 1000
        self.buffer = [(s, t) for s, t in self.buffer if t >= cutoff]

    def _check_combos(self, now: float) -> ComboEvent | None:
        if not self.buffer:
            return None

        sequence = [s for s, _ in self.buffer]
        start_time = self.buffer[0][1]
        if (now - start_time) * 1000 > self.window_ms:
            return None

        for name, pattern in self.combos.items():
            if len(sequence) < len(pattern):
                continue
            tail = sequence[-len(pattern) :]
            if tail == pattern:
                self.buffer.clear()
                return ComboEvent(combo_name=name, signs=list(pattern), timestamp=now)

        return None

    @property
    def progress_labels(self) -> list[str]:
        return [s for s, _ in self.buffer]

    @property
    def pending_sign(self) -> str | None:
        return self._candidate
