from __future__ import annotations
from collections import deque


class RollingMeter:
    """Rolling duration/FPS measurements from injected monotonic timestamps."""
    def __init__(self, window: int = 30):
        if window < 1:
            raise ValueError("window must be >= 1")
        self._durations = deque(maxlen=window)
        self._last = None

    def update(self, timestamp: float) -> float | None:
        if self._last is None:
            self._last = timestamp
            return None
        duration = timestamp - self._last
        self._last = timestamp
        if duration <= 0:
            return None
        self._durations.append(duration)
        return 1.0 / (sum(self._durations) / len(self._durations))

    @property
    def fps(self) -> float | None:
        return 1.0 / (sum(self._durations) / len(self._durations)) if self._durations else None
