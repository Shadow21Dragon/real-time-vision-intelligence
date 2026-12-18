"""Latency / FPS measurement with an exponentially-weighted moving average."""

from __future__ import annotations

import time
from collections import deque


class LatencyMeter:
    def __init__(self, window: int = 120) -> None:
        self._times: deque[float] = deque(maxlen=window)
        self._ema_ms: float | None = None

    def record(self, start: float) -> float:
        ms = (time.perf_counter() - start) * 1000.0
        self._times.append(ms)
        self._ema_ms = ms if self._ema_ms is None else 0.9 * self._ema_ms + 0.1 * ms
        return ms

    @property
    def mean_ms(self) -> float:
        return sum(self._times) / len(self._times) if self._times else 0.0

    @property
    def p95_ms(self) -> float:
        if not self._times:
            return 0.0
        s = sorted(self._times)
        return s[min(len(s) - 1, int(0.95 * len(s)))]

    @property
    def ema_ms(self) -> float:
        return self._ema_ms or 0.0

    @property
    def fps(self) -> float:
        """Processing throughput (frames/sec) implied by the EMA latency —
        this excludes camera capture time, matching how the HUD reports it."""
        return 1000.0 / self._ema_ms if self._ema_ms else 0.0

    @property
    def frames(self) -> int:
        return len(self._times)
