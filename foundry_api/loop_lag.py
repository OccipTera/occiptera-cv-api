"""Event-loop lag probe (plan 06 §8).

A task sleeps for a short interval and records how late it wakes up. Blocking work
on the loop shows up directly as lag, so ``p99`` here is the number the plan's
"under 20 ms" criterion is measured against. It is exposed on ``/health/ready``.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections import deque

logger = logging.getLogger(__name__)

INTERVAL_SECONDS = 0.05
WINDOW = 1200  # one minute of samples
WARN_SECONDS = 0.25


class LoopLagProbe:
    def __init__(self, interval: float = INTERVAL_SECONDS, window: int = WINDOW) -> None:
        self._interval = interval
        self._samples: deque[float] = deque(maxlen=window)

    async def run(self) -> None:
        while True:
            started = time.perf_counter()
            await asyncio.sleep(self._interval)
            lag = max(0.0, time.perf_counter() - started - self._interval)
            self._samples.append(lag)
            if lag >= WARN_SECONDS:
                logger.warning("The event loop was blocked for %.0f ms", lag * 1000)

    def summary(self) -> dict[str, float]:
        """Lag in milliseconds over the last minute: p50, p99 and max."""
        if not self._samples:
            return {"p50Ms": 0.0, "p99Ms": 0.0, "maxMs": 0.0}
        ordered = sorted(self._samples)
        pick = lambda q: ordered[min(len(ordered) - 1, int(q * len(ordered)))]  # noqa: E731
        return {
            "p50Ms": round(pick(0.50) * 1000, 1),
            "p99Ms": round(pick(0.99) * 1000, 1),
            "maxMs": round(ordered[-1] * 1000, 1),
        }
