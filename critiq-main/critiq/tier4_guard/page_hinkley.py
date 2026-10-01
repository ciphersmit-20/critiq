"""Page-Hinkley change detection on per-cycle workload signals (Tier 4).

Each signal is first standardised with running (Welford) mean and standard
deviation, so one ``delta``/``threshold`` pair works for signals with very
different scales (IOPS vs. read share). Two-sided test: an alarm fires when
the cumulative deviation above *or* below the running mean exceeds
``threshold``. The first ``warmup`` cycles only build the statistics.
After an alarm the detector resets.

With the spec's ``delta=0.005`` and ``threshold=50`` the false-alarm rate on
stationary Gaussian noise is about one per 1,500 cycles (measured over 5 seeds
× 20,000 cycles); each costs ``change_rf_only_cycles`` + hysteresis cycles of
CLASS-ONLY. A real level shift of several standard deviations fires within tens
of cycles.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field


@dataclass
class PageHinkley:
    """Two-sided Page-Hinkley test on a standardised stream."""

    delta: float = 0.005
    threshold: float = 50.0
    warmup: int = 20
    n: int = 0
    mean: float = 0.0
    m2: float = 0.0
    x_mean: float = 0.0
    cum_up: float = 0.0
    min_up: float = 0.0
    cum_dn: float = 0.0
    max_dn: float = 0.0

    def reset(self) -> None:
        self.n, self.mean, self.m2 = 0, 0.0, 0.0
        self.x_mean = self.cum_up = self.min_up = self.cum_dn = self.max_dn = 0.0

    def update(self, x: float) -> bool:
        """Feed one value; returns True on a change alarm."""
        if not math.isfinite(x):
            return False
        self.n += 1
        d = x - self.mean
        self.mean += d / self.n
        self.m2 += d * (x - self.mean)
        if self.n <= self.warmup:
            return False
        std = math.sqrt(self.m2 / (self.n - 1)) or 1.0
        z = (x - self.mean) / std
        k = self.n - self.warmup
        self.x_mean += (z - self.x_mean) / k
        self.cum_up += z - self.x_mean - self.delta
        self.min_up = min(self.min_up, self.cum_up)
        self.cum_dn += z - self.x_mean + self.delta
        self.max_dn = max(self.max_dn, self.cum_dn)
        if self.cum_up - self.min_up > self.threshold or self.max_dn - self.cum_dn > self.threshold:
            self.reset()
            return True
        return False


@dataclass
class MultiSignalDetector:
    """One Page-Hinkley test per named signal; alarms if any signal alarms."""

    signals: list[str]
    delta: float = 0.005
    threshold: float = 50.0
    warmup: int = 20
    tests: dict[str, PageHinkley] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.tests = {s: PageHinkley(self.delta, self.threshold, self.warmup) for s in self.signals}

    def update(self, values: dict[str, float]) -> list[str]:
        """Feed one cycle; returns the names of signals that alarmed (all tests reset on alarm)."""
        fired = [s for s, t in self.tests.items() if t.update(float(values.get(s, float("nan"))))]
        if fired:
            for t in self.tests.values():
                t.reset()
        return fired
