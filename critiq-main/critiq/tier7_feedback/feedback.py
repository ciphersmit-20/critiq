"""Tier 7 Feedback: starvation promotion, per-cycle latency records, OOD buffer.

* **Starvation promotion:** at each cycle end, any actor with a request that has
  waited longer than ``feedback.max_wait_ms`` is moved up one priority level
  for the coming cycle.
* **Latency records:** per-request records live in the engine; this tier keeps
  a per-cycle summary (completions, P99 of requests completed in the cycle).
* **Unfamiliar-window buffer:** system-statistics rows the Fingerprinter
  flagged as out-of-distribution are kept (bounded, oldest dropped) and
  exported as Parquet for optional retraining in Colab.
"""

from __future__ import annotations

from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd

from critiq.config import Config
from critiq.inference.contract import SYSTEM_STATS
from critiq.sim.engine import Engine


class Feedback:
    """Tier 7 state for one run."""

    def __init__(self, cfg: Config) -> None:
        self.max_wait_us = float(cfg.feedback.max_wait_ms) * 1000.0
        self.ood: deque[dict] = deque(maxlen=int(cfg.feedback.ood_buffer_size))
        self.promotions_total = 0

    def starved_actors(self, engine: Engine, t_end_us: float) -> list[int]:
        """Actors with a request waiting longer than ``max_wait_ms`` at ``t_end_us``."""
        rids = engine.waiting_rids()
        if not len(rids):
            return []
        old = rids[(t_end_us - engine.ts[rids]) > self.max_wait_us]
        return sorted({int(a) for a in engine.actor[old]})

    def promote(self, priorities: dict[int, int], engine: Engine, starved: list[int]) -> dict[int, int]:
        """Raise each starved actor one level above its planned (or current) priority."""
        out = dict(priorities)
        for a in starved:
            base = out.get(a, int(engine.actor_prio[a]))
            out[a] = max(0, base - 1)
        self.promotions_total += len(starved)
        return out

    @staticmethod
    def cycle_latency(engine: Engine, t_start: float, t_end: float) -> tuple[int, float]:
        """(completions, P99 ms) of requests that finished in ``[t_start, t_end)``."""
        fin = engine.finish_us
        m = (fin >= t_start) & (fin < t_end)
        if not m.any():
            return 0, float("nan")
        lat = (fin[m] - engine.ts[m]) / 1000.0
        return int(m.sum()), float(np.percentile(lat, 99))

    def record_ood(self, cycle_idx: int, stats: np.ndarray, recon: float, maha: float) -> None:
        row = {"cycle_idx": cycle_idx, "recon_error": recon, "mahalanobis": maha}
        row.update(dict(zip(SYSTEM_STATS, map(float, stats), strict=True)))
        self.ood.append(row)

    def export_ood(self, path: Path) -> Path | None:
        if not self.ood:
            return None
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(list(self.ood)).to_parquet(path, index=False)
        return path
