"""``priority``: strict P0→P3 FIFO queues with starvation promotion.

Each request is queued at its actor's priority at arrival. A waiting request
gains one level for every ``starvation_promote_ms`` it has waited, so its
effective priority is ``max(0, base - floor(wait / promote))``. Each pop serves
the queue head with the best effective priority (ties: older request first,
then better base priority). Used for stand-alone analysis, not for the main comparison.
"""

from __future__ import annotations

from collections import deque

from critiq.sim.schedulers.base import Scheduler

N_PRIORITIES = 4


class PriorityScheduler(Scheduler):
    """Strict priority with starvation promotion."""

    name = "priority"

    def __init__(self, starvation_promote_ms: float = 500.0) -> None:
        super().__init__()
        self.promote_us = float(starvation_promote_ms) * 1000.0
        self.qs: list[deque[int]] = [deque() for _ in range(N_PRIORITIES)]
        self.n = 0

    def add(self, rid: int, now: float) -> None:
        assert self.e is not None
        p = int(self.e.actor_prio[self.e.actor[rid]])
        self.qs[min(max(p, 0), N_PRIORITIES - 1)].append(rid)
        self.n += 1

    def pop(self, now: float) -> int:
        assert self.e is not None
        best: tuple[int, int, int] | None = None  # (effective, arrival, base)
        best_p = -1
        for p, q in enumerate(self.qs):
            if not q:
                continue
            rid = q[0]
            wait = now - float(self.e.ts[rid])
            eff = max(0, p - int(wait // self.promote_us)) if self.promote_us > 0 else p
            key = (eff, int(self.e.ts[rid]), p)
            if best is None or key < best:
                best, best_p = key, p
        if best_p < 0:
            return -1
        self.n -= 1
        return self.qs[best_p].popleft()

    def __len__(self) -> int:
        return self.n
