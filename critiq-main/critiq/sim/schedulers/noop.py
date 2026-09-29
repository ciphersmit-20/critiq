"""``noop``: first-in, first-out, ignores priorities."""

from __future__ import annotations

from collections import deque

from critiq.sim.schedulers.base import Scheduler


class NoopScheduler(Scheduler):
    """Plain FIFO (the Linux ``none`` scheduler)."""

    name = "noop"

    def __init__(self) -> None:
        super().__init__()
        self.q: deque[int] = deque()

    def add(self, rid: int, now: float) -> None:
        self.q.append(rid)

    def pop(self, now: float) -> int:
        return self.q.popleft() if self.q else -1

    def __len__(self) -> int:
        return len(self.q)
