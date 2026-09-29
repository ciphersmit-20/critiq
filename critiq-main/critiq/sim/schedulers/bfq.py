"""``bfq``: approximation of Linux BFQ (budget fair queueing) with priorities.

* One FIFO queue per actor. Actor priority sets its weight:
  P0 → 800, P1 → 400, P2 → 100 (defaults; see ``sim.bfq.weights``).
* P3 is the *idle class*: served only when no P0–P2 request is waiting.
* Among backlogged P0–P2 actors, service follows weighted fair queueing on
  virtual time: an actor that becomes backlogged gets start tag
  ``S = max(V, F_prev)`` and finish tag ``F = S + budget / weight``; the actor
  with the smallest ``F`` is served for up to ``max_budget_requests`` requests
  (budget measured in requests), then its tags are recomputed with the service
  it actually received. ``V`` advances to the start tag of the actor served.
* Simple interactive boost: an actor that becomes backlogged after being idle
  for at least ``boost_idle_ms`` has its weight multiplied by
  ``boost_factor`` for ``boost_duration_ms``.

Not modelled: device idling/anticipation, sector-ordered dispatch inside a
queue, cgroup hierarchy, per-queue budget auto-tuning.
"""

from __future__ import annotations

import heapq
from collections import deque

from critiq.sim.schedulers.base import Scheduler

IDLE_CLASS = 3


class BFQScheduler(Scheduler):
    """Weighted fair queueing per actor, with an idle class and interactive boost."""

    name = "bfq"

    def __init__(
        self,
        weights: dict[int, float] | None = None,
        max_budget_requests: int = 16,
        boost_idle_ms: float = 1000.0,
        boost_factor: float = 3.0,
        boost_duration_ms: float = 300.0,
    ) -> None:
        super().__init__()
        self.weights = {int(k): float(v) for k, v in (weights or {0: 800, 1: 400, 2: 100}).items()}
        self.budget = max_budget_requests
        self.boost_idle_us = boost_idle_ms * 1000.0
        self.boost_factor = boost_factor
        self.boost_dur_us = boost_duration_ms * 1000.0
        self.queues: dict[int, deque[int]] = {}
        self.S: dict[int, float] = {}
        self.F: dict[int, float] = {}
        self.ver: dict[int, int] = {}
        self.heap: list[tuple[float, int, int, int]] = []  # (F, seq, actor, version)
        self.idle_backlogged: set[int] = set()
        self.last_empty: dict[int, float] = {}
        self.boost_until: dict[int, float] = {}
        self.V = 0.0
        self.seq = 0
        self.n = 0
        self.in_service: int | None = None
        self.served = 0

    # ---------------------------------------------------------------- helpers
    def _prio(self, a: int) -> int:
        assert self.e is not None
        return int(self.e.actor_prio[a])

    def weight(self, a: int, now: float) -> float:
        w = self.weights.get(self._prio(a), self.weights[2])
        if self.boost_until.get(a, -1.0) > now:
            w *= self.boost_factor
        return w

    def _activate(self, a: int, now: float) -> None:
        """Give backlogged, non-idle actor ``a`` fresh tags and queue it."""
        s = max(self.V, self.F.get(a, 0.0))
        self.S[a] = s
        self.F[a] = s + self.budget / self.weight(a, now)
        v = self.ver.get(a, 0) + 1
        self.ver[a] = v
        heapq.heappush(self.heap, (self.F[a], self.seq, a, v))
        self.seq += 1

    def _end_service(self, now: float) -> None:
        a = self.in_service
        if a is None:
            return
        self.in_service = None
        backlogged = bool(self.queues.get(a))
        if self._prio(a) == IDLE_CLASS:
            if backlogged:
                self.idle_backlogged.add(a)
            return
        self.idle_backlogged.discard(a)  # may have been promoted out of the idle class mid-service
        if a in self.S:
            self.F[a] = self.S[a] + self.served / self.weight(a, now)
        self.ver[a] = self.ver.get(a, 0) + 1  # invalidate old heap entry
        if backlogged:
            self._activate(a, now)

    def _pick(self, now: float) -> int | None:
        while self.heap:
            _, _, a, v = heapq.heappop(self.heap)
            if v == self.ver.get(a) and self.queues.get(a) and self._prio(a) != IDLE_CLASS:
                self.ver[a] = v + 1
                self.V = max(self.V, self.S[a])
                return a
        if self.idle_backlogged:
            assert self.e is not None
            return min(self.idle_backlogged, key=lambda x: (int(self.e.ts[self.queues[x][0]]), x))
        return None

    def _has_non_idle_waiting(self) -> bool:
        return any(v == self.ver.get(a) for _, _, a, v in self.heap)

    # -------------------------------------------------------------- interface
    def add(self, rid: int, now: float) -> None:
        assert self.e is not None
        a = int(self.e.actor[rid])
        q = self.queues.setdefault(a, deque())
        was_empty = not q
        q.append(rid)
        self.n += 1
        if was_empty and a != self.in_service:
            if now - self.last_empty.get(a, -float("inf")) >= self.boost_idle_us and a in self.last_empty:
                self.boost_until[a] = now + self.boost_dur_us
            if self._prio(a) == IDLE_CLASS:
                self.idle_backlogged.add(a)
            else:
                self._activate(a, now)

    def pop(self, now: float) -> int:
        if self.n == 0:
            return -1
        a = self.in_service
        if a is not None:
            idle = self._prio(a) == IDLE_CLASS
            exhausted = not self.queues.get(a) or self.served >= self.budget
            if exhausted or (idle and self._has_non_idle_waiting()):
                self._end_service(now)
                a = None
        if a is None:
            a = self._pick(now)
            if a is None:
                return -1
            self.in_service = a
            self.served = 0
        q = self.queues[a]
        rid = q.popleft()
        self.served += 1
        self.n -= 1
        if not q:
            self.last_empty[a] = now
            self.idle_backlogged.discard(a)
        return rid

    def on_priority_change(self, actor: int, old: int, new: int, now: float) -> None:
        if not self.queues.get(actor) or actor == self.in_service:
            return
        if new == IDLE_CLASS:
            self.ver[actor] = self.ver.get(actor, 0) + 1
            self.idle_backlogged.add(actor)
        elif old == IDLE_CLASS:
            self.idle_backlogged.discard(actor)
            self._activate(actor, now)

    def __len__(self) -> int:
        return self.n
