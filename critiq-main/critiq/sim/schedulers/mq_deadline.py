"""``mq_deadline``: approximation of Linux mq-deadline, including its I/O priority classes.

Per priority class:

* Reads and writes are kept in separate sector-sorted lists and separate FIFOs
  with deadlines ``arrival + read_expire`` / ``arrival + write_expire``.
* Requests are dispatched in batches of up to ``fifo_batch``, continuing in
  ascending sector order from the last dispatched request.
* A new batch prefers reads, unless writes have been passed over
  ``writes_starved`` times while waiting.
* A batch starts from the FIFO head if that request's deadline has expired (or
  nothing lies ahead in sector order); otherwise from the next sector position.

Priority classes (Linux ≥ 5.14 keeps one such set of queues per I/O priority
class): a request joins the class its actor has **when it arrives** —
P0 → real-time, P1 and P2 → best-effort, P3 → idle (mq-deadline ignores the
level inside a class). Dispatch takes the highest class that has requests,
except that a lower-class request that has waited ``prio_aging_expire`` is
served first, so lower classes cannot starve. With every actor at the default
priority (P2) all requests are best-effort and this is plain mq-deadline.

Not modelled: request merging, zone locking; batching state is kept per class
(Linux shares it across classes).
"""

from __future__ import annotations

import bisect
from collections import deque
from typing import Any

from critiq.sim.schedulers.base import Scheduler

READ, WRITE = 0, 1
PRIO_CLASS = (0, 1, 1, 2)  # actor priority P0..P3 → real-time, best-effort, best-effort, idle
N_CLASSES = 3


class _ClassQueues:
    """The deadline + elevator queues of one priority class."""

    def __init__(self, expire_us: tuple[float, float], writes_starved: int, fifo_batch: int) -> None:
        self.expire_us = expire_us
        self.writes_starved = writes_starved
        self.fifo_batch = fifo_batch
        self.fifo: tuple[deque[int], deque[int]] = (deque(), deque())
        self.sorted: tuple[list[tuple[int, int]], list[tuple[int, int]]] = ([], [])
        self.gone: set[int] = set()  # dispatched via the sorted list, still in a FIFO
        self.n = 0
        self.batching = 0
        self.last_dir: int | None = None
        self.next_pos = 0
        self.starved = 0

    def add(self, rid: int, d: int, offset: int) -> None:
        self.fifo[d].append(rid)
        bisect.insort(self.sorted[d], (offset, rid))
        self.n += 1

    def fifo_head(self, d: int) -> int:
        q = self.fifo[d]
        while q and q[0] in self.gone:
            self.gone.discard(q.popleft())
        return q[0] if q else -1

    def _next_in_order(self, d: int) -> int:
        lst = self.sorted[d]
        i = bisect.bisect_left(lst, (self.next_pos, -1))
        return lst[i][1] if i < len(lst) else -1

    def take(self, e: Any, d: int, rid: int, via_fifo: bool) -> int:
        off = int(e.offset[rid])
        lst = self.sorted[d]
        del lst[bisect.bisect_left(lst, (off, rid))]
        if via_fifo:
            self.fifo[d].popleft()
        else:
            self.gone.add(rid)
        self.next_pos = off + int(e.size[rid])
        self.last_dir = d
        self.n -= 1
        return rid

    def oldest(self, e: Any) -> tuple[int, int, float]:
        """``(rid, direction, arrival)`` of the longest-waiting request (rid -1 if empty)."""
        best = (-1, READ, float("inf"))
        for d in (READ, WRITE):
            h = self.fifo_head(d)
            if h >= 0 and float(e.ts[h]) < best[2]:
                best = (h, d, float(e.ts[h]))
        return best

    def pop(self, e: Any, now: float) -> int:
        # continue the current batch in sector order
        if self.last_dir is not None and self.batching < self.fifo_batch and self.sorted[self.last_dir]:
            rid = self._next_in_order(self.last_dir)
            if rid >= 0:
                self.batching += 1
                return self.take(e, self.last_dir, rid, via_fifo=(rid == self.fifo_head(self.last_dir)))
        has_r, has_w = bool(self.sorted[READ]), bool(self.sorted[WRITE])
        if has_r and (not has_w or self.starved < self.writes_starved):
            d = READ
            if has_w:
                self.starved += 1
        else:
            d = WRITE
            self.starved = 0
        head = self.fifo_head(d)
        expired = now >= float(e.ts[head]) + self.expire_us[d]
        nxt = self._next_in_order(d) if d == self.last_dir else -1
        self.batching = 1
        if expired or nxt < 0:
            return self.take(e, d, head, via_fifo=True)
        return self.take(e, d, nxt, via_fifo=(nxt == head))


class MQDeadlineScheduler(Scheduler):
    """Deadline + elevator scheduler with real-time / best-effort / idle classes."""

    name = "mq_deadline"

    def __init__(
        self,
        read_expire_ms: float = 500.0,
        write_expire_ms: float = 5000.0,
        writes_starved: int = 2,
        fifo_batch: int = 16,
        prio_aging_expire_ms: float = 10000.0,
    ) -> None:
        super().__init__()
        expire = (read_expire_ms * 1000.0, write_expire_ms * 1000.0)
        self.classes = tuple(_ClassQueues(expire, writes_starved, fifo_batch) for _ in range(N_CLASSES))
        self.aging_us = prio_aging_expire_ms * 1000.0
        self.n = 0

    def add(self, rid: int, now: float) -> None:
        assert self.e is not None
        cls = PRIO_CLASS[int(self.e.actor_prio[self.e.actor[rid]])]
        d = WRITE if int(self.e.op[rid]) == 1 else READ
        self.classes[cls].add(rid, d, int(self.e.offset[rid]))
        self.n += 1

    def pop(self, now: float) -> int:
        assert self.e is not None
        if self.n == 0:
            return -1
        self.n -= 1
        busy = [q for q in self.classes if q.n]
        for q in busy[1:]:  # a lower class that has waited too long goes first
            rid, d, arrived = q.oldest(self.e)
            if rid >= 0 and now >= arrived + self.aging_us:
                return q.take(self.e, d, rid, via_fifo=True)
        return busy[0].pop(self.e, now)

    def __len__(self) -> int:
        return self.n
