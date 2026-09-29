"""``mq_deadline``: approximation of Linux mq-deadline.

* Reads and writes are kept in separate sector-sorted lists and separate FIFOs
  with deadlines ``arrival + read_expire`` / ``arrival + write_expire``.
* Requests are dispatched in batches of up to ``fifo_batch``, continuing in
  ascending sector order from the last dispatched request.
* A new batch prefers reads, unless writes have been passed over
  ``writes_starved`` times while waiting.
* A batch starts from the FIFO head if that request's deadline has expired (or
  nothing lies ahead in sector order); otherwise from the next sector position.

Not modelled: request merging, per-priority queues, zone locking.
"""

from __future__ import annotations

import bisect
from collections import deque

from critiq.sim.schedulers.base import Scheduler

READ, WRITE = 0, 1


class MQDeadlineScheduler(Scheduler):
    """Deadline + elevator scheduler."""

    name = "mq_deadline"

    def __init__(
        self,
        read_expire_ms: float = 500.0,
        write_expire_ms: float = 5000.0,
        writes_starved: int = 2,
        fifo_batch: int = 16,
    ) -> None:
        super().__init__()
        self.expire_us = (read_expire_ms * 1000.0, write_expire_ms * 1000.0)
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

    def _dir(self, rid: int) -> int:
        assert self.e is not None
        return WRITE if int(self.e.op[rid]) == 1 else READ

    def add(self, rid: int, now: float) -> None:
        assert self.e is not None
        d = self._dir(rid)
        self.fifo[d].append(rid)
        bisect.insort(self.sorted[d], (int(self.e.offset[rid]), rid))
        self.n += 1

    def _fifo_head(self, d: int) -> int:
        q = self.fifo[d]
        while q and q[0] in self.gone:
            self.gone.discard(q.popleft())
        return q[0] if q else -1

    def _next_in_order(self, d: int) -> int:
        lst = self.sorted[d]
        i = bisect.bisect_left(lst, (self.next_pos, -1))
        return lst[i][1] if i < len(lst) else -1

    def _take(self, d: int, rid: int, via_fifo: bool) -> int:
        assert self.e is not None
        off = int(self.e.offset[rid])
        lst = self.sorted[d]
        del lst[bisect.bisect_left(lst, (off, rid))]
        if via_fifo:
            self.fifo[d].popleft()
        else:
            self.gone.add(rid)
        self.next_pos = off + int(self.e.size[rid])
        self.last_dir = d
        self.n -= 1
        return rid

    def pop(self, now: float) -> int:
        assert self.e is not None
        if self.n == 0:
            return -1
        # continue the current batch in sector order
        if self.last_dir is not None and self.batching < self.fifo_batch and self.sorted[self.last_dir]:
            rid = self._next_in_order(self.last_dir)
            if rid >= 0:
                self.batching += 1
                return self._take(self.last_dir, rid, via_fifo=(rid == self._fifo_head(self.last_dir)))
        has_r, has_w = bool(self.sorted[READ]), bool(self.sorted[WRITE])
        if has_r and (not has_w or self.starved < self.writes_starved):
            d = READ
            if has_w:
                self.starved += 1
        else:
            d = WRITE
            self.starved = 0
        head = self._fifo_head(d)
        expired = now >= float(self.e.ts[head]) + self.expire_us[d]
        nxt = self._next_in_order(d) if d == self.last_dir else -1
        self.batching = 1
        if expired or nxt < 0:
            return self._take(d, head, via_fifo=True)
        return self._take(d, nxt, via_fifo=(nxt == head))

    def __len__(self) -> int:
        return self.n
